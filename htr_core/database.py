"""
Async PostgreSQL handler for ArchXAI HTR data persistence.
"""
import hashlib
import json
import logging
import os
from typing import List, Optional, Tuple, Union, Dict, Any
from pathlib import Path
from dotenv import load_dotenv
import asyncpg
from .exceptions import HTRDatabaseError

load_dotenv()
logger = logging.getLogger("htr_core.db")


class AsyncArchXAIDatabaseHandler:
    def __init__(self):
        self.host = os.getenv("DB_HOST", "localhost")
        self.port = int(os.getenv("DB_PORT", 5432))
        self.dbname = os.getenv("DB_NAME", "archxai_db")
        self.user = os.getenv("DB_USER", "archxai_user")
        self.password = os.getenv("DB_PASS", "")
        self.pool: Optional[asyncpg.Pool] = None
        self.is_available = False

    async def connect(self) -> None:
        try:
            self.pool = await asyncpg.create_pool(
                user=self.user,
                password=self.password,
                database=self.dbname,
                host=self.host,
                port=self.port,
                min_size=5,
                max_size=20,
                command_timeout=60,
                max_queries=50000,
                max_inactive_connection_lifetime=300,
            )
            self.is_available = True
            logger.info(f"Connected to database {self.dbname}")
        except Exception as e:
            self.is_available = False
            raise HTRDatabaseError(f"Database connection failed: {e}")

    async def disconnect(self) -> None:
        if self.pool:
            await self.pool.close()
            logger.info("Database connection pool closed.")
            self.is_available = False

    @staticmethod
    def calculate_sha256(file_path_or_bytes: Union[str, Path, bytes]) -> str:
        sha256_hash = hashlib.sha256()
        if isinstance(file_path_or_bytes, (str, Path)):
            with open(file_path_or_bytes, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    sha256_hash.update(chunk)
        else:
            sha256_hash.update(file_path_or_bytes)
        return sha256_hash.hexdigest()

    async def get_transcription(
        self,
        file_hash: str,
        model_version: Optional[str] = None,
        text_origin: str = "HTR",
    ) -> Optional[str]:
        if not self.pool:
            return None

        async with self.pool.acquire() as conn:
            query = """
                SELECT COALESCE(t."corrected_text", t."original_raw_text")
                FROM "Texts" t
                JOIN "Pictures" p ON t."picture_id" = p."picture_id"
                JOIN "Documents" d ON t."document_id" = d."document_id"
                WHERE p."sha256_hash" = $1
                  AND t."text_origin" = $2
                  AND d."deleted_at" IS NULL
            """
            params: List[Any] = [file_hash, text_origin]

            if model_version:
                query += " AND t.\"model_version\" = $3"
                params.append(model_version)

            row = await conn.fetchrow(query, *params)
            return row[0] if row else None

    async def initialize_document(
        self,
        doc_type: str,
        storage_key: str,
        file_hash: str,
        archive_origin: Optional[str] = None,
        collection_type: Optional[str] = None,
        file_size_bytes: Optional[int] = None,
        image_width: Optional[int] = None,
        image_height: Optional[int] = None,
        mime_type: Optional[str] = None,
        force_new_picture: bool = False,
    ) -> Tuple[Optional[int], Optional[int]]:
        if not self.pool:
            return None, None

        if not doc_type or not doc_type.strip():
            doc_type = "General Document"
        doc_type = doc_type.strip()

        async with self.pool.acquire() as conn:
            async with conn.transaction():
                doc_id = await conn.fetchval(
                    'INSERT INTO "Documents" ("document_type") VALUES ($1) RETURNING "document_id"',
                    doc_type,
                )

                columns = ["document_id", "sha256_hash", "file_path"]
                values = [doc_id, file_hash, storage_key]
                placeholders = ["$1", "$2", "$3"]
                param_idx = 4

                if archive_origin is not None:
                    columns.append("archive_origin")
                    placeholders.append(f"${param_idx}")
                    values.append(archive_origin)
                    param_idx += 1

                if collection_type is not None:
                    columns.append("collection_type")
                    placeholders.append(f"${param_idx}")
                    values.append(collection_type)
                    param_idx += 1

                if file_size_bytes is not None:
                    columns.append("file_size_bytes")
                    placeholders.append(f"${param_idx}")
                    values.append(file_size_bytes)
                    param_idx += 1

                if image_width is not None:
                    columns.append("image_width")
                    placeholders.append(f"${param_idx}")
                    values.append(image_width)
                    param_idx += 1

                if image_height is not None:
                    columns.append("image_height")
                    placeholders.append(f"${param_idx}")
                    values.append(image_height)
                    param_idx += 1

                if mime_type is not None:
                    columns.append("mime_type")
                    placeholders.append(f"${param_idx}")
                    values.append(mime_type)
                    param_idx += 1

                if force_new_picture:
                    existing_pic = await conn.fetchrow(
                        'SELECT "picture_id" FROM "Pictures" WHERE "sha256_hash" = $1',
                        file_hash,
                    )

                    if existing_pic:
                        pic_id = existing_pic["picture_id"]
                        logger.info(
                            f"Reusing existing picture {pic_id} for alternative processing"
                        )
                    else:
                        query = f"""
                            INSERT INTO "Pictures"
                            ({", ".join(f'"{col}"' for col in columns)})
                            VALUES ({", ".join(placeholders)})
                            RETURNING "picture_id"
                        """
                        pic_id = await conn.fetchval(query, *values)
                else:
                    query = f"""
                        INSERT INTO "Pictures"
                        ({", ".join(f'"{col}"' for col in columns)})
                        VALUES ({", ".join(placeholders)})
                        ON CONFLICT ("sha256_hash")
                        DO UPDATE SET "document_id" = EXCLUDED."document_id",
                                      "updated_at" = CURRENT_TIMESTAMP
                        RETURNING "picture_id"
                    """
                    pic_id = await conn.fetchval(query, *values)

                await conn.execute(
                    'INSERT INTO "Processing_Status" ("document_id", "status", "current_stage") '
                    "VALUES ($1, $2, $3)",
                    doc_id,
                    "Pending",
                    "Initialized",
                )

                logger.info(f"Document {doc_id} initialised (alternative={force_new_picture})")
                return doc_id, pic_id

    async def update_boxed_image_path(self, pic_id: int, storage_key: str) -> None:
        if not self.pool:
            return

        async with self.pool.acquire() as conn:
            await conn.execute(
                'UPDATE "Pictures" SET "boxed_image_path" = $1, "updated_at" = CURRENT_TIMESTAMP '
                'WHERE "picture_id" = $2',
                storage_key,
                pic_id,
            )

    async def save_htr_results(
        self,
        doc_id: int,
        pic_id: Optional[int],
        lines: List,
        user_chosen_language: str,
        detected_language_code: Optional[str],
        model_ver: str,
        confidence_score: float,
        model_details: Optional[Dict[str, Any]] = None,
        text_origin: str = "HTR",
        inference_mode: str = "Balanced",
    ) -> int:
        """
        Save HTR results to the database.

        Storage architecture (mirrors Multicentury-HTR-Demo):
        ─────────────────────────────────────────────────────
        Text_Segments: one row per **region / column / block** (layout container).
                       Stores the region's polygon and a placeholder bbox.
                       Each segment contains N lines.

        Text_Lines:    one row per **individual text line** (the actual HTR output).
                       References its parent segment via `segment_id` FK.
                       Stores the line's own polygon for accurate boundary
                       reproduction.

        One segment → many lines (1:N). One line → exactly one segment.

        Orphan lines (no detected parent region) are grouped into a single
        synthetic fallback segment so the FK is never NULL.
        """
        if not self.pool:
            raise HTRDatabaseError("Database pool not available")

        full_text = "\n".join([l.text for l in lines if l.text])
        text_hash = hashlib.sha256(full_text.encode()).hexdigest()
        model_details_json = json.dumps(model_details) if model_details else None

        async with self.pool.acquire() as conn:
            async with conn.transaction():
                # ── 1. Insert main Texts record ──────────────────────────────────
                text_id = await conn.fetchval(
                    """
                    INSERT INTO "Texts"
                    ("document_id", "picture_id", "original_raw_text",
                     "raw_text_sha256", "user_chosen_language", "detected_language_code",
                     "model_version", "confidence_score", "model_details",
                     "text_origin", "inference_mode")
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::jsonb, $10, $11::inference_mode)
                    RETURNING "text_id"
                    """,
                    doc_id,
                    pic_id,
                    full_text,
                    text_hash,
                    user_chosen_language,
                    detected_language_code,
                    model_ver,
                    confidence_score,
                    model_details_json,
                    text_origin,
                    inference_mode,
                )

                # ── 2. Collect unique parent segments (deduplicated by segment_id) ─
                # Each distinct segment_id maps to one segment record.
                # Orphan lines (segment_id=None) share a synthetic segment with key 0.
                segments: Dict[int, Dict[str, Any]] = {}

                for line_res in lines:
                    seg_key = line_res.segment_id if line_res.segment_id is not None else 0

                    if seg_key not in segments:
                        # Build the region polygon from segment_coords (the layout polygon).
                        # For orphan fallback segments, use the first orphan line's polygon
                        # as the synthetic region boundary.
                        region_coords = line_res.segment_coords
                        if region_coords is None and seg_key == 0:
                            region_coords = line_res.polygon

                        segments[seg_key] = {
                            "segment_number": seg_key if seg_key != 0 else 1,
                            "region_coords": region_coords,
                            "line_count": 0,
                            "total_confidence": 0.0,
                        }

                # ── 3. Insert each unique parent segment first ───────────────────
                # This gives us stable DB segment_id PKs before we link lines.
                seg_key_to_db_id: Dict[int, int] = {}

                for seg_key, seg_data in sorted(segments.items()):
                    region_coords = seg_data["region_coords"]

                    # Derive bbox from the region polygon
                    if region_coords and len(region_coords) >= 3:
                        xs = [pt[0] for pt in region_coords]
                        ys = [pt[1] for pt in region_coords]
                        xmin, xmax = int(min(xs)), int(max(xs))
                        ymin, ymax = int(min(ys)), int(max(ys))
                    else:
                        # Fallback: derive from first line in this segment
                        xmin, ymin, xmax, ymax = 0, 0, 0, 0
                        for ln in lines:
                            ln_key = ln.segment_id if ln.segment_id is not None else 0
                            if ln_key == seg_key:
                                xmin, ymin, xmax, ymax = ln.bbox
                                break

                    region_json = json.dumps(region_coords) if region_coords else None

                    db_segment_id = await conn.fetchval(
                        """
                        INSERT INTO "Text_Segments"
                        ("text_id", "segment_number", "confidence_score",
                         "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax",
                         "polygon_coords")
                        VALUES ($1, $2, 1.0, $3, $4, $5, $6, $7::jsonb)
                        RETURNING "segment_id"
                        """,
                        text_id,
                        seg_data["segment_number"],
                        xmin,
                        ymin,
                        xmax,
                        ymax,
                        region_json,
                    )
                    seg_key_to_db_id[seg_key] = db_segment_id
                    logger.debug(
                        f"Saved segment {seg_data['segment_number']} "
                        f"→ DB segment_id={db_segment_id}"
                    )

                # ── 4. Insert each individual line with FK to parent segment ─────
                for line_res in lines:
                    seg_key = line_res.segment_id if line_res.segment_id is not None else 0
                    db_segment_id = seg_key_to_db_id.get(seg_key)

                    # Accumulate confidence for the parent segment
                    if db_segment_id is not None:
                        segments[seg_key]["total_confidence"] += line_res.recognition_confidence
                        segments[seg_key]["line_count"] += 1

                    # Serialise the line's own polygon (separate from region polygon)
                    line_polygon_json = (
                        json.dumps(line_res.polygon) if line_res.polygon else None
                    )

                    await conn.execute(
                        """
                        INSERT INTO "Text_Lines"
                        ("text_id", "segment_id", "line_segment_id", "line_number",
                         "line_text", "confidence_score",
                         "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax",
                         "polygon_coords")
                        VALUES ($1, $2, NULL, $3, $4, $5, $6, $7, $8, $9, $10::jsonb)
                        """,
                        text_id,
                        db_segment_id,
                        line_res.line_number,
                        line_res.text,
                        line_res.recognition_confidence,
                        line_res.bbox[0],
                        line_res.bbox[1],
                        line_res.bbox[2],
                        line_res.bbox[3],
                        line_polygon_json,
                    )

                # ── 5. Update segment confidence scores with accurate averages ────
                for seg_key, seg_data in segments.items():
                    if seg_data["line_count"] > 0:
                        avg_conf = seg_data["total_confidence"] / seg_data["line_count"]
                        db_seg_id = seg_key_to_db_id.get(seg_key)
                        if db_seg_id is not None:
                            await conn.execute(
                                'UPDATE "Text_Segments" SET "confidence_score" = $1 '
                                'WHERE "segment_id" = $2',
                                avg_conf,
                                db_seg_id,
                            )

                logger.info(
                    f"Saved {len(lines)} lines across {len(segments)} segments "
                    f"for text_id={text_id}"
                )
                return text_id

    async def save_detected_languages(
        self,
        text_id: int,
        detections: Dict[str, float],
    ) -> None:
        if not self.pool or not detections:
            return

        async with self.pool.acquire() as conn:
            async with conn.transaction():
                lang_values = [(lang,) for lang in detections.keys()]
                await conn.executemany(
                    'INSERT INTO "Languages" ("lang_code") VALUES ($1) '
                    "ON CONFLICT (\"lang_code\") DO NOTHING",
                    lang_values,
                )

                detection_rows = [
                    (text_id, lang, round(float(conf), 4), rank)
                    for rank, (lang, conf) in enumerate(detections.items())
                ]

                await conn.executemany(
                    """
                    INSERT INTO "Text_Language_Detections"
                    ("text_id", "lang_code", "confidence", "rank")
                    VALUES ($1, $2, $3, $4)
                    """,
                    detection_rows,
                )

    async def update_status(
        self,
        doc_id: int,
        status: str,
        stage: Optional[str] = None,
        error: Optional[str] = None,
        retry_count: Optional[int] = None,
        text_id: Optional[int] = None,
    ) -> None:
        if not self.pool:
            return

        status_mapping = {
            "Error": "Failed",
            "error": "Failed",
            "ERROR": "Failed",
            "Complete": "Completed",
            "complete": "Completed",
            "Processed": "Completed",
            "processed": "Completed",
            "Ready": "Completed",
            "ready": "Completed",
        }
        status = status_mapping.get(status, status)

        valid_statuses = ["Pending", "Processing", "Completed", "Failed"]
        if status not in valid_statuses:
            status = "Processing"

        async with self.pool.acquire() as conn:
            try:
                query = """
                    UPDATE "Processing_Status"
                    SET "status" = $1,
                        "current_stage" = $2,
                        "error_log" = $3,
                        "updated_at" = CURRENT_TIMESTAMP
                """

                params: List[Any] = [status, stage, error]
                param_idx = 4

                if retry_count is not None:
                    query += f', "retry_count" = ${param_idx}'
                    params.append(retry_count)
                    param_idx += 1

                if text_id is not None:
                    query += f', "text_id" = ${param_idx}'
                    params.append(text_id)
                    param_idx += 1

                query += f' WHERE "document_id" = ${param_idx}'
                params.append(doc_id)

                await conn.execute(query, *params)

            except Exception as e:
                logger.error(f"Failed to update status for doc {doc_id}: {e}")

    async def clear_image_data(self, file_hash: str) -> Optional[str]:
        if not self.pool:
            return None

        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                'SELECT "file_path" FROM "Pictures" WHERE "sha256_hash" = $1', file_hash
            )
            storage_key = row["file_path"] if row else None

            async with conn.transaction():
                pic_row = await conn.fetchrow(
                    'SELECT "document_id" FROM "Pictures" WHERE "sha256_hash" = $1',
                    file_hash,
                )

                if pic_row:
                    doc_id = pic_row["document_id"]
                    await conn.execute(
                        'UPDATE "Documents" SET "deleted_at" = CURRENT_TIMESTAMP, '
                        '"updated_at" = CURRENT_TIMESTAMP '
                        'WHERE "document_id" = $1',
                        doc_id,
                    )

            return storage_key

    async def purge_orphaned_documents(self) -> int:
        if not self.pool:
            return 0

        async with self.pool.acquire() as conn:
            orphaned = await conn.fetch(
                """
                SELECT d."document_id"
                FROM "Documents" d
                LEFT JOIN "Pictures" p ON d."document_id" = p."document_id"
                WHERE p."picture_id" IS NULL AND d."deleted_at" IS NULL
                """
            )

            if not orphaned:
                return 0

            orphaned_ids = [r["document_id"] for r in orphaned]

            await conn.execute(
                'UPDATE "Documents" SET "deleted_at" = CURRENT_TIMESTAMP, '
                '"updated_at" = CURRENT_TIMESTAMP '
                'WHERE "document_id" = ANY($1::int[])',
                orphaned_ids,
            )

            return len(orphaned_ids)