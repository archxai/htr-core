import hashlib
import logging
import os
from typing import List, Optional, Tuple, Union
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
        self.password = os.getenv("DB_PASS", "archxai_pass123")
        self.pool: Optional[asyncpg.Pool] = None
        self.is_available = False

    async def connect(self):
        try:
            self.pool = await asyncpg.create_pool(
                user=self.user, password=self.password, database=self.dbname,
                host=self.host, port=self.port, min_size=1, max_size=10
            )
            self.is_available = True
            logger.info(f"Successfully connected to database {self.dbname}")
        except Exception as e:
            self.is_available = False
            raise HTRDatabaseError(f"DB connection failed: {e}")

    async def disconnect(self):
        if self.pool: 
            await self.pool.close()
            logger.info("Database connection pool closed.")

    @staticmethod
    def calculate_sha256(file_path_or_bytes: Union[str, Path, bytes]) -> str:
        """Calculates the SHA256 hash independently of database connection state."""
        sha256 = hashlib.sha256()
        if isinstance(file_path_or_bytes, (str, Path)):
            with open(file_path_or_bytes, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    sha256.update(chunk)
        else:
            sha256.update(file_path_or_bytes)
        return sha256.hexdigest()

    async def get_transcription(self, file_hash: str, model_version: Optional[str] = None) -> Optional[str]:
        if not self.pool: return None
        async with self.pool.acquire() as conn:
            if model_version:
                row = await conn.fetchrow(
                    'SELECT t."raw_text" FROM "Texts" t JOIN "Pictures" p ON t."picture_id" = p."picture_id" WHERE p."sha256_hash" = $1 AND t."model_version" = $2', 
                    file_hash, model_version
                )
            else:
                row = await conn.fetchrow(
                    'SELECT t."raw_text" FROM "Texts" t JOIN "Pictures" p ON t."picture_id" = p."picture_id" WHERE p."sha256_hash" = $1', 
                    file_hash
                )
            return row["raw_text"] if row else None

    async def initialize_document(self, doc_type: str, storage_key: str, file_hash: str) -> Tuple[int, int]:
        if not self.pool: return None, None
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                doc_id = await conn.fetchval('INSERT INTO "Documents" ("document_type") VALUES ($1) RETURNING "document_id"', doc_type)
                pic_id = await conn.fetchval(
                    'INSERT INTO "Pictures" ("document_id", "sha256_hash", "file_path") VALUES ($1, $2, $3) ON CONFLICT ("sha256_hash") DO UPDATE SET "document_id" = EXCLUDED."document_id" RETURNING "picture_id"', 
                    doc_id, file_hash, storage_key
                )
                await conn.execute('INSERT INTO "Processing_Status" ("document_id", "status", "current_stage") VALUES ($1, $2, $3)', doc_id, 'Processing', 'Detection')
                return doc_id, pic_id

    async def _save_segments_internal(self, conn: asyncpg.Connection, text_id: int, segments: List) -> List[int]:
        """Internal helper to save segments using an existing connection to avoid deadlocks."""
        segment_ids = []
        for i, seg in enumerate(segments):
            s_id = await conn.fetchval(
                'INSERT INTO "Text_Segments" ("text_id", "segment_number", "segment_text", "confidence_score", "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax") VALUES ($1, $2, $3, $4, $5, $6, $7, $8) RETURNING "segment_id"',
                text_id, i+1, seg.text, seg.confidence, seg.bbox[0], seg.bbox[1], seg.bbox[2], seg.bbox[3]
            )
            segment_ids.append(s_id)
        return segment_ids

    async def save_htr_results(self, doc_id: int, pic_id: int, segments: List, lines: List, lang: str, model_ver: str, confidence_score: float):
        if not self.pool: return
        full_text = "\n".join([r.text for r in lines])
        text_hash = hashlib.sha256(full_text.encode()).hexdigest()
        
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                text_id = await conn.fetchval(
                    'INSERT INTO "Texts" ("document_id", "picture_id", "raw_text", "raw_text_sha256", "language_code", "model_version", "confidence_score") VALUES ($1, $2, $3, $4, $5, $6, $7) RETURNING "text_id"',
                    doc_id, pic_id, full_text, text_hash, lang, model_ver, confidence_score
                )
                # Pass existing connection to avoid pool exhaustion
                segment_ids = await self._save_segments_internal(conn, text_id, segments)
                
                line_data = []
                for line_res in lines:
                    assigned_segment_id = None
                    for seg_idx, seg in enumerate(segments):
                        sx1, sy1, sx2, sy2 = seg.bbox
                        lx1, ly1, lx2, ly2 = line_res.bbox
                        line_center_x, line_center_y = (lx1 + lx2) / 2, (ly1 + ly2) / 2
                        if sx1 <= line_center_x <= sx2 and sy1 <= line_center_y <= sy2:
                            assigned_segment_id = segment_ids[seg_idx]
                            break
                    line_data.append((text_id, assigned_segment_id, line_res.line_number, line_res.text, line_res.recognition_confidence, line_res.bbox[0], line_res.bbox[1], line_res.bbox[2], line_res.bbox[3]))
                
                await conn.executemany('INSERT INTO "Text_Lines" ("text_id", "segment_id", "line_number", "line_text", "confidence_score", "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax") VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)', line_data)

    async def update_status(self, doc_id: int, status: str, stage: Optional[str] = None, error: Optional[str] = None):
        if not self.pool: return
        async with self.pool.acquire() as conn:
            await conn.execute('UPDATE "Processing_Status" SET "status" = $1, "current_stage" = $2, "error_log" = $3, "updated_at" = CURRENT_TIMESTAMP WHERE "document_id" = $4', status, stage, error, doc_id)

    async def clear_image_data(self, file_hash: str) -> Optional[str]:
        if not self.pool: return None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow('SELECT "file_path" FROM "Pictures" WHERE "sha256_hash" = $1', file_hash)
            storage_key = row["file_path"] if row else None
            async with conn.transaction():
                pic_row = await conn.fetchrow('SELECT "picture_id", "document_id" FROM "Pictures" WHERE "sha256_hash" = $1', file_hash)
                if pic_row:
                    pic_id, doc_id = pic_row["picture_id"], pic_row["document_id"]
                    await conn.execute('DELETE FROM "Texts" WHERE "picture_id" = $1', pic_id)
                    await conn.execute('DELETE FROM "Processing_Status" WHERE "document_id" = $1', doc_id)
                    await conn.execute('DELETE FROM "Pictures" WHERE "picture_id" = $1', pic_id)
                    await conn.execute('DELETE FROM "Documents" WHERE "document_id" = $1', doc_id)
            return storage_key

    async def purge_orphaned_documents(self) -> int:
        if not self.pool: return 0
        async with self.pool.acquire() as conn:
            result = await conn.execute('DELETE FROM "Documents" WHERE "document_id" NOT IN (SELECT "document_id" FROM "Pictures")')
            if result and "DELETE" in result:
                try: return int(result.split(" DELETE ")[1].split(" ")[0])
                except (ValueError, IndexError): return 0
            return 0