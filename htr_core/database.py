import hashlib
import logging
import os
from typing import List, Optional, Tuple
from pathlib import Path

import asyncpg
from dotenv import load_dotenv
from .core import LineResult, HTRCoreError

# Load environment variables from .env file for secret management
load_dotenv()

logger = logging.getLogger("htr_core.db")

class HTRDatabaseError(HTRCoreError):
    """Custom exception raised when a database operation fails."""
    pass

class AsyncArchXAIDatabaseHandler:
    """
    Handles asynchronous database interactions using asyncpg.
    
    This handler implements state-aware logic to track processed images via 
    SHA256 hashing, preventing redundant AI inference and managing 
    document metadata and transcription results.
    """

    def __init__(self):
        """Initializes connection parameters from environment variables."""
        self.host = os.getenv("DB_HOST", "localhost")
        self.port = int(os.getenv("DB_PORT", 5432))
        self.dbname = os.getenv("DB_NAME", "archxai_db")
        self.user = os.getenv("DB_USER", "archxai_user")
        self.password = os.getenv("DB_PASS", "archxai_pass123")
        
        self.pool: Optional[asyncpg.Pool] = None
        self.is_available = False

    async def connect(self):
        """
        Initializes the connection pool to the PostgreSQL database.
        
        Raises:
            HTRDatabaseError: If the connection pool cannot be established.
        """
        try:
            self.pool = await asyncpg.create_pool(
                user=self.user,
                password=self.password,
                database=self.dbname,
                host=self.host,
                port=self.port,
                min_size=1,
                max_size=10
            )
            self.is_available = True
            logger.info("Database connection pool established successfully.")
        except (asyncpg.PostgresError, OSError) as e:
            self.is_available = False
            logger.error(f"Failed to connect to database: {e}")
            raise HTRDatabaseError(f"Database connection failed: {e}")

    async def disconnect(self):
        """Gracefully closes the connection pool."""
        if self.pool:
            await self.pool.close()
            logger.info("Database connection pool closed.")

    async def get_transcription_by_hash(self, file_hash: str) -> Optional[str]:
        """
        Retrieves an existing transcription for a specific image hash.
        """
        if not self.pool:
            return None

        try:
            async with self.pool.acquire() as conn:
                row = await conn.fetchrow(
                    '''SELECT t."raw_text" 
                       FROM "Texts" t 
                       JOIN "Pictures" p ON t."picture_id" = p."picture_id" 
                       WHERE p."sha256_hash" = $1''',
                    file_hash
                )
                return row["raw_text"] if row else None
        except asyncpg.PostgresError as e:
            logger.error(f"DB Error in get_transcription_by_hash: {e}")
            return None

    async def clear_image_data(self, file_hash: str):
        """
        Purges all transcriptions and status records for a specific image hash.
        """
        if not self.pool:
            return

        try:
            async with self.pool.acquire() as conn:
                async with conn.transaction():
                    pic_id = await conn.fetchval(
                        'SELECT "picture_id" FROM "Pictures" WHERE "sha256_hash" = $1',
                        file_hash
                    )
                    
                    if pic_id:
                        # Because of ON DELETE CASCADE in SQL schema, deleting from "Texts" 
                        # will automatically delete associated "Text_Lines".
                        await conn.execute('DELETE FROM "Texts" WHERE "picture_id" = $1', pic_id)
                        
                        doc_id = await conn.fetchval(
                            'SELECT "document_id" FROM "Pictures" WHERE "picture_id" = $1',
                            pic_id
                        )
                        if doc_id:
                            await conn.execute(
                                'DELETE FROM "Processing_Status" WHERE "document_id" = $1', 
                                doc_id
                            )
                        
                        logger.info(f"Cleared previous data for hash {file_hash[:10]}...")
        except asyncpg.PostgresError as e:
            logger.error(f"DB Error in clear_image_data: {e}")
            raise HTRDatabaseError(f"Failed to clear image data: {e}")

    async def initialize_document(self, doc_type: str, file_path: str) -> Optional[Tuple[int, int]]:
        """
        Registers a new document and its associated image in the database.
        """
        if not self.pool:
            return None

        file_hash = self._calculate_sha256(file_path)
        abs_path = str(Path(file_path).absolute())

        async with self.pool.acquire() as conn:
            async with conn.transaction():
                try:
                    doc_id = await conn.fetchval(
                        'INSERT INTO "Documents" ("document_type") VALUES ($1) RETURNING "document_id"',
                        doc_type
                    )

                    pic_id = await conn.fetchval(
                        '''INSERT INTO "Pictures" ("document_id", "sha256_hash", "file_path") 
                           VALUES ($1, $2, $3) 
                           ON CONFLICT ("sha256_hash") DO UPDATE SET "document_id" = EXCLUDED."document_id" 
                           RETURNING "picture_id"''',
                        doc_id, file_hash, abs_path
                    )

                    await conn.execute(
                        'INSERT INTO "Processing_Status" ("document_id", "status", "current_stage") '
                        'VALUES ($1, $2, $3)',
                        doc_id, 'Processing', 'Detection'
                    )

                    return doc_id, pic_id
                except asyncpg.PostgresError as e:
                    logger.error(f"DB Error in initialize_document: {e}")
                    raise HTRDatabaseError(f"Failed to initialize document: {e}")

    async def update_status(self, doc_id: int, status: str, stage: Optional[str] = None, error: Optional[str] = None):
        """
        Updates the processing progress or error state of a document.
        """
        if not self.pool:
            return

        try:
            async with self.pool.acquire() as conn:
                await conn.execute(
                    '''UPDATE "Processing_Status" SET "status" = $1, "current_stage" = $2, 
                       "error_log" = $3, "updated_at" = CURRENT_TIMESTAMP 
                       WHERE "document_id" = $4''',
                    status, stage, error, doc_id
                )
        except asyncpg.PostgresError as e:
            logger.error(f"DB Error in update_status: {e}")

    async def save_htr_results(
        self, 
        doc_id: int, 
        pic_id: int, 
        results: List[LineResult], 
        lang: str, 
        model_ver: str, 
        confidence_score: float
    ):
        """
        Persists the final transcribed text and granular line-level metadata.
        
        This method ensures that both the master transcription (Texts table) 
        and the detailed line coordinates/confidence (Text_Lines table) 
        are saved atomically.

        Args:
            doc_id: The ID of the parent document.
            pic_id: The ID of the processed image.
            results: List of Pydantic LineResult objects.
            lang: The language code used for transcription.
            model_ver: Version string of the HTR model used.
            confidence_score: The overall average recognition confidence score.
        """
        if not self.pool or not results:
            return

        full_text = "\n".join([r.text for r in results])
        text_hash = hashlib.sha256(full_text.encode()).hexdigest()

        try:
            async with self.pool.acquire() as conn:
                async with conn.transaction():
                    # 1. Insert into "Texts" and retrieve the generated text_id
                    # We use ON CONFLICT to avoid duplicates, but we need the ID for the lines.
                    text_id = await conn.fetchval(
                        '''INSERT INTO "Texts" ("document_id", "picture_id", "raw_text", "raw_text_sha256", 
                           "language_code", "model_version", "confidence_score") 
                           VALUES ($1, $2, $3, $4, $5, $6, $7) 
                           ON CONFLICT ("raw_text_sha256") DO UPDATE SET "processed_at" = CURRENT_TIMESTAMP
                           RETURNING "text_id"''',
                        doc_id, pic_id, full_text, text_hash, lang, model_ver, confidence_score
                    )

                    # 2. Prepare granular data for bulk insertion into "Text_Lines"
                    # Map LineResult (bbox: xmin, ymin, xmax, ymax) to SQL columns
                    line_data = [
                        (
                            text_id, 
                            r.line_number, 
                            r.text, 
                            r.recognition_confidence, 
                            r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3]
                        ) 
                        for r in results
                    ]

                    # 3. Perform bulk insert using executemany for high performance
                    await conn.executemany(
                        '''INSERT INTO "Text_Lines" 
                           ("text_id", "line_number", "line_text", "confidence_score", 
                            "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax") 
                           VALUES ($1, $2, $3, $4, $5, $6, $7, $8)''',
                        line_data
                    )
                    
                    logger.info(f"Successfully saved master text and {len(results)} lines for doc {doc_id}.")

        except asyncpg.PostgresError as e:
            logger.error(f"DB Error in save_htr_results: {e}")
            raise HTRDatabaseError(f"Failed to save HTR results: {e}")

    def _calculate_sha256(self, file_path: str) -> str:
        """Calculates the SHA256 hash of a file using chunked reading."""
        sha256_hash = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            return sha256_hash.hexdigest()
        except OSError as e:
            logger.error(f"File read error during hashing: {e}")
            raise HTRDatabaseError(f"Could not calculate file hash: {e}")