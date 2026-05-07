import hashlib
import logging
import os
from typing import List, Optional, Tuple
from pathlib import Path

import asyncpg
from dotenv import load_dotenv
from .core import LineResult, HTRCoreError

# Load environment variables
load_dotenv()

logger = logging.getLogger("htr_core.db")

class HTRDatabaseError(HTRCoreError):
    """Raised when a database operation fails."""
    pass

class AsyncArchXAIDatabaseHandler:
    """
    Handles asynchronous database interactions using asyncpg.
    Manages connections, metadata, and HTR results.
    """

    def __init__(self):
        self.host = os.getenv("DB_HOST", "localhost")
        self.port = int(os.getenv("DB_PORT", 5432))
        self.dbname = os.getenv("DB_NAME", "archxai_db")
        self.user = os.getenv("DB_USER", "archxai_user")
        self.password = os.getenv("DB_PASS", "archxai_pass123")
        
        self.pool: Optional[asyncpg.Pool] = None
        self.is_available = False

    async def connect(self):
        """Initializes the connection pool."""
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
            logger.info("Database connection pool established.")
        except Exception as e:
            self.is_available = False
            logger.error(f"Failed to connect to database: {e}")
            raise HTRDatabaseError(f"Connection failed: {e}")

    async def disconnect(self):
        """Closes the connection pool."""
        if self.pool:
            await self.pool.close()
            logger.info("Database connection pool closed.")

    async def initialize_document(self, doc_type: str, file_path: str) -> Optional[Tuple[int, int]]:
        """Registers a new document and its associated image."""
        if not self.pool:
            return None

        file_hash = self._calculate_sha256(file_path)
        abs_path = str(Path(file_path).absolute())

        async with self.pool.acquire() as conn:
            async with conn.transaction():
                try:
                    # 1. Create Document
                    doc_id = await conn.fetchval(
                        'INSERT INTO "Documents" ("document_type") VALUES ($1) RETURNING "document_id"',
                        doc_type
                    )

                    # 2. Create Picture (with deduplication)
                    pic_id = await conn.fetchval(
                        '''INSERT INTO "Pictures" ("document_id", "sha256_hash", "file_path") 
                           VALUES ($1, $2, $3) 
                           ON CONFLICT ("sha256_hash") DO UPDATE SET "document_id" = EXCLUDED."document_id" 
                           RETURNING "picture_id"''',
                        doc_id, file_hash, abs_path
                    )

                    # 3. Init Status
                    await conn.execute(
                        'INSERT INTO "Processing_Status" ("document_id", "status", "current_stage") '
                        'VALUES ($1, $2, $3)',
                        doc_id, 'Processing', 'Detection'
                    )

                    return doc_id, pic_id
                except Exception as e:
                    logger.error(f"DB Error in initialize_document: {e}")
                    raise HTRDatabaseError(f"Failed to initialize document: {e}")

    async def update_status(self, doc_id: int, status: str, stage: Optional[str] = None, error: Optional[str] = None):
        """Updates the progress or error state of a document."""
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
        except Exception as e:
            logger.error(f"DB Error in update_status: {e}")
            # We don't raise here to prevent crashing the whole pipeline on a status update failure

    async def save_htr_results(self, doc_id: int, pic_id: int, results: List[LineResult], lang: str, model_ver: str):
        """Persists the transcribed text to the database."""
        if not self.pool or not results:
            return

        full_text = "\n".join([r.text for r in results])
        text_hash = hashlib.sha256(full_text.encode()).hexdigest()

        try:
            async with self.pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        '''INSERT INTO "Texts" ("document_id", "picture_id", "raw_text", "raw_text_sha256", 
                           "language_code", "model_version") 
                           VALUES ($1, $2, $3, $4, $5, $6) 
                           ON CONFLICT ("raw_text_sha256") DO NOTHING''',
                        doc_id, pic_id, full_text, text_hash, lang, model_ver
                    )
        except Exception as e:
            logger.error(f"DB Error in save_htr_results: {e}")
            raise HTRDatabaseError(f"Failed to save results: {e}")

    def _calculate_sha256(self, file_path: str) -> str:
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()