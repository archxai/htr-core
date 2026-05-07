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
        
        Using a connection pool (asyncpg.create_pool) is critical for production 
        to avoid the overhead of opening/closing connections for every query 
        and to support concurrent access.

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
        
        This allows the system to skip the expensive AI recognition phase 
        if the image has already been processed.

        Args:
            file_hash: The calculated SHA256 hash of the image file.
            
        Returns:
            The transcription text if found; otherwise, None.
        """
        if not self.pool:
            return None

        try:
            async with self.pool.acquire() as conn:
                # Perform a JOIN between Pictures and Texts to link the 
                # file hash directly to its resulting transcription.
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
        
        This is used during the '--rerun' operation to ensure that previous 
        incorrect or outdated results are deleted before new ones are written.
        
        Args:
            file_hash: The SHA256 hash of the image to be cleared.
            
        Raises:
            HTRDatabaseError: If the deletion process fails.
        """
        if not self.pool:
            return

        try:
            async with self.pool.acquire() as conn:
                # Wrap in a transaction to ensure atomicity; we don't want 
                # to delete the text but keep the 'Processing' status.
                async with conn.transaction():
                    # 1. Retrieve the picture_id associated with the hash
                    pic_id = await conn.fetchval(
                        'SELECT "picture_id" FROM "Pictures" WHERE "sha256_hash" = $1',
                        file_hash
                    )
                    
                    if pic_id:
                        # 2. Remove results from the Texts table
                        await conn.execute('DELETE FROM "Texts" WHERE "picture_id" = $1', pic_id)
                        
                        # 3. Retrieve and remove the associated processing status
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
        
        Args:
            doc_type: The category of the document (e.g., 'Manuscript').
            file_path: Path to the image file.
            
        Returns:
            A tuple of (document_id, picture_id) if successful; otherwise, None.
        """
        if not self.pool:
            return None

        file_hash = self._calculate_sha256(file_path)
        abs_path = str(Path(file_path).absolute())

        async with self.pool.acquire() as conn:
            async with conn.transaction():
                try:
                    # 1. Create the parent Document record
                    doc_id = await conn.fetchval(
                        'INSERT INTO "Documents" ("document_type") VALUES ($1) RETURNING "document_id"',
                        doc_type
                    )

                    # 2. Create the Picture record.
                    # Use ON CONFLICT to ensure the same file isn't duplicated, 
                    # but updated to the current document_id.
                    pic_id = await conn.fetchval(
                        '''INSERT INTO "Pictures" ("document_id", "sha256_hash", "file_path") 
                           VALUES ($1, $2, $3) 
                           ON CONFLICT ("sha256_hash") DO UPDATE SET "document_id" = EXCLUDED."document_id" 
                           RETURNING "picture_id"''',
                        doc_id, file_hash, abs_path
                    )

                    # 3. Initialize the processing state machine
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
            # We do not raise an exception here to prevent a non-critical status 
            # update from crashing the entire AI pipeline.

    async def save_htr_results(self, doc_id: int, pic_id: int, results: List[LineResult], lang: str, model_ver: str):
        """
        Persists the final transcribed text and AI metadata to the database.
        
        Args:
            doc_id: The ID of the parent document.
            pic_id: The ID of the processed image.
            results: List of Pydantic LineResult objects.
            lang: The language code used for transcription.
            model_ver: Version string of the HTR model used.
        """
        if not self.pool or not results:
            return

        full_text = "\n".join([r.text for r in results])
        text_hash = hashlib.sha256(full_text.encode()).hexdigest()

        try:
            async with self.pool.acquire() as conn:
                async with conn.transaction():
                    # Use ON CONFLICT DO NOTHING to prevent unique constraint 
                    # violations if the exact same text is re-saved.
                    await conn.execute(
                        '''INSERT INTO "Texts" ("document_id", "picture_id", "raw_text", "raw_text_sha256", 
                           "language_code", "model_version") 
                           VALUES ($1, $2, $3, $4, $5, $6) 
                           ON CONFLICT ("raw_text_sha256") DO NOTHING''',
                        doc_id, pic_id, full_text, text_hash, lang, model_ver
                    )
        except asyncpg.PostgresError as e:
            logger.error(f"DB Error in save_htr_results: {e}")
            raise HTRDatabaseError(f"Failed to save results: {e}")

    def _calculate_sha256(self, file_path: str) -> str:
        """
        Calculates the SHA256 hash of a file.
        
        Reading the file in chunks (4096 bytes) ensures that large high-resolution 
        TIF images do not cause Out-Of-Memory (OOM) errors.
        """
        sha256_hash = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            return sha256_hash.hexdigest()
        except OSError as e:
            logger.error(f"File read error during hashing: {e}")
            raise HTRDatabaseError(f"Could not calculate file hash: {e}")