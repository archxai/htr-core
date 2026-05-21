import hashlib
import logging
import os
from typing import List, Optional, Tuple, Union
from pathlib import Path
from dotenv import load_dotenv
import asyncpg
from .exceptions import HTRDatabaseError

# Load .env variables
load_dotenv()
logger = logging.getLogger("htr_core.db")

class AsyncArchXAIDatabaseHandler:
    def __init__(self):
        # Configuration based on your .env file
        self.host = os.getenv("DB_HOST", "localhost")
        self.port = int(os.getenv("DB_PORT", 5432))
        self.dbname = os.getenv("DB_NAME", "archxai_db")
        self.user = os.getenv("DB_USER", "archxai_user")
        self.password = os.getenv("DB_PASS", "archxai_pass123")
        
        self.pool: Optional[asyncpg.Pool] = None
        self.is_available = False

    async def connect(self):
        """Creates a connection pool to the PostgreSQL database."""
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
            logger.info(f"Successfully connected to database {self.dbname} at {self.host}")
        except Exception as e:
            self.is_available = False
            raise HTRDatabaseError(f"DB connection failed: {e}")

    async def disconnect(self):
        """Closes the connection pool."""
        if self.pool: 
            await self.pool.close()
            logger.info("Database connection pool closed.")

    def _calculate_sha256(self, file_path_or_bytes: Union[str, Path, bytes]) -> str:
        """Calculates the SHA256 hash of a file or byte stream to prevent duplicates."""
        sha256 = hashlib.sha256()
        if isinstance(file_path_or_bytes, (str, Path)):
            with open(file_path_or_bytes, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    sha256.update(chunk)
        else:
            sha256.update(file_path_or_bytes)
        return sha256.hexdigest()

    async def get_transcription(self, file_hash: str, model_version: Optional[str] = None) -> Optional[str]:
        """
        Retrieves the transcription based on the image hash.
        If model_version is provided, it fetches only the version for that specific model.
        """
        if not self.pool: return None
        async with self.pool.acquire() as conn:
            if model_version:
                # Retrieve result only for a specific model version for this image
                row = await conn.fetchrow(
                    '''SELECT t."raw_text" FROM "Texts" t 
                       JOIN "Pictures" p ON t."picture_id" = p."picture_id" 
                       WHERE p."sha256_hash" = $1 AND t."model_version" = $2''', 
                    file_hash, model_version
                )
            else:
                # Retrieve any existing result
                row = await conn.fetchrow(
                    '''SELECT t."raw_text" FROM "Texts" t 
                       JOIN "Pictures" p ON t."picture_id" = p."picture_id" 
                       WHERE p."sha256_hash" = $1''', 
                    file_hash
                )
            return row["raw_text"] if row else None

    async def initialize_document(self, doc_type: str, storage_key: str, file_hash: str) -> Tuple[int, int]:
        """
        Initializes the document and image in the database.
        storage_key is the MinIO object key.
        """
        if not self.pool: return None, None
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                # 1. Create document
                doc_id = await conn.fetchval(
                    'INSERT INTO "Documents" ("document_type") VALUES ($1) RETURNING "document_id"', 
                    doc_type
                )
                
                # 2. Create image (or update connection to document if hash already exists)
                pic_id = await conn.fetchval(
                    '''INSERT INTO "Pictures" ("document_id", "sha256_hash", "file_path") 
                       VALUES ($1, $2, $3) 
                       ON CONFLICT ("sha256_hash") 
                       DO UPDATE SET "document_id" = EXCLUDED."document_id" 
                       RETURNING "picture_id"''', 
                    doc_id, file_hash, storage_key
                )
                
                # 3. Set processing status
                await conn.execute(
                    'INSERT INTO "Processing_Status" ("document_id", "status", "current_stage") VALUES ($1, $2, $3)', 
                    doc_id, 'Processing', 'Detection'
                )
                
                return doc_id, pic_id

    async def save_htr_results(self, doc_id: int, pic_id: int, results: List, lang: str, model_ver: str, confidence_score: float):
        """Saves HTR results (Master text and individual lines)."""
        if not self.pool: return
        
        full_text = "\n".join([r.text for r in results])
        text_hash = hashlib.sha256(full_text.encode()).hexdigest()
        
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                # CHANGE: Removed 'ON CONFLICT' because we want to allow multiple versions 
                # of the same text from different models. Performing a clean INSERT now.
                text_id = await conn.fetchval(
                    '''INSERT INTO "Texts" ("document_id", "picture_id", "raw_text", "raw_text_sha256", "language_code", "model_version", "confidence_score") 
                       VALUES ($1, $2, $3, $4, $5, $6, $7) 
                       RETURNING "text_id"''',
                    doc_id, pic_id, full_text, text_hash, lang, model_ver, confidence_score
                )
                
                line_data = [
                    (
                        text_id, 
                        r.line_number, 
                        r.text, 
                        r.recognition_confidence, 
                        r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3]
                    ) for r in results
                ]
                
                await conn.executemany(
                    '''INSERT INTO "Text_Lines" ("text_id", "line_number", "line_text", "confidence_score", "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax") 
                       VALUES ($1, $2, $3, $4, $5, $6, $7, $8)''', 
                    line_data
                )

    async def update_status(self, doc_id: int, status: str, stage: Optional[str] = None, error: Optional[str] = None):
        """Updates the processing status of the document."""
        if not self.pool: return
        async with self.pool.acquire() as conn:
            await conn.execute(
                'UPDATE "Processing_Status" SET "status" = $1, "current_stage" = $2, "error_log" = $3, "updated_at" = CURRENT_TIMESTAMP WHERE "document_id" = $4', 
                status, stage, error, doc_id
            )

    async def clear_image_data(self, file_hash: str) -> Optional[str]:
        """
        Deletes image-related data from the database.
        Returns the storage_key so the image can also be deleted from MinIO.
        """
        if not self.pool: return None
        async with self.pool.acquire() as conn:
            # 1. Retrieve storage_key before deletion
            row = await conn.fetchrow('SELECT "file_path" FROM "Pictures" WHERE "sha256_hash" = $1', file_hash)
            storage_key = row["file_path"] if row else None
            
            async with conn.transaction():
                # Retrieve pic_id and doc_id for deletion purposes
                pic_row = await conn.fetchrow('SELECT "picture_id", "document_id" FROM "Pictures" WHERE "sha256_hash" = $1', file_hash)
                
                if pic_row:
                    pic_id = pic_row["picture_id"]
                    doc_id = pic_row["document_id"]
                    
                    # Delete child elements
                    await conn.execute('DELETE FROM "Texts" WHERE "picture_id" = $1', pic_id)
                    await conn.execute('DELETE FROM "Processing_Status" WHERE "document_id" = $1', doc_id)
                    await conn.execute('DELETE FROM "Pictures" WHERE "picture_id" = $1', pic_id)
                    
                    # Delete parent (Document)
                    await conn.execute('DELETE FROM "Documents" WHERE "document_id" = $1', doc_id)
                    
            return storage_key

    async def purge_orphaned_documents(self) -> int:
        """
        Finds and deletes all documents that do not have any 
        linked images (Pictures). Returns the number of deleted documents.
        """
        if not self.pool: return 0
        async with self.pool.acquire() as conn:
            # Delete documents not found in the Pictures table
            result = await conn.execute(
                '''DELETE FROM "Documents" 
                   WHERE "document_id" NOT IN (SELECT "document_id" FROM "Pictures")'''
            )
            # Return the number of deleted rows (parsed from Postgres response message)
            if result and "DELETE" in result:
                try:
                    return int(result.split(" DELETE ")[1].split(" ")[0])
                except (ValueError, IndexError):
                    return 0
            return 0