import argparse
import sys
import logging
import traceback
import asyncio
from pathlib import Path
from PIL import Image

# Import core HTR components and database handlers
from htr_core import HTRStandaloneProcessor, LANGUAGE_MAP
from htr_core.database import AsyncArchXAIDatabaseHandler, HTRDatabaseError
from htr_core.core import HTRInferenceError

# --- LOGGING CONFIGURATION ---
# Production-grade logging format for better observability in server logs
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("cli")

async def run_pipeline(args):
    """
    Asynchronous orchestrator for the HTR processing pipeline.
    
    This function manages the lifecycle of the AI processor and the 
    database handler. It implements a hybrid execution model:
    1. Database I/O is asynchronous (non-blocking) via asyncpg.
    2. AI Inference is synchronous (blocking) as PyTorch is compute-bound.
    
    The pipeline includes an 'Identity Guard' that prevents redundant 
    processing of images already present in the database.
    """
    # 1. Input Validation
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"The provided path '{args.input}' does not exist.")
        sys.exit(1)

    # --- 2. SYSTEM INITIALIZATION ---
    print("\n" + "="*50)
    print(" SYSTEM INITIALIZATION")
    print("="*50)
    
    try:
        # Initialize AI Engine
        # Model loading is a one-time synchronous task during startup.
        print(f"[*] Loading HTR models for language: {args.lang}...")
        processor = HTRStandaloneProcessor(
            language=args.lang, 
            device=args.device,
            mode=args.mode
        )
        
        # Initialize Asynchronous DB Handler
        print("[*] Connecting to ArchXAI PostgreSQL database via .env config...")
        db = AsyncArchXAIDatabaseHandler()
        
        try:
            await db.connect()
            print("[+] Database connection successful.")
        except HTRDatabaseError as e:
            print(f"[!] Warning: {e}. Running in FILE-ONLY mode.")
            # db.is_available remains False, allowing the loop to skip DB-dependent steps.
            
    except Exception as e:
        logger.critical(f"Critical failure during initialization: {e}")
        sys.exit(1)

    # --- 3. FILE DISCOVERY ---
    if input_path.is_dir():
        print(f"[*] Scanning directory: {input_path}")
        # Recursive search for common image formats
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff', '*.bmp']
        files_to_process = []
        for ext in extensions:
            files_to_process.extend(input_path.rglob(ext))
        print(f"[*] Found {len(files_to_process)} images to process.")
    else:
        files_to_process = [input_path]

    # --- 4. MAIN PROCESSING LOOP ---
    success_count = 0
    fail_count = 0
    skipped_count = 0

    print("\n" + "="*50)
    print(" PROCESSING PIPELINE START")
    print("="*50)

    for img_path in files_to_process:
        print(f"\n>>> Processing: {img_path.name}")
        doc_id, pic_id = None, None
        
        try:
            # --- STEP 0: IDENTITY GUARD (Pre-AI Check) ---
            # Calculate SHA256 hash immediately to verify if this image exists in the DB.
            # This prevents wasting expensive GPU cycles on previously processed files.
            file_hash = db._calculate_sha256(str(img_path))

            if db.is_available and not args.rerun:
                existing_text = await db.get_transcription_by_hash(file_hash)
                if existing_text:
                    print(f"[S] Image already processed. Skipping AI inference.")
                    print(f"    Below text (first 200 chars) found in db. (Use --rerun to force re-processing)")
                    print(f"    {existing_text[:200]}...") # Show a snippet of the existing transcription
                    skipped_count += 1
                    continue # Jump to next image immediately
                else:
                    print(f"[*] No existing record found in DB for this image. Proceeding with AI inference.")  
                    

            # --- STEP A: RERUN PURGE ---
            # If --rerun is active, we delete previous results for this image 
            # to ensure a clean overwrite of the transcription.
            if args.rerun and db.is_available:
                await db.clear_image_data(file_hash)
                print(f"[*] --rerun active: Cleared previous records for {img_path.name}")

            # --- STEP B: DATABASE SETUP ---
            # Register the document and image if the DB is available.
            if db.is_available:
                try:
                    db_init = await db.initialize_document(
                        doc_type=args.doc_type, 
                        file_path=str(img_path)
                    )
                    if db_init:
                        doc_id, pic_id = db_init
                        await db.update_status(doc_id, "Processing", stage="Recognition")
                except HTRDatabaseError as e:
                    logger.warning(f"DB error during init for {img_path.name}: {e}")

            # --- STEP C: AI PROCESSING ---
            # Only reaches this point if: (Image NOT in DB) OR (--rerun is True).
            img = Image.open(img_path).convert("RGB")
            # Inference is a blocking call to utilize GPU/CPU effectively.
            results = processor.process(img)

            # --- STEP D: PERSISTENCE ---
            # Save AI results to the PostgreSQL database.
            if doc_id and pic_id and db.is_available:
                try:
                    await db.save_htr_results(
                        doc_id=doc_id, 
                        pic_id=pic_id, 
                        results=results, 
                        lang=args.lang.lower(), 
                        model_ver="TrOCR-v1-Production"
                    )
                    await db.update_status(doc_id, "Completed", stage="Finished")
                except HTRDatabaseError as e:
                    logger.error(f"Failed to save results to DB for {img_path.name}: {e}")

            # --- STEP E: LOCAL FILE EXPORT ---
            # Optional: Save results to a local .txt file for quick verification.
            if args.output_dir:
                out_dir = Path(args.output_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                
                # Format results as a numbered list for readability
                full_text = "\n".join([f"{r.line_number:02d}. {r.text}" for r in results])
                output_file = out_dir / f"{img_path.stem}.txt"
                output_file.write_text(full_text, encoding="utf-8")

            print(f"[+] Successfully processed: {img_path.name}")
            success_count += 1

        except (HTRInferenceError, Exception) as e:
            fail_count += 1
            logger.error(f"[-] Failed to process {img_path.name}: {e}")
            # Log the crash to the database for auditing purposes
            if doc_id and db.is_available:
                await db.update_status(doc_id, "Error", stage="Crash", error=str(e))
            logger.debug(traceback.format_exc())

    # --- 5. FINAL EXECUTION SUMMARY ---
    print("\n" + "="*50)
    print(" FINAL EXECUTION SUMMARY")
    print("="*50)
    print(f" Total images found:      {len(files_to_process)}")
    print(f" Successfully processed:  {success_count}")
    print(f" Skipped (Already in DB): {skipped_count}")
    print(f" Failed:                  {fail_count}")
    if args.output_dir:
        print(f" Local results saved to: {args.output_dir}")
    print("="*50 + "\n")
    
    # Close connection pool gracefully
    await db.disconnect()

def main():
    """
    Entry point for the HTR CLI.
    Parses arguments and kicks off the asynchronous event loop.
    """
    parser = argparse.ArgumentParser(
        description="ArchXAI HTR Production CLI - Process images and save to PostgreSQL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Positional argument: file or directory
    parser.add_argument("input", help="Path to a single image file or a folder containing images")
    
    # Language selection
    lang_choices = [l.capitalize() for l in LANGUAGE_MAP.keys()]
    parser.add_argument(
        "--lang", 
        choices=lang_choices, 
        default="Finnish", 
        help=f"Target language for transcription. Choices: {', '.join(lang_choices)}"
    )
    
    # Inference sensitivity mode
    parser.add_argument(
        "--mode", 
        choices=["Fast", "Balanced", "Detailed"], 
        default="Balanced", 
        help="Confidence threshold mode. 'Detailed' is most sensitive."
    )
    
    # Hardware acceleration
    parser.add_argument(
        "--device", 
        default=None, 
        help="Compute device: 'cuda' or 'cpu'. If omitted, auto-detects."
    )
    
    # Local file output
    parser.add_argument(
        "--output-dir", 
        help="Optional: Directory to save transcription .txt files locally"
    )
    
    # Document classification
    parser.add_argument(
        "--doc-type", 
        default="Historical_Manuscript", 
        help="The document type category to be stored in the database"
    )

    # RERUN FLAG: Bypasses Identity Guard and overwrites existing data
    parser.add_argument(
        "--rerun", 
        action="store_true", 
        help="Force re-processing of images even if they exist in the database. Overwrites previous results."
    )

    args = parser.parse_args()

    # Initialize and run the async pipeline
    try:
        asyncio.run(run_pipeline(args))
    except KeyboardInterrupt:
        print("\n[!] Execution interrupted by user.")
        sys.exit(0)

if __name__ == "__main__":
    main()