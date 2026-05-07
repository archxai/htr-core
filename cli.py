import argparse
import sys
import logging
import traceback
import asyncio  # REQUIRED for the new async database handler
from pathlib import Path
from PIL import Image

# Import from the htr_core package
from htr_core import HTRStandaloneProcessor, LANGUAGE_MAP
from htr_core.database import AsyncArchXAIDatabaseHandler, HTRDatabaseError
from htr_core.core import HTRInferenceError

# --- LOGGING CONFIGURATION ---
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("cli")

async def run_pipeline(args):
    """
    Async wrapper for the HTR processing pipeline.
    Handles the lifecycle of the AI processor and the Async DB handler.
    """
    # 1. Validate Input Path
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"The provided path '{args.input}' does not exist.")
        sys.exit(1)

    # --- 2. SYSTEM INITIALIZATION ---
    print("\n" + "="*50)
    print(" SYSTEM INITIALIZATION")
    print("="*50)
    
    try:
        # Initialize AI Engine (Synchronous initialization is fine)
        print(f"[*] Loading HTR models for language: {args.lang}...")
        processor = HTRStandaloneProcessor(
            language=args.lang, 
            device=args.device,
            mode=args.mode
        )
        
        # Initialize Async DB Handler
        print("[*] Connecting to ArchXAI PostgreSQL database via .env config...")
        db = AsyncArchXAIDatabaseHandler()
        
        try:
            await db.connect()
            print("[+] Database connection successful.")
        except HTRDatabaseError as e:
            print(f"[!] Warning: {e}. Running in FILE-ONLY mode.")
            # db.is_available will be False, allowing the loop to handle it
            
    except Exception as e:
        logger.critical(f"Critical failure during initialization: {e}")
        sys.exit(1)

    # --- 3. FILE DISCOVERY ---
    if input_path.is_dir():
        print(f"[*] Scanning directory: {input_path}")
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

    print("\n" + "="*50)
    print(" PROCESSING PIPELINE START")
    print("="*50)

    for img_path in files_to_process:
        print(f"\n>>> Processing: {img_path.name}")
        doc_id, pic_id = None, None
        
        try:
            # Step A: Database Setup (Optional/Soft-fail)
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

            # Step B: AI Processing (Synchronous AI call)
            img = Image.open(img_path).convert("RGB")
            # Note: processor.process is still sync, which is correct for PyTorch
            results = processor.process(img)

            # Step C: Save Results to Database (Async)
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

            # Step D: Save Results to Local File (If requested)
            if args.output_dir:
                out_dir = Path(args.output_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                
                # Format results as numbered lines
                full_text = "\n".join([f"{r.line_number:02d}. {r.text}" for r in results])
                output_file = out_dir / f"{img_path.stem}.txt"
                output_file.write_text(full_text, encoding="utf-8")

            print(f"[+] Successfully processed: {img_path.name}")
            success_count += 1

        except (HTRInferenceError, Exception) as e:
            fail_count += 1
            logger.error(f"[-] Failed to process {img_path.name}: {e}")
            if doc_id and db.is_available:
                await db.update_status(doc_id, "Error", stage="Crash", error=str(e))
            logger.debug(traceback.format_exc())

    # --- 5. FINAL SUMMARY ---
    print("\n" + "="*50)
    print(" FINAL EXECUTION SUMMARY")
    print("="*50)
    print(f" Total images found:   {len(files_to_process)}")
    print(f" Successfully processed: {success_count}")
    print(f" Failed/Skipped:       {fail_count}")
    if args.output_dir:
        print(f" Local results saved to: {args.output_dir}")
    print("="*50 + "\n")
    
    # Graceful disconnect
    await db.disconnect()

def main():
    parser = argparse.ArgumentParser(
        description="ArchXAI HTR Production CLI - Process images and save to PostgreSQL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument("input", help="Path to a single image file or a folder containing images")
    
    lang_choices = [l.capitalize() for l in LANGUAGE_MAP.keys()]
    parser.add_argument(
        "--lang", 
        choices=lang_choices, 
        default="Finnish", 
        help=f"Target language for transcription. Choices: {', '.join(lang_choices)}"
    )
    
    parser.add_argument(
        "--mode", 
        choices=["Fast", "Balanced", "Detailed"], 
        default="Balanced", 
        help="Confidence threshold mode. 'Detailed' is most sensitive."
    )
    
    parser.add_argument(
        "--device", 
        default=None, 
        help="Compute device: 'cuda' or 'cpu'. If omitted, auto-detects."
    )
    
    parser.add_argument(
        "--output-dir", 
        help="Optional: Directory to save transcription .txt files locally"
    )
    
    parser.add_argument(
        "--doc-type", 
        default="Historical_Manuscript", 
        help="The document type category to be stored in the database"
    )

    args = parser.parse_args()

    # Run the async pipeline
    try:
        asyncio.run(run_pipeline(args))
    except KeyboardInterrupt:
        print("\n[!] Execution interrupted by user.")
        sys.exit(0)

if __name__ == "__main__":
    main()