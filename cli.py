import argparse
import sys
import logging
import asyncio
from pathlib import Path

from htr_core.service import HTRService
from htr_core.core import LANGUAGE_MAP
from htr_core.exceptions import HTRCoreError
from htr_core.config import list_languages_with_metadata, clear_validation_cache

# Logging settings
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("cli")

async def run_pipeline(args):
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"The provided path '{args.input}' does not exist.")
        sys.exit(1)

    print("\n" + "="*50)
    print(" SYSTEM INITIALIZATION")
    print("="*50)
    
    try:
        print(f"[*] Loading HTR models for language: {args.lang}...")
        # Note: mode is NOT passed to constructor anymore - it goes to process_image()
        service = HTRService(language=args.lang, device=args.device)
        print("[*] Connecting to ArchXAI PostgreSQL database...")
        await service.start()
        print("[+] System ready.")
    except Exception as e:
        logger.critical(f"Critical failure: {e}")
        sys.exit(1)

    # File search
    if input_path.is_dir():
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.tif', '*.tiff', '*.bmp']
        files_to_process = []
        for ext in extensions: 
            files_to_process.extend(input_path.rglob(ext))
        print(f"[*] Found {len(files_to_process)} images.")
    else:
        files_to_process = [input_path]

    success_count, fail_count, skipped_count = 0, 0, 0

    print("\n" + "="*50)
    print(" PROCESSING PIPELINE START")
    if args.alternative:
        print(" MODE: Alternative Processing (Allowing multiple models)")
    elif args.rerun:
        print(" MODE: Full Rerun (Cleaning previous data)")
    else:
        print(" MODE: Standard (Skipping already processed)")
    print("="*50)

    for img_path in files_to_process:
        print(f"\n>>> Processing: {img_path.name}")
        try:
            # Pass mode to process_image() instead of constructor (matches api.py)
            result = await service.process_image(
                img_path, 
                doc_type=args.doc_type, 
                rerun=args.rerun, 
                alternative=args.alternative,
                mode=args.mode
            )

            if result["status"] == "skipped":
                print(f"[S] Image already processed. Skipping.")
                # Print a short preview of the text so the user can see what already exists
                print(f"    Preview: {result['text'][:100]}...") 
                skipped_count += 1
                continue

            if result["status"] == "success":
                # PERFORMANCE REPORT
                m = result.get("metrics")
                if m:
                    print("="*30)
                    print(" PERFORMANCE REPORT")
                    print("="*30)
                    print(f" Model Version:   {result.get('model_version')}")
                    print(f" Total Time:      {m['total_time']:.2f}s")
                    print(f"  - Detection:    {m['det_time']:.2f}s")
                    print(f"  - Recognition:  {m['rec_time']:.2f}s")
                    print(f"  - Avg Rec Conf: {m['avg_conf']:.3f}")
                    print(f" Lines per second:{m['lines_per_sec']:.2f} lines/s")
                    print("="*30)

                # Export to file if output directory is specified
                if args.output_dir:
                    out_dir = Path(args.output_dir)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    lines = result.get("lines", [])
                    full_text = "\n".join([f"{i+1:02d}. {l['text']}" for i, l in enumerate(lines)])
                    # Add model version to filename so different models don't overwrite each other
                    model_slug = result.get('model_version', 'default').replace('/', '_').replace('@', '_')
                    out_file = out_dir / f"{img_path.stem}_{model_slug}.txt"
                    out_file.write_text(full_text, encoding="utf-8")

                print(f"[+] Successfully processed: {img_path.name}")
                success_count += 1

        except Exception as e:
            fail_count += 1
            logger.error(f"[-] Failed {img_path.name}: {e}")

    print("\n" + "="*50)
    print(" FINAL EXECUTION SUMMARY")
    print("="*50)
    print(f" Total: {len(files_to_process)} | Success: {success_count} | Skipped: {skipped_count} | Failed: {fail_count}")
    print("="*50 + "\n")
    
    await service.stop()

def main():
    # Get available languages dynamically from config
    available_langs = sorted(LANGUAGE_MAP.keys())
    
    parser = argparse.ArgumentParser(
        description=f"ArchXAI HTR CLI - Supported languages: {', '.join(available_langs)}",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", help="File or directory")
    
    # Use available languages from LANGUAGE_MAP for dynamic choices
    lang_choices = [l.capitalize() for l in available_langs]
    parser.add_argument("--lang", choices=lang_choices, default="Finnish", help="Language of the text")
    parser.add_argument("--mode", choices=["Fast", "Balanced", "Accurate"], default="Balanced", 
                        help="Inference confidence mode (Fast, Balanced, Accurate)")
    parser.add_argument("--device", default=None, help="Device to use (e.g. 'cuda' or 'cpu')")
    parser.add_argument("--output-dir", help="Directory to save .txt exports")
    parser.add_argument("--doc-type", default="Historical_Manuscript", help="Document category for DB")
    
    # Functional flags
    parser.add_argument("--rerun", action="store_true", help="Force re-process: delete previous DB and MinIO data")
    parser.add_argument("--alternative", action="store_true", help="Allow storing new results for the same image using a different model")
    
    # Utility commands
    parser.add_argument("--list-langs", action="store_true", help="List all available languages with metadata")
    parser.add_argument("--clear-cache", action="store_true", help="Clear model validation cache")
    
    args = parser.parse_args()

    # Handle utility commands
    if args.list_langs:
        from htr_core.config import get_language_descriptions
        print("\n" + "="*50)
        print(" AVAILABLE LANGUAGES")
        print("="*50)
        for lang, repo in LANGUAGE_MAP.items():
            desc = get_language_descriptions().get(lang)
            print(f"  - {lang.capitalize():12} → {repo}")
            if desc:
                print(f"    Description: {desc}")
        print("="*50 + "\n")
        return
    
    if args.clear_cache:
        from htr_core.config import clear_validation_cache
        count = clear_validation_cache()
        print(f"✅ Cleared {count} entries from model validation cache.")
        return

    try:
        asyncio.run(run_pipeline(args))
    except KeyboardInterrupt:
        print("\n[!] Process interrupted by user.")
        sys.exit(0)

if __name__ == "__main__":
    main()