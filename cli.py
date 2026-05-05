# cli.py
import argparse
import sys
import logging
from pathlib import Path
from PIL import Image

# Import from the htr_core package
# This requires that you have run 'pip install -e .' or that cli.py 
# is located in the same directory as the htr_core folder.
from htr_core import HTRStandaloneProcessor, LANGUAGE_MAP

# Set up logging to display the engine's internal events in the console
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("cli")

def main():
    parser = argparse.ArgumentParser(description="ArchXAI HTR Standalone CLI")
    parser.add_argument("input", help="Path to image (e.g., page.jpg)")
    
    # Create user-friendly language choices from the LANGUAGE_MAP keys
    # This converts ['finnish', 'swedish'...] to ['Finnish', 'Swedish'...]
    lang_choices = [l.capitalize() for l in LANGUAGE_MAP.keys()]
    parser.add_argument(
        "--lang", 
        choices=lang_choices, 
        default="Finnish", 
        help=f"Target language. Choices: {', '.join(lang_choices)}"
    )
    
    parser.add_argument(
        "--mode", 
        choices=["Fast", "Balanced", "Detailed"], 
        default="Balanced", 
        help="Processing mode (affects confidence thresholds)"
    )
    parser.add_argument(
        "--device", 
        default=None, 
        help="Computing device: 'cuda' or 'cpu' (defaults to auto-detect)"
    )
    parser.add_argument(
        "--output", 
        help="Path to save the transcription results (.txt)"
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"[-] ERROR: File '{args.input}' not found.")
        sys.exit(1)

    try:
        # 1. Load the image
        try:
            img = Image.open(input_path).convert("RGB")
        except Exception as e:
            print(f"[-] ERROR: Could not open image file '{input_path}': {e}")
            sys.exit(1)

        # 2. Initialize the processor
        # Note: We pass the language name (e.g., "Finnish"). 
        # HTRStandaloneProcessor handles the mapping to the HuggingFace repo internally.
        print(f"[*] Initializing processor for language: {args.lang}...")
        processor = HTRStandaloneProcessor(
            language=args.lang, 
            device=args.device,
            mode=args.mode
        )

        # 3. Execute processing
        print(f"[*] Processing image: {input_path.name}...")
        results = processor.process(img)

        # 4. Print results to the console
        print("\n" + "="*40)
        print(f" TRANSCRIPTION RESULTS ({args.lang})")
        print("="*40)
        
        full_text_lines = []
        if not results:
            print("No recognized text lines found in the image.")
        else:
            for r in results:
                # Formatting as "01. Text"
                line_str = f"{r.line_number:02d}. {r.text}"
                print(line_str)
                full_text_lines.append(line_str)
        
        print("="*40 + "\n")

        # 5. Save to file if output path is provided
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write("\n".join(full_text_lines))
            print(f"[+] Results successfully saved to: {args.output}")

    except Exception as e:
        print(f"[-] CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()