#!/usr/bin/env python3
"""
ArchXAI HTR CLI
Command-line interface for batch processing handwritten text recognition.
"""
import argparse
import asyncio
import os
from pathlib import Path

from htr_core.config import LANGUAGE_MAP
from htr_core.service import HTRService


async def run(args):
    """Run HTR processing for all input files."""
    if args.device:
        # nafrec engines read the device from the environment (see htr_core.config)
        os.environ["ARCHXAI_DEVICE"] = args.device
    service = HTRService()
    await service.start()

    try:
        path = Path(args.input)
        if path.is_file():
            files = [path]
        else:
            files = [
                f for f in path.rglob('*')
                if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}
            ]

        for file_path in files:
            result = await service.process_image(
                image_input=file_path,
                language=args.lang,
                mode=args.mode,
                cyrillic=args.cyrillic,
                doc_type=args.doc_type,
                alternative=args.alternative,
                merge_lines=not args.no_merge,
                rerun=args.rerun,
                original_filename=file_path.name,
            )
            confidence = result.get('confidence')
            print(f"{file_path}: {result.get('status', 'unknown')} | "
                  f"lines={len(result.get('lines', []))} | "
                  f"confidence={'n/a' if confidence is None else f'{confidence:.3f}'} | "
                  f"text_id={result.get('text_id')}")
    finally:
        await service.stop()


def main():
    parser = argparse.ArgumentParser(
        description="ArchXAI HTR - Batch process handwritten text recognition"
    )
    parser.add_argument(
        'input',
        help="Input file or directory containing images"
    )
    parser.add_argument(
        '--lang',
        choices=sorted(LANGUAGE_MAP),
        default='finnish',
        help="Language for HTR model"
    )
    parser.add_argument(
        '--mode',
        choices=['Fast', 'Balanced', 'Accurate'],
        default='Balanced',
        help="Inference confidence mode"
    )
    parser.add_argument(
        '--device',
        help="Device for inference: cpu, cuda or cuda:N. Default: ARCHXAI_DEVICE, else cuda if available."
    )
    parser.add_argument(
        '--doc-type',
        default='Historical_Manuscript',
        help="Document category for database"
    )
    parser.add_argument(
        '--rerun',
        action='store_true',
        help="Force re-process (delete previous data first)"
    )
    parser.add_argument(
        '--alternative',
        action='store_true',
        help="Store as alternative transcription (reuse existing picture)"
    )
    parser.add_argument(
        '--cyrillic',
        action='store_true',
        help="Also detect Cyrillic lines (script classification + Cyrillic model); latin languages only"
    )
    parser.add_argument(
        '--no-merge',
        action='store_true',
        help="Deprecated, ignored (nafrec always merges overlapping line detections)"
    )
    asyncio.run(run(parser.parse_args()))


# The guard is required: nafrec starts its workers with the "spawn" method.
if __name__ == '__main__':
    main()