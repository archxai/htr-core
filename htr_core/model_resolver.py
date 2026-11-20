# htr_core/model_resolver.py
"""
Resolve the models named in languages.json to local paths for nafrec.

nafrec needs local files for RF-DETR (.pth), the script classifier (.pt/.pth)
and PP-OCR (.onnx); TrOCR models/processors are given as local snapshot
directories too, so that everything works offline once downloaded (the Docker
image pre-downloads all models with download_models.py).

A model value is a local path if it exists, otherwise a Hugging Face repo id,
optionally pinned as "repo_id@revision".
"""
from __future__ import annotations

import fnmatch
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Tuple

logger = logging.getLogger(__name__)


def _split_revision(spec: str) -> Tuple[str, Optional[str]]:
    if "@" in spec and not os.path.exists(spec):
        repo, revision = spec.rsplit("@", 1)
        return repo, revision or None
    return spec, None


@lru_cache(maxsize=None)
def resolve_dir(spec: str) -> str:
    """Local directory for a model: the path itself, or a Hugging Face snapshot."""
    if os.path.isdir(spec):
        return spec
    from huggingface_hub import snapshot_download

    repo, revision = _split_revision(spec)
    logger.info("Resolving model %s%s", repo, f"@{revision}" if revision else "")
    return snapshot_download(repo_id=repo, revision=revision)


@lru_cache(maxsize=None)
def resolve_file(spec: str, filename: Optional[str] = None,
                 patterns: Tuple[str, ...] = ()) -> str:
    """
    Local path of one model file.

    spec: a local file, a local directory or a repo id.
    filename: the file inside the directory / repo; if None, the only file
              matching `patterns` is used (error if there are none or several).
    """
    if os.path.isfile(spec):
        return spec

    if filename and not os.path.isdir(spec):
        from huggingface_hub import hf_hub_download

        repo, revision = _split_revision(spec)
        return hf_hub_download(repo_id=repo, filename=filename, revision=revision)

    directory = resolve_dir(spec)
    if filename:
        path = Path(directory, filename)
        if not path.is_file():
            raise FileNotFoundError(f"{filename} not found in {spec}")
        return str(path)
    return _single_match(directory, patterns, spec)


def _single_match(directory: str, patterns: Iterable[str], spec: str) -> str:
    matches = sorted(
        str(p) for p in Path(directory).rglob("*")
        if p.is_file() and any(fnmatch.fnmatch(p.name, pat) for pat in patterns)
    )
    if len(matches) == 1:
        return matches[0]
    what = ", ".join(patterns)
    if not matches:
        raise FileNotFoundError(f"No {what} file found in model {spec}")
    raise ValueError(
        f"Several {what} files in model {spec} ({[Path(m).name for m in matches]}); "
        "name the one to use in languages.json")


def find_optional_file(directory: str, patterns: Iterable[str]) -> Optional[str]:
    """The only file matching `patterns` in a directory, or None."""
    try:
        return _single_match(directory, tuple(patterns), directory)
    except (FileNotFoundError, ValueError):
        return None
