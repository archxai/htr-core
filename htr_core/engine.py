# htr_core/engine.py
"""
nafrec integration.

- build_nafrec_options(): languages.json profile + inference mode -> NAFRec options
- NafrecEngine: one running nafrec.NAFRec (model workers + CPU pool) per
  language profile and inference mode
- EngineRegistry: keeps at most MAX_ENGINES engines running (LRU eviction)
- build_page_result(): nafrec (page, xml_input) -> PageResult for the database

nafrec starts its workers with the "spawn" start method, so every script that
creates an engine must guard its entry point with `if __name__ == "__main__":`
(api.py and cli.py do).
"""
from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import (CYRILLIC_OPTIONAL, MODE_CONFIDENCE_THRESHOLDS, MAX_ENGINES,
                     SHARED_MODELS, cyrillic_support, detection_setting, detector_for,
                     get_language_config, global_nafrec_options)
from .model_resolver import find_optional_file, resolve_dir, resolve_file
from .models import LineResult, PageResult, RegionResult

logger = logging.getLogger(__name__)

# nafrec options recorded in Texts.model_details (paths are left out on purpose:
# they are container specific; the model ids are recorded instead)
RECORDED_SETTINGS = (
    "detector", "confidence_threshold",
    "line_percentage_threshold", "region_percentage_threshold",
    "line_iou", "region_iou", "line_overlap_threshold", "region_overlap_threshold",
    "sliver_threshold", "tile_size", "tile_overlap", "tiles_across", "tile_iou_threshold",
    "use_ppocr", "ppocr_img_height", "ppocr_img_width_min", "ppocr_img_width_max",
    "trocr_batch_size", "classifier_default_label", "fp16_rec", "fp16_det", "enable_tensorrt",
    "paddle_layout_threshold", "paddle_det_thresh", "paddle_det_box_thresh",
    "paddle_det_unclip_ratio", "paddle_layout_ignore_classes", "paddle_det_limit_side_len",
    "paddle_det_limit_type",
)
# Settings that only apply to one of the detectors (left out for the other one)
RFDETR_ONLY_SETTINGS = ("confidence_threshold", "tile_size", "tile_overlap", "tiles_across",
                        "tile_iou_threshold")


# =============================================================================
# Options
# =============================================================================

def build_nafrec_options(language: str, mode: str, cyrillic: bool = False) -> Dict[str, Any]:
    """
    NAFRec options for a language profile and inference mode. Model names are
    resolved to local paths (downloading them if needed), so call this in a thread.

    cyrillic=True adds the shared cyrillic model and script classification to a
    latin profile (profiles whose cyrillic_support() is "optional").

    Precedence (later wins): models from languages.json < environment
    (ARCHXAI_DEVICE, NAFREC_*) < the language's "nafrec_options" < inference mode.
    """
    if mode not in MODE_CONFIDENCE_THRESHOLDS:
        raise ValueError(f"Unknown inference mode {mode!r}")
    lang = get_language_config(language)
    lang_options = dict(lang.get("nafrec_options") or {})
    if cyrillic and cyrillic_support(lang) != CYRILLIC_OPTIONAL:
        raise ValueError(f"Cyrillic detection can't be added to '{language}' "
                         f"(Cyrillic support: {cyrillic_support(lang)})")

    options: Dict[str, Any] = {
        # nafrec never writes files in library mode; these only end up in xml_input
        "alto_xml": 0, "page_xml": 0, "output_json": 0,
    }

    detector = detector_for(lang)
    options["detector"] = detector
    if detector == "rfdetr":
        det_model = SHARED_MODELS["detection_model"]
        options["detection_model_path"] = resolve_file(
            det_model, SHARED_MODELS.get("detection_model_file"), ("*.pth", "*.pt"))
        options["region_model_name"] = det_model
        options["line_model_name"] = det_model
    elif detector == "paddle":
        options.update(_paddle_options(lang, lang_options))

    has_latin = False
    if lang["recognizer"] == "ppocr" and lang.get("ppocr_model"):
        spec = lang["ppocr_model"]
        model_path = resolve_file(spec, lang.get("ppocr_model_file"), ("*.onnx",))
        options.update(use_ppocr=True, ppocr_model_path=model_path, text_rec_model_name=spec)
        if lang.get("ppocr_char_dict_file"):
            options["ppocr_char_dict_path"] = resolve_file(spec, lang["ppocr_char_dict_file"])
        else:
            char_dict = find_optional_file(os.path.dirname(model_path), ("*dict*.txt",))
            if char_dict:
                options["ppocr_char_dict_path"] = char_dict
        has_latin = True
    elif lang.get("recognition_model"):
        spec = lang["recognition_model"]
        options.update(
            recognition_model_path=resolve_dir(spec),
            processor_path=resolve_dir(lang.get("processor") or spec),
            text_rec_model_name=spec,
        )
        has_latin = True

    if lang.get("cyrillic_recognition_model"):
        spec = lang["cyrillic_recognition_model"]
        processor = lang.get("cyrillic_processor")
    elif cyrillic:
        spec = SHARED_MODELS["cyrillic_recognition_model"]
        processor = SHARED_MODELS.get("cyrillic_processor")
    else:
        spec = None
    if spec:
        options.update(
            cyrillic_recognition_model_path=resolve_dir(spec),
            cyrillic_processor_path=resolve_dir(processor or spec),
            cyrillic_text_rec_model_name=spec,
        )
        if has_latin:
            classifier = SHARED_MODELS["script_classification_model"]
            options["script_classification_model_path"] = resolve_file(
                classifier, SHARED_MODELS.get("script_classification_model_file"), ("*.pt", "*.pth"))
            options["script_classification_model_name"] = classifier

    options.update(global_nafrec_options())
    options.update(lang_options)
    options["detector"] = detector  # resolved above with the same precedence
    options["confidence_threshold"] = MODE_CONFIDENCE_THRESHOLDS[mode]
    return options


NO_LAYOUT_NAME = "None (whole page as one region)"


def _paddle_options(lang: Dict[str, Any], lang_options: Dict[str, Any]) -> Dict[str, Any]:
    """
    Paddle detector models: a DB text line detection model (required) and an
    optional PP-DocLayout layout model for the regions. Paths given directly in
    nafrec_options (paddle_det_model_path, ...) take precedence.
    """
    options: Dict[str, Any] = {}

    # Model names recorded in Texts.model_details (repo id, or the given path)
    if "paddle_det_model_path" in lang_options:
        options["line_model_name"] = lang_options["paddle_det_model_path"]
    else:
        det_model = detection_setting(lang, "paddle_det_model")
        if not det_model:
            raise ValueError("detector 'paddle' needs a paddle_det_model")
        options["paddle_det_model_path"] = resolve_file(
            det_model, detection_setting(lang, "paddle_det_model_file"), ("*.onnx",))
        options["line_model_name"] = det_model

    if "paddle_layout_model_path" in lang_options:
        options["region_model_name"] = lang_options["paddle_layout_model_path"] or NO_LAYOUT_NAME
    else:
        layout_model = detection_setting(lang, "paddle_layout_model")
        if layout_model:
            options["paddle_layout_model_path"] = resolve_file(
                layout_model, detection_setting(lang, "paddle_layout_model_file"), ("*.onnx",))
            labels = detection_setting(lang, "paddle_layout_labels_file")
            if labels and "paddle_layout_labels_path" not in lang_options:
                options["paddle_layout_labels_path"] = (
                    labels if os.path.isfile(labels) else resolve_file(layout_model, labels))
        options["region_model_name"] = layout_model or NO_LAYOUT_NAME
    return options


# =============================================================================
# Engine
# =============================================================================

class NafrecEngine:
    """One running nafrec.NAFRec for a (language, mode, cyrillic) combination."""

    def __init__(self, language: str, mode: str, cyrillic: bool = False):
        self.language = language
        self.mode = mode
        self.cyrillic = cyrillic
        self.key = (language, mode, cyrillic)
        self.options: Dict[str, Any] = {}
        self.args: Dict[str, Any] = {}
        self.devices: List[str] = []
        self.nafrec_version: Optional[str] = None
        self.broken = False
        self._rec = None

    def start(self) -> None:
        """Resolve models and start the nafrec workers (blocking)."""
        self.options = build_nafrec_options(self.language, self.mode, self.cyrillic)
        from nafrec import NAFRec  # heavy import, only where inference runs
        try:
            from importlib.metadata import version
            self.nafrec_version = version("nafrec")
        except Exception:
            self.nafrec_version = None

        logger.info("Starting nafrec engine %s", self.key)
        self._rec = NAFRec(**self.options)
        self.args = dict(vars(self._rec.args))
        self.devices = list(self._rec.devices)
        logger.info("nafrec engine %s started on %s", self.key, self.devices)

    def process(self, image_path: str):
        """Blocking. Returns nafrec's (page, xml_input), or None if nothing was found."""
        try:
            return self._rec.process(image_path)
        except RuntimeError as e:
            if "model worker process died" in str(e) or "NAFRec is closed" in str(e):
                self.broken = True
            raise

    def close(self) -> None:
        if self._rec is not None:
            logger.info("Closing nafrec engine %s", self.key)
            try:
                self._rec.close()
            finally:
                self._rec = None


class _Entry:
    def __init__(self, engine):
        self.engine = engine
        self.task: Optional[asyncio.Task] = None
        self.active = 0
        self.last_used = time.monotonic()


class EngineRegistry:
    """Starts engines on demand and keeps at most `max_engines` of them running."""

    def __init__(self, max_engines: int = MAX_ENGINES,
                 factory: Callable[[str, str, bool], Any] = NafrecEngine):
        self.max_engines = max_engines
        self._factory = factory
        self._entries: Dict[Tuple[str, str, bool], _Entry] = {}
        self._lock = asyncio.Lock()

    @property
    def running(self) -> List[str]:
        return [f"{lang}:{mode}" + ("+cyrillic" if cyr else "")
                for lang, mode, cyr in self._entries]

    def _pick_evictions(self) -> List[_Entry]:
        idle = sorted((e for e in self._entries.values()
                       if e.active == 0 and e.task is not None and e.task.done()),
                      key=lambda e: e.last_used)
        n_evict = len(self._entries) + 1 - self.max_engines
        evict = idle[:max(0, n_evict)]
        if n_evict > len(evict):
            logger.warning("All %d engines are busy; starting one more than HTR_MAX_ENGINES",
                           len(self._entries))
        return evict

    @staticmethod
    async def _start(engine, to_close: List[Any]) -> None:
        for old in to_close:  # free VRAM before loading new models
            await asyncio.to_thread(old.close)
        await asyncio.to_thread(engine.start)

    async def _drop(self, key, entry: _Entry) -> None:
        async with self._lock:
            if self._entries.get(key) is entry:
                del self._entries[key]
        await asyncio.to_thread(entry.engine.close)

    @asynccontextmanager
    async def use(self, language: str, mode: str, cyrillic: bool = False):
        """`async with registry.use(lang, mode) as engine:` (starts the engine if needed)."""
        key = (language, mode, bool(cyrillic))
        async with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                to_close = self._pick_evictions()
                for old in to_close:
                    del self._entries[old.engine.key]
                entry = _Entry(self._factory(language, mode, bool(cyrillic)))
                entry.task = asyncio.create_task(self._start(entry.engine, [e.engine for e in to_close]))
                self._entries[key] = entry
            entry.active += 1

        try:
            await asyncio.shield(entry.task)
        except BaseException:
            entry.active -= 1
            if entry.task.done() and (entry.task.cancelled() or entry.task.exception()):
                await self._drop(key, entry)
            raise

        try:
            yield entry.engine
        finally:
            entry.active -= 1
            entry.last_used = time.monotonic()
            if getattr(entry.engine, "broken", False):
                logger.error("nafrec engine %s is broken; it will be restarted on next use", key)
                await self._drop(key, entry)

    async def close_all(self) -> None:
        async with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
        for entry in entries:
            if entry.task is not None:
                try:
                    await entry.task
                except BaseException:
                    continue
            await asyncio.to_thread(entry.engine.close)


# =============================================================================
# nafrec page -> PageResult
# =============================================================================

def _applies(setting: str, detector: Optional[str]) -> bool:
    if detector == "paddle":
        return setting not in RFDETR_ONLY_SETTINGS
    return not setting.startswith("paddle_")


def _native(value: Any) -> Any:
    """numpy scalars/arrays -> plain Python (JSON / asyncpg safe)."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, dict):
        return {k: _native(v) for k, v in value.items()}
    return value


def _confidence(value: Any) -> Optional[float]:
    """Confidence in [0, 1] (db-core CHECK constraint), None if missing or NaN."""
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return min(1.0, max(0.0, value))


def _polygon(value: Any) -> Optional[List[List[float]]]:
    if value is None:
        return None
    points = []
    for point in _native(value):
        x, y = float(point[0]), float(point[1])
        points.append([int(x) if x.is_integer() else round(x, 2),
                       int(y) if y.is_integer() else round(y, 2)])
    return points if len(points) >= 3 else None


def _bbox(polygon: Optional[List[List[float]]]) -> Optional[Tuple[float, float, float, float]]:
    if not polygon:
        return None
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    return (min(xs), min(ys), max(xs), max(ys))


def _is_full_page_fallback(region: Dict[str, Any], polygon, width, height) -> bool:
    """nafrec.utils.get_default_region: whole page, confidence 0.0 (no region detected)."""
    if _confidence(region.get("conf")) not in (None, 0.0) or not polygon or len(polygon) != 4:
        return False
    return sorted(map(tuple, polygon)) == sorted([(0, 0), (width, 0), (width, height), (0, height)])


def _enum_name(value: Any) -> Optional[str]:
    return getattr(value, "name", None) or (str(value) if value is not None else None)


def _step_info(steps_attr: str, model_type: Any) -> Dict[str, Any]:
    """Description / software of a processing step, from nafrec.model_types."""
    try:
        from nafrec import model_types
        step = getattr(model_types, steps_attr)[model_type]
        return {"description": step.description, "software_creator": step.creator,
                "software": step.software}
    except Exception:
        return {}


def build_page_result(result: Optional[Tuple[Dict[str, Any], Any]], *,
                      language: str, mode: str, engine: Any = None,
                      cyrillic: bool = False) -> PageResult:
    """
    Convert nafrec's (page, xml_input) into a PageResult. `result` None means
    that nafrec found nothing to transcribe. Lines without text are left out
    (as htr-core did before); regions that end up without lines are left out too.
    """
    args = getattr(engine, "args", {}) or {}
    details: Dict[str, Any] = {
        "engine": "nafrec",
        "nafrec_version": getattr(engine, "nafrec_version", None),
        "language_profile": language,
        "inference_mode": mode,
        "secondary_cyrillic": cyrillic,  # cyrillic detection requested for a latin profile
        "devices": list(getattr(engine, "devices", []) or []),
        "settings": {k: _native(args[k]) for k in RECORDED_SETTINGS
                     if k in args and _applies(k, args.get("detector"))},
        "unavailable_from_nafrec": ["Text_Lines.orientation"],
    }

    if result is None:
        details.update(model_id=None, models=None,
                       page={"lines_total": 0, "lines_without_text": 0, "regions_total": 0})
        return PageResult(model_details=details)

    page, xml_input = result
    width, height = int(page.get("width") or 0), int(page.get("height") or 0)

    regions: List[RegionResult] = []
    lines: List[LineResult] = []
    region_details, line_details = [], []
    lines_total = lines_without_text = 0

    for region in page.get("regions", []):
        region_polygon = _polygon(region.get("polygon"))
        fallback = _is_full_page_fallback(region, region_polygon, width, height)
        kept = []
        for line in region.get("lines", []):
            lines_total += 1
            text = (line.get("text") or "").strip()
            if text:
                kept.append((line, text))
            else:
                lines_without_text += 1
        if not kept:
            continue

        line_polygons = [_polygon(line.get("polygon")) for line, _ in kept]
        region_bbox = _bbox(region_polygon) or _bbox(
            [p for poly in line_polygons if poly for p in poly])
        region_number = len(regions) + 1
        region_conf = None if fallback else _confidence(region.get("conf"))
        regions.append(RegionResult(
            region_number=region_number,
            name=region.get("name"),
            polygon=region_polygon,
            bbox=region_bbox,
            detection_confidence=region_conf,
            is_full_page_fallback=fallback,
            line_count=len(kept),
        ))
        region_details.append({"region_number": region_number, "name": region.get("name"),
                               "detection_confidence": region_conf,
                               "full_page_fallback": fallback})

        for (line, text), polygon in zip(kept, line_polygons):
            bbox = _bbox(polygon) or (0, 0, 0, 0)
            line_number = len(lines) + 1
            script_conf = _confidence(line.get("script_conf"))
            lines.append(LineResult(
                line_number=line_number,
                text=text,
                bbox=tuple(int(round(v)) for v in bbox),
                recognition_confidence=_confidence(line.get("conf")),
                detection_confidence=_confidence(line.get("line_conf")),
                segment_id=str(region_number),
                polygon=polygon,
                orientation=None,
                region_bbox=region_bbox,
                region_polygon=region_polygon,
                script=line.get("script"),
                script_confidence=script_conf,
            ))
            line_details.append({"line_number": line_number,
                                 "detection_confidence": _confidence(line.get("line_conf")),
                                 "script": line.get("script"),
                                 "script_confidence": script_conf})

    confs = [l.recognition_confidence for l in lines if l.recognition_confidence is not None]
    confidence = sum(confs) / len(confs) if confs else None

    rec_name = getattr(xml_input, "text_recognition_model_name", None) or "unknown"
    region_type = getattr(xml_input, "region_segment_model_type", None)
    line_type = getattr(xml_input, "line_segment_model_type", None)
    rec_type = getattr(xml_input, "text_recognition_model_type", None)
    classifier = getattr(xml_input, "classification_model_name", None)

    details.update({
        "model_id": rec_name,  # pre-nafrec key, kept for compatibility
        "models": {
            "region_detection": {"name": getattr(xml_input, "region_segment_model_name", None),
                                 "type": _enum_name(region_type),
                                 **_step_info("REGION_STEPS", region_type)},
            "line_detection": {"name": getattr(xml_input, "line_segment_model_name", None),
                               "type": _enum_name(line_type),
                               **_step_info("LINE_STEPS", line_type)},
            "script_classification": {"name": classifier} if classifier else None,
            "text_recognition": {"name": rec_name, "type": _enum_name(rec_type),
                                 **_step_info("RECOGNITION_STEPS", rec_type)},
        },
        "page": {
            "width": width, "height": height,
            "language": page.get("language"),
            "stats": _native(page.get("stats") or {}),  # PC, PC25, PC50, PC75, N_LONG_ROWTEXT
            "regions_total": len(page.get("regions", [])),
            "lines_total": lines_total,
            "lines_without_text": lines_without_text,
        },
        "regions": region_details,
        "lines": line_details,
    })

    return PageResult(
        lines=lines,
        regions=regions,
        confidence=confidence,
        language=page.get("language"),
        model_version=rec_name[:200],
        model_details=details,
    )
