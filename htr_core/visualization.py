# htr_core/visualization.py
"""The "boxed" image: detected regions (green) and lines (orange) over the page."""
from __future__ import annotations

from typing import Sequence

from PIL import Image, ImageDraw

from .models import LineResult, RegionResult

REGION_FILL = (144, 238, 144, 77)   # light green, ~30% opacity
REGION_OUTLINE = (0, 128, 0)
LINE_OUTLINE = (255, 165, 0)


def generate_visualization(image: Image.Image, lines: Sequence[LineResult],
                           regions: Sequence[RegionResult] = ()) -> Image.Image:
    base = image.convert("RGBA")
    width = max(2, round(max(base.size) / 1000))

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for region in regions:
        if region.polygon and not region.is_full_page_fallback:
            draw.polygon([tuple(p) for p in region.polygon], fill=REGION_FILL)
    canvas = Image.alpha_composite(base, overlay).convert("RGB")

    draw = ImageDraw.Draw(canvas)
    for region in regions:
        if region.polygon and not region.is_full_page_fallback:
            points = [tuple(p) for p in region.polygon]
            draw.line(points + [points[0]], fill=REGION_OUTLINE, width=width)
            x, y = points[0]
            draw.text((x + 5, y + 5), f"R{region.region_number}", fill=REGION_OUTLINE)

    for line in lines:
        if line.polygon:
            points = [tuple(p) for p in line.polygon]
            draw.line(points + [points[0]], fill=LINE_OUTLINE, width=width)
        else:
            draw.rectangle(line.bbox, outline=LINE_OUTLINE, width=width)
    return canvas
