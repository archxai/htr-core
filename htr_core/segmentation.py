"""
Document image segmentation for detecting text regions and lines.
Based on: https://huggingface.co/spaces/Kansallisarkisto/Multicentury-HTR-Demo/blob/main/segment_image.py
"""
import os
import numpy as np
import cv2
from typing import List, Tuple, Optional, Dict, Any
from collections import defaultdict

from shapely.validation import make_valid
from shapely.geometry import Polygon, Point
from rfdetr import RFDETRSeg2XLarge

from .processing import preprocess_resize_torch_transform
from .models import TextRegionCategory, RegionResult, LineResult
from .reading_order import GraphBasedOrdering


# RF-DETR class IDs for the 2XLarge model
CLASS_ID_REGION = 1        # text_region (container / column)
CLASS_ID_LINE_UPRIGHT = 2  # text_line_upright
CLASS_ID_LINE_UPSIDE_DOWN = 3   # text_line_upside_down
CLASS_ID_LINE_ROTATED_CW = 4    # text_line_rotated_cw
CLASS_ID_LINE_ROTATED_CCW = 5   # text_line_rotated_ccw

# Map class_id -> TextRegionCategory
CLASS_ID_TO_CATEGORY: Dict[int, TextRegionCategory] = {
    CLASS_ID_REGION: TextRegionCategory.TEXT_REGION,
    CLASS_ID_LINE_UPRIGHT: TextRegionCategory.TEXT_LINE_UPRIGHT,
    CLASS_ID_LINE_UPSIDE_DOWN: TextRegionCategory.TEXT_LINE_UPSIDE_DOWN,
    CLASS_ID_LINE_ROTATED_CW: TextRegionCategory.TEXT_LINE_ROTATED_CW,
    CLASS_ID_LINE_ROTATED_CCW: TextRegionCategory.TEXT_LINE_ROTATED_CCW,
}

# Map class_id -> orientation label
CLASS_ID_TO_ORIENTATION: Dict[int, str] = {
    CLASS_ID_LINE_UPRIGHT: "upright",
    CLASS_ID_LINE_UPSIDE_DOWN: "upside_down",
    CLASS_ID_LINE_ROTATED_CW: "rotated_cw",
    CLASS_ID_LINE_ROTATED_CCW: "rotated_ccw",
}

# Single shared ordering instance (stateless, re-entrant)
_ordering = GraphBasedOrdering(text_direction="lr")


class SegmentImage:
    """Document image segmentation wrapper for RF-DETR model."""

    def __init__(
        self,
        model_path: str,
        max_size: int = 768,
        confidence_threshold: float = 0.15,
        line_percentage_threshold: float = 7e-05,
        region_percentage_threshold: float = 7e-05,
        line_iou: float = 0.3,
        region_iou: float = 0.3,
        line_overlap_threshold: float = 0.5,
        region_overlap_threshold: float = 0.5,
        class_id_region: int = CLASS_ID_REGION,
        class_id_line: int = CLASS_ID_LINE_UPRIGHT,
        min_polygon_points: int = 3,
        device: str = "cuda:0",
    ):
        self.model_path = model_path
        self.max_size = max_size
        self.confidence_threshold = confidence_threshold
        self.line_percentage_threshold = line_percentage_threshold
        self.region_percentage_threshold = region_percentage_threshold
        self.line_iou = line_iou
        self.region_iou = region_iou
        self.line_overlap_threshold = line_overlap_threshold
        self.region_overlap_threshold = region_overlap_threshold
        self.class_id_region = class_id_region
        self.class_id_line = class_id_line
        self.min_polygon_points = min_polygon_points
        self.device = device

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model path does not exist: {model_path}")

        self.init_model()

    def init_model(self) -> None:
        """Load and optimise RFDETR segmentation model."""
        try:
            self.model = RFDETRSeg2XLarge(
                pretrain_weights=self.model_path, device=self.device
            )
            if self.device != "cpu":
                self.model.optimize_for_inference()
            print("✓ Segmentation model initialised successfully")
        except Exception as e:
            raise RuntimeError(f"Failed to initialise segmentation model: {e}")

    # -------------------------------------------------------------------------
    # Polygon helpers
    # -------------------------------------------------------------------------

    def validate_polygon(self, polygon: np.ndarray) -> Optional[Polygon]:
        """Test and correct polygon validity using Shapely."""
        if len(polygon) > 2:
            try:
                shapely_polygon = Polygon(polygon)
                if not shapely_polygon.is_valid:
                    shapely_polygon = make_valid(shapely_polygon)
                return shapely_polygon
            except Exception:
                return None
        return None

    def merge_polygons(
        self,
        polygons: List[np.ndarray],
        polygon_iou: float,
        overlap_threshold: float,
    ) -> Tuple[List[np.ndarray], List[int]]:
        """Merge overlapping polygons using union-find (connected components)."""
        n = len(polygons)
        if n == 0:
            return [], []

        validated = [self.validate_polygon(p) for p in polygons]
        parent = list(range(n))

        def find(x: int) -> int:
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def union(x: int, y: int) -> None:
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        for i in range(n):
            poly1 = validated[i]
            if not poly1:
                continue
            for j in range(i + 1, n):
                poly2 = validated[j]
                if not poly2 or not poly1.intersects(poly2):
                    continue
                intersection = poly1.intersection(poly2)
                union_geom = poly1.union(poly2)
                iou = intersection.area / union_geom.area if union_geom.area > 0 else 0
                should_merge = iou > polygon_iou
                if not should_merge and overlap_threshold > 0:
                    smaller_area = min(poly1.area, poly2.area)
                    overlap_ratio = intersection.area / smaller_area if smaller_area > 0 else 0
                    should_merge = overlap_ratio > overlap_threshold
                if should_merge:
                    union(i, j)

        components = defaultdict(list)
        for i in range(n):
            if validated[i]:
                components[find(i)].append(i)

        merged_polygons = []
        polygon_mapping = [-1] * n

        for root, indices in components.items():
            output_idx = len(merged_polygons)
            if len(indices) == 1:
                merged_polygons.append(polygons[indices[0]])
                polygon_mapping[indices[0]] = output_idx
            else:
                merged = validated[indices[0]]
                for idx in indices[1:]:
                    merged = merged.union(validated[idx])
                if merged.geom_type == "Polygon":
                    merged_polygons.append(np.array(merged.exterior.coords).astype(np.int32))
                elif merged.geom_type in ["MultiPolygon", "GeometryCollection"]:
                    for geom in merged.geoms:
                        if geom.geom_type == "Polygon":
                            merged_polygons.append(
                                np.array(geom.exterior.coords).astype(np.int32)
                            )
                for idx in indices:
                    polygon_mapping[idx] = output_idx

        return merged_polygons, polygon_mapping

    def calculate_polygon_area(self, vertices: np.ndarray) -> float:
        """Calculate polygon area using the Shoelace formula."""
        x, y = vertices[:, 0], vertices[:, 1]
        return 0.5 * np.abs(
            np.sum(x[:-1] * y[1:]) - np.sum(y[:-1] * x[1:]) + x[-1] * y[0] - y[-1] * x[0]
        )

    def mask_to_polygon_cv2(
        self, mask: np.ndarray, original_shape: Tuple[int, int]
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """Convert a binary segmentation mask to polygon coordinates."""
        mask_uint8 = mask.astype(np.uint8) * 255 if mask.dtype == bool else mask.astype(np.uint8)

        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polygons = [contour.squeeze() for contour in contours if len(contour) >= self.min_polygon_points]

        orig_h, orig_w = original_shape[:2]
        mask_h, mask_w = mask.shape[:2]
        scale_x = orig_w / mask_w
        scale_y = orig_h / mask_h

        scaled_polygons = []
        area_percentages = []
        mask_area = mask_h * mask_w

        for poly in polygons:
            area = self.calculate_polygon_area(
                poly if len(poly.shape) > 1 else poly.reshape(1, -1)
            )
            area_percentages.append(area / mask_area if mask_area > 0 else 0)
            scaled_polygons.append(
                np.round(poly * np.array([scale_x, scale_y])).astype(int)
            )

        return scaled_polygons, np.array(area_percentages)

    def process_polygons(
        self,
        poly_masks: np.ndarray,
        image_shape: Tuple[int, int],
        percentage_threshold: float,
        overlap_threshold: float,
        iou_threshold: float,
    ) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
        """Extract polygons from masks, filter by area, and merge."""
        all_polygons, all_area_percentages = [], []

        for mask in poly_masks:
            polygons, area_percentages = self.mask_to_polygon_cv2(
                mask=mask, original_shape=image_shape
            )
            all_polygons.extend(polygons)
            all_area_percentages.extend(area_percentages)

        all_area_percentages = np.array(all_area_percentages)
        if len(all_area_percentages) == 0:
            return [], []

        valid_indices = np.where(all_area_percentages > percentage_threshold)[0]
        filtered_polygons = [all_polygons[idx] for idx in valid_indices]

        if not filtered_polygons:
            return [], []

        merged_polygons, _ = self.merge_polygons(
            filtered_polygons, iou_threshold, overlap_threshold
        )

        merged_max_mins = []
        for poly in merged_polygons:
            if len(poly) > 0:
                xmax, ymax = np.max(poly, axis=0)
                xmin, ymin = np.min(poly, axis=0)
                merged_max_mins.append((int(xmin), int(ymin), int(xmax), int(ymax)))

        return merged_polygons, merged_max_mins

    # -------------------------------------------------------------------------
    # Main entry point
    # -------------------------------------------------------------------------

    def get_segmentation(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Detect and extract ordered text regions and lines.

        Architecture (mirrors Multicentury-HTR-Demo):
          Regions  → Text_Segments table  (column / block polygons)
          Lines    → Text_Lines table     (line polygons, FK → segment)

        Reading order is determined by GraphBasedOrdering applied to:
          1. All lines globally  (vertical-overlap → same-row → x-order rule)
          2. All regions globally (same algorithm, ensures correct column ordering)

        This means column 1 and column 2 regions are interleaved correctly
        based on their y-position, not grouped before ordering.

        Returns:
            Dict with:
              - 'regions': list of region dicts (RF-DETR class_id=1 containers)
              - 'lines':   list of line dicts with segment_id, segment_coords, bbox
        """
        image_shape = (image.shape[0], image.shape[1])
        preprocessed_image = preprocess_resize_torch_transform(image, max_size=self.max_size)

        try:
            detections = self.model.predict(preprocessed_image, threshold=self.confidence_threshold)
        except Exception as e:
            print(f"Error during segmentation prediction: {e}")
            return None

        # Separate masks by class ID
        region_mask = detections.mask[detections.class_id == self.class_id_region]
        line_masks = detections.mask[detections.class_id != self.class_id_region]

        # Process text regions (class_id = 1) and lines (class_id != 1)
        merged_region_polygons, merged_region_max_mins = self.process_polygons(
            region_mask,
            image_shape,
            self.region_percentage_threshold,
            self.region_overlap_threshold,
            self.region_iou,
        )

        merged_line_polygons, merged_line_max_mins = self.process_polygons(
            line_masks,
            image_shape,
            self.line_percentage_threshold,
            self.line_overlap_threshold,
            self.line_iou,
        )

        if not merged_line_polygons:
            print("No text lines detected from image.")
            return None

        # -------------------------------------------------------------------------
        # Build raw region list (pre-ordering)
        # -------------------------------------------------------------------------
        regions = []
        for i, (poly, bbox) in enumerate(zip(merged_region_polygons, merged_region_max_mins)):
            coords = poly.tolist() if hasattr(poly, "tolist") else poly
            regions.append(
                {
                    "_idx": i,  # original index (before re-numbering)
                    "category": TextRegionCategory.TEXT_REGION,
                    "coords": coords,
                    "bbox": bbox,
                    "confidence": 1.0,
                    "line_count": 0,
                }
            )

        # -------------------------------------------------------------------------
        # Build raw line list and assign each line to a parent region
        # -------------------------------------------------------------------------
        region_shapely = [self.validate_polygon(np.array(r["coords"])) for r in regions]
        line_to_region_idx: Dict[int, Optional[int]] = {}

        for i, (poly, bbox) in enumerate(zip(merged_line_polygons, merged_line_max_mins)):
            center_x = (bbox[0] + bbox[2]) / 2
            center_y = (bbox[1] + bbox[3]) / 2
            center_point = Point(center_x, center_y)

            parent_idx = None
            for ri, region_poly in enumerate(region_shapely):
                if region_poly and region_poly.contains(center_point):
                    parent_idx = ri
                    break

            line_to_region_idx[i] = parent_idx

        # Build the initial line list (unsorted)
        lines_raw = []
        for i, (poly, bbox) in enumerate(zip(merged_line_polygons, merged_line_max_mins)):
            coords = poly.tolist() if hasattr(poly, "tolist") else poly
            parent_idx = line_to_region_idx.get(i)
            parent_reg = regions[parent_idx] if parent_idx is not None else None

            lines_raw.append(
                {
                    "_orig_idx": i,
                    "_region_idx": parent_idx,  # internal index into regions list
                    "category": TextRegionCategory.TEXT_LINE_UPRIGHT,
                    "orientation": "upright",
                    "coords": coords,
                    "bbox": bbox,
                    "segment_coords": parent_reg["coords"] if parent_reg else None,
                }
            )

        # -------------------------------------------------------------------------
        # Step 1: Order REGIONS using GraphBasedOrdering
        #         This correctly handles multi-column layouts by ordering regions
        #         on the same horizontal band (row) left-to-right.
        # -------------------------------------------------------------------------
        if regions:
            region_order = _ordering.order([r["bbox"] for r in regions])
            # Apply the ordering in-place
            regions = [regions[i] for i in region_order]

        # Assign stable reading-order region numbers (1-based)
        for i, reg in enumerate(regions):
            reg["region_number"] = i + 1

        # Rebuild region polygon lookup after reordering (region_idx → sorted region)
        region_shapely_ordered = [
            self.validate_polygon(np.array(r["coords"])) for r in regions
        ]

        # Rebuild line→region mapping using the ordered region list
        # (the parent_idx can shift after region reordering)
        for line in lines_raw:
            line_coords = line["coords"]
            # Re-assign to ordered regions based on polygon centroid
            x_coords = [pt[0] for pt in line_coords]
            y_coords = [pt[1] for pt in line_coords]
            cx = sum(x_coords) / len(x_coords)
            cy = sum(y_coords) / len(y_coords)
            center_point = Point(cx, cy)

            parent_idx = None
            for ri, region_poly in enumerate(region_shapely_ordered):
                if region_poly and region_poly.contains(center_point):
                    parent_idx = ri
                    break

            line["_region_idx"] = parent_idx
            parent_reg = regions[parent_idx] if parent_idx is not None else None
            line["segment_coords"] = parent_reg["coords"] if parent_reg else None

        # -------------------------------------------------------------------------
        # Step 2: Order LINES using GraphBasedOrdering globally
        #         The algorithm handles multi-column implicitly because lines
        #         from column 2 that share the same vertical band as lines from
        #         column 1 will be ordered left-to-right within that band.
        # -------------------------------------------------------------------------
        line_order = _ordering.order([ln["bbox"] for ln in lines_raw])
        lines_raw = [lines_raw[i] for i in line_order]

        # Assign reading-order line numbers (1-based)
        for i, line in enumerate(lines_raw):
            line["line_number"] = i + 1

        # -------------------------------------------------------------------------
        # Step 3: Count lines per region and build output dicts
        # -------------------------------------------------------------------------
        for reg in regions:
            reg["line_count"] = sum(
                1
                for ln in lines_raw
                if ln["_region_idx"] is not None
                and regions[ln["_region_idx"]]["region_number"] == reg["region_number"]
            )

        # Build output structures
        regions_out = []
        for reg in regions:
            regions_out.append(
                {
                    "region_number": reg["region_number"],
                    "category": reg["category"],
                    "coords": reg["coords"],
                    "bbox": reg["bbox"],
                    "confidence": reg["confidence"],
                    "line_count": reg["line_count"],
                }
            )

        lines_out = []
        for ln in lines_raw:
            parent_idx = ln["_region_idx"]
            parent_reg = regions[parent_idx] if parent_idx is not None else None
            segment_id = parent_reg["region_number"] if parent_reg else None

            lines_out.append(
                {
                    "line_number": ln["line_number"],
                    "category": ln["category"],
                    "orientation": ln["orientation"],
                    "coords": ln["coords"],
                    "bbox": ln["bbox"],
                    "segment_id": segment_id,  # FK to Text_Segments
                    "segment_coords": ln["segment_coords"],  # parent region polygon
                    "polygon": ln["coords"],  # line polygon (alias for LineResult.polygon)
                }
            )

        return {
            "regions": regions_out,
            "lines": lines_out,
        }