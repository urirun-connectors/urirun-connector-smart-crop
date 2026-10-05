# Author: Tom Sapletta · https://tom.sapletta.com
# Part of the ifURI solution.

"""Smart document/receipt crop connector for urirun.

Routes:

* ``smartcrop://host/document/query/crop``   -- detect + save cropped document image
* ``smartcrop://host/document/query/detect`` -- detect only, return bounding box
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any
from ._box_utils import (
    _distance,
    _order_quad_points,
    _expand_quad,
    _quad_dimensions,
    _warp_quad,
    _contour_quad,
    _box_containment,
    _box_area,
    _box_size,
    _box_union,
    _extend_text_box_to_paper,
    _box_axis_containment,
    _clip_box,
    _background_box_is_safe_for_text_crop,
    _edge_fragment_reason,
    _text_strip_reason,
    _partial_edge_document_reason,
    _reject_partial_edge_crop,
    _text_boundary_should_probe_geometry,
    _prefer_geometry_guard_result,
    _prefer_geometry_sizes_ok,
    _prefer_geometry_containment_ok,
    _prefer_geometry_ratios,
    _prefer_geometry_edge_flags,
    _prefer_geometry_word_count,
    _prefer_geometry_over_text_boundary,
    _background_box_around_text,
    _median_box_height,
)

import urirun

from . import _urirun_compat

CONNECTOR_ID = "smart-crop"
conn = _urirun_compat.connector(CONNECTOR_ID, scheme="smartcrop")


def _path(path: str) -> Path:
    return Path(path).expanduser().resolve()


def _resolve_output_path(source: Path, output_path: str | Path | None, output_dir: str | Path | None) -> Path:
    """Return the resolved target path for a document-crop JPEG."""
    if output_path:
        return Path(output_path).expanduser().resolve()
    if output_dir:
        return Path(output_dir).expanduser().resolve() / f"{source.stem}-document-crop.jpg"
    return source.with_name(f"{source.stem}-document-crop.jpg")


# pixel brightness, BFS component and orientation helpers extracted to _crop_pixel.
from ._crop_pixel import (  # noqa: E402
    _build_brightness_mask, _bfs_component, _component_passes_filter, _candidate_components,
    _projection_peakiness, _line_orientation_score, _tesseract_orientation_correction,
    _osd_preferred_pil_angle, _should_use_orientation_osd,
)



def _opencv_contour_score(
    area: float,
    quad_ratio: float,
    fill: float,
    mask_name: str,
    touches_edge: bool,
    aspect: float,
    y: int,
    h: int,
    ah: int,
    dark_fraction: float,
    edge_density: float,
) -> float:
    """Compute the composite score for an opencv document contour candidate."""
    edge_penalty = 0.86 if touches_edge else 1.0
    top_band_penalty = 0.18 if aspect > 3.0 and y < ah * 0.12 and h < ah * 0.38 else 1.0
    wide_strip_penalty = 0.48 if aspect > 4.0 else 0.76 if aspect > 3.2 else 1.0
    content_bonus = max(0.18, min(1.25, (dark_fraction * 18.0) + (edge_density * 10.0)))
    area_bonus = min(1.0, quad_ratio * 2.4)
    shape_bonus = min(1.25, max(0.35, fill))
    mask_bonus = 1.18 if mask_name != "light-region" else 1.0
    return area * area_bonus * shape_bonus * edge_penalty * top_band_penalty * wide_strip_penalty * content_bonus * mask_bonus


def _opencv_contour_rect(
    contour: Any, aw: int, ah: int, min_area: float
) -> "tuple[float, int, int, int, int, float, float] | None":
    """Validate bbox geometry; return (area, x, y, w, h, bbox_ratio, aspect) or None."""
    import cv2

    area = float(cv2.contourArea(contour))
    if area < min_area:
        return None
    x, y, w, h = cv2.boundingRect(contour)
    if w < 35 or h < 35:
        return None
    bbox_ratio = (w * h) / float(aw * ah)
    if bbox_ratio < 0.018 or bbox_ratio > 0.985:
        return None
    aspect = w / float(h)
    long_aspect = max(aspect, 1.0 / max(0.001, aspect))
    if long_aspect > 8.5:
        return None
    return area, x, y, w, h, bbox_ratio, aspect


def _opencv_contour_quad_metrics(
    contour: Any, area: float, aw: int, ah: int
) -> "tuple[Any, float, float] | None":
    """Validate quad geometry; return (quad, quad_ratio, fill) or None."""
    import cv2

    quad = _contour_quad(contour)
    if quad is None:
        return None
    quad_width, quad_height = _quad_dimensions(quad)
    if quad_width < 35 or quad_height < 35:
        return None
    quad_area = abs(float(cv2.contourArea(quad.astype("float32"))))
    quad_ratio = quad_area / float(aw * ah)
    if quad_ratio < 0.018 or quad_ratio > 0.985:
        return None
    return quad, quad_ratio, area / max(1.0, quad_area)


def _opencv_process_contour(
    contour: Any,
    mask_name: str,
    gray: Any,
    edges: Any,
    aw: int,
    ah: int,
    min_area: float,
) -> "dict[str, Any] | None":
    """Score a single OpenCV contour as a document candidate; return None if rejected."""
    import numpy as np

    rect = _opencv_contour_rect(contour, aw, ah, min_area)
    if rect is None:
        return None
    area, x, y, w, h, bbox_ratio, aspect = rect
    quad_metrics = _opencv_contour_quad_metrics(contour, area, aw, ah)
    if quad_metrics is None:
        return None
    quad, quad_ratio, fill = quad_metrics
    touches_edge = x <= 2 or y <= 2 or x + w >= aw - 3 or y + h >= ah - 3
    if touches_edge and (bbox_ratio > 0.66 or quad_ratio > 0.66):
        return None
    region = gray[y:y + h, x:x + w]
    region_edges = edges[y:y + h, x:x + w]
    dark_fraction = float(np.count_nonzero(region < 115)) / float(max(1, region.size))
    edge_density = float(np.count_nonzero(region_edges)) / float(max(1, region_edges.size))
    score = _opencv_contour_score(area, quad_ratio, fill, mask_name, touches_edge, aspect, y, h, ah, dark_fraction, edge_density)
    return {
        "mask": mask_name,
        "area": area,
        "fill": fill,
        "score": score,
        "bbox": (x, y, w, h),
        "bboxArea": bbox_ratio,
        "quadArea": quad_ratio,
        "aspect": aspect,
        "darkFraction": dark_fraction,
        "edgeDensity": edge_density,
        "touchesEdge": touches_edge,
        "quad": quad,
    }


def _opencv_document_crop(
    full: Any,
    source: Path,
    *,
    output_path: str | Path | None,
    output_dir: str | Path | None,
    save: bool,
    auto_orient: bool,
    prefer_portrait: bool,
    max_side: int,
    margin_ratio: float,
    quality: int,
    min_component_area_ratio: float,
) -> dict[str, Any]:
    try:
        import cv2
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"opencv unavailable: {exc}"}

    original_width, original_height = full.size
    scale = min(1.0, max(64, int(max_side)) / max(original_width, original_height))
    rgb = np.asarray(full.convert("RGB"))
    if scale < 1.0:
        analysis = cv2.resize(rgb, (max(1, int(original_width * scale)), max(1, int(original_height * scale))), interpolation=cv2.INTER_AREA)
    else:
        analysis = rgb
    ah, aw = analysis.shape[:2]
    gray = cv2.cvtColor(analysis, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    hsv = cv2.cvtColor(analysis, cv2.COLOR_RGB2HSV)
    light_mask = cv2.inRange(hsv, (0, 0, 135), (179, 105, 255))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    light_mask = cv2.morphologyEx(light_mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    light_mask = cv2.morphologyEx(light_mask, cv2.MORPH_OPEN, kernel_open, iterations=1)

    edges = cv2.Canny(blur, 45, 135)
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edge_mask = cv2.dilate(edges, edge_kernel, iterations=1)
    edge_mask = cv2.morphologyEx(edge_mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    adaptive = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7)
    adaptive_edges = cv2.Canny(adaptive, 40, 120)
    adaptive_edges = cv2.dilate(adaptive_edges, edge_kernel, iterations=1)
    adaptive_edges = cv2.morphologyEx(adaptive_edges, cv2.MORPH_CLOSE, kernel_close, iterations=1)

    masks = (
        ("light-region", light_mask),
        ("edge-contour", edge_mask),
        ("adaptive-edge", adaptive_edges),
    )
    min_area = max(180.0, float(aw * ah) * max(0.0001, float(min_component_area_ratio)))
    candidates: list[dict[str, Any]] = []
    for mask_name, mask in masks:
        contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            candidate = _opencv_process_contour(contour, mask_name, gray, edges, aw, ah, min_area)
            if candidate is not None:
                candidates.append(candidate)

    if not candidates:
        return {"ok": False, "reason": "no reliable opencv document contour"}

    best = max(candidates, key=lambda item: item["score"])
    inv_scale = 1.0 / scale
    quad = np.asarray(best["quad"], dtype="float32") * inv_scale
    quad = _expand_quad(quad, margin_ratio, original_width, original_height)
    min_xy = quad.min(axis=0)
    max_xy = quad.max(axis=0)
    box = (
        max(0, int(math.floor(float(min_xy[0])))),
        max(0, int(math.floor(float(min_xy[1])))),
        min(original_width, int(math.ceil(float(max_xy[0])))),
        min(original_height, int(math.ceil(float(max_xy[1])))),
    )
    crop_width = box[2] - box[0]
    crop_height = box[3] - box[1]
    if crop_width < 50 or crop_height < 50:
        return {"ok": False, "reason": "opencv crop too small", "box": list(box)}

    warped = _warp_quad(full, quad)
    oriented, orientation = _orient_document_image(warped, auto_orient=auto_orient, prefer_portrait=prefer_portrait)

    target = ""
    if save:
        target_path = _resolve_output_path(source, output_path, output_dir)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        oriented.save(target_path, format="JPEG", quality=max(1, min(100, int(quality))), optimize=True)
        target = str(target_path)

    return {
        "ok": True,
        "method": "opencv-perspective",
        "path": target,
        "originalPath": str(source),
        "box": list(box),
        "quad": [[round(float(x), 2), round(float(y), 2)] for x, y in _order_quad_points(quad)],
        "coverage": round(float(best["area"]) / float(aw * ah), 4),
        "bboxArea": round(float(best["bboxArea"]), 4),
        "quadArea": round(float(best["quadArea"]), 4),
        "threshold": None,
        "fill": round(float(best["fill"]), 4),
        "component": {
            "area": int(round(float(best["area"]))),
            "aspect": round(float(best["aspect"]), 4),
            "score": round(float(best["score"]), 4),
            "mask": best["mask"],
            "darkFraction": round(float(best["darkFraction"]), 4),
            "edgeDensity": round(float(best["edgeDensity"]), 4),
            "touchesEdge": bool(best["touchesEdge"]),
        },
        "orientation": orientation,
        "originalWidth": original_width,
        "originalHeight": original_height,
        "cropWidth": crop_width,
        "cropHeight": crop_height,
        "width": oriented.size[0],
        "height": oriented.size[1],
    }


def _text_region_score_contour(
    contour: Any, gray: Any, aw: int, ah: int, dark_threshold: int, bright_threshold: int
) -> "dict[str, Any] | None":
    """Score a single text-region contour candidate; return None if rejected."""
    import cv2
    import numpy as np

    area = float(cv2.contourArea(contour))
    if area < max(180.0, aw * ah * 0.0025):
        return None
    x, y, w, h = cv2.boundingRect(contour)
    if w < 24 or h < 18:
        return None
    bbox_ratio = (w * h) / float(aw * ah)
    if bbox_ratio < 0.0018 or bbox_ratio > 0.42:
        return None
    aspect = w / float(h)
    if not (0.22 <= aspect <= 7.8):
        return None
    touches_edge = x <= 2 or y <= 2 or x + w >= aw - 3 or y + h >= ah - 3
    if touches_edge and bbox_ratio > 0.18:
        return None
    region = gray[y:y + h, x:x + w]
    ink_density = float(np.count_nonzero(region < dark_threshold)) / float(max(1, region.size))
    paper_density = float(np.count_nonzero(region > bright_threshold)) / float(max(1, region.size))
    if ink_density < 0.006:
        return None
    score = area * min(1.4, ink_density * 14.0) * max(0.25, min(1.2, paper_density * 4.0))
    if 0.35 <= aspect <= 3.8:
        score *= 1.25
    if y > ah * 0.18:
        score *= 1.12
    return {
        "bbox": (x, y, w, h),
        "score": score,
        "area": area,
        "aspect": aspect,
        "bboxArea": bbox_ratio,
        "darkThreshold": dark_threshold,
        "brightThreshold": bright_threshold,
        "inkDensity": ink_density,
        "paperDensity": paper_density,
    }


def _text_region_collect_text_candidates(gray: Any, aw: int, ah: int) -> "list[dict[str, Any]]":
    """Scan all (dark_threshold, bright_threshold) pairs; return scored text-region candidates."""
    import cv2

    text_candidates: list[dict[str, Any]] = []
    for dark_threshold in (90, 80, 70, 60):
        for bright_threshold in (175, 165, 155, 145):
            dark = cv2.inRange(gray, 0, dark_threshold - 1)
            bright = cv2.inRange(gray, bright_threshold, 255)
            near_bright = cv2.dilate(bright, cv2.getStructuringElement(cv2.MORPH_RECT, (33, 33)), iterations=1)
            mask = cv2.bitwise_and(dark, near_bright)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1)
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5)), iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (19, 9)), iterations=2)
            contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                candidate = _text_region_score_contour(contour, gray, aw, ah, dark_threshold, bright_threshold)
                if candidate is not None:
                    text_candidates.append(candidate)
    return text_candidates


def _paper_score_contour(
    contour: Any, aw: int, ah: int, tx: int, ty: int, tw: int, th: int, bright_threshold: int
) -> "dict[str, Any] | None":
    """Score a single bright paper contour against the text bbox; return None if rejected."""
    import cv2

    area = float(cv2.contourArea(contour))
    if area < max(220.0, aw * ah * 0.008):
        return None
    x, y, w, h = cv2.boundingRect(contour)
    bbox_ratio = (w * h) / float(aw * ah)
    if bbox_ratio < 0.015 or bbox_ratio > 0.68:
        return None
    ix = max(0, min(x + w, tx + tw) - max(x, tx))
    iy = max(0, min(y + h, ty + th) - max(y, ty))
    overlap = (ix * iy) / float(max(1, tw * th))
    if overlap < 0.28:
        return None
    aspect = w / float(h)
    if not (0.18 <= aspect <= 5.0):
        return None
    touches_edge = x <= 2 or y <= 2 or x + w >= aw - 3 or y + h >= ah - 3
    if touches_edge and bbox_ratio > 0.36:
        return None
    top_overhang = max(0, ty - y) / float(max(1, h))
    bottom_overhang = max(0, (y + h) - (ty + th)) / float(max(1, h))
    side_overhang = (
        max(0, tx - x) + max(0, (x + w) - (tx + tw))
    ) / float(max(1, w))
    overhang_penalty = max(0.18, 1.0 - (max(0.0, top_overhang - 0.24) * 1.45) - (max(0.0, side_overhang - 0.72) * 0.65))
    score = area * overlap * overhang_penalty
    if top_overhang > 0.48:
        score *= 0.55
    if bottom_overhang < 0.03:
        score *= 0.82
    if 0.25 <= aspect <= 2.2:
        score *= 1.18
    return {
        "bbox": (x, y, w, h),
        "score": score,
        "area": area,
        "aspect": aspect,
        "bboxArea": bbox_ratio,
        "overlap": overlap,
        "brightThreshold": bright_threshold,
        "topOverhang": top_overhang,
        "bottomOverhang": bottom_overhang,
        "sideOverhang": side_overhang,
    }


def _text_region_collect_paper_candidates(
    gray: Any, aw: int, ah: int, tx: int, ty: int, tw: int, th: int
) -> "list[dict[str, Any]]":
    """Find bright paper regions that overlap the best text candidate bbox."""
    import cv2

    paper_candidates: list[dict[str, Any]] = []
    for bright_threshold in (205, 195, 185, 175, 165):
        bright = cv2.inRange(gray, bright_threshold, 255)
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)), iterations=2)
        bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
        contours, _hierarchy = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            candidate = _paper_score_contour(contour, aw, ah, tx, ty, tw, th, bright_threshold)
            if candidate is not None:
                paper_candidates.append(candidate)
    return paper_candidates


def _text_region_document_crop(
    full: Any,
    source: Path,
    *,
    output_path: str | Path | None,
    output_dir: str | Path | None,
    save: bool,
    auto_orient: bool,
    prefer_portrait: bool,
    max_side: int,
    margin_ratio: float,
    quality: int,
) -> dict[str, Any]:
    """Find receipt-like paper by locating dark text near a bright document body.

    This fallback handles camera scenes where a bright background object touches
    the receipt, causing plain contour detection to return a near-full-frame
    connected component.
    """
    try:
        import cv2
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"opencv unavailable: {exc}"}

    original_width, original_height = full.size
    scale = min(1.0, max(64, int(max_side)) / max(original_width, original_height))
    rgb = np.asarray(full.convert("RGB"))
    if scale < 1.0:
        analysis = cv2.resize(rgb, (max(1, int(original_width * scale)), max(1, int(original_height * scale))), interpolation=cv2.INTER_AREA)
    else:
        analysis = rgb
    ah, aw = analysis.shape[:2]
    gray = cv2.cvtColor(analysis, cv2.COLOR_RGB2GRAY)

    text_candidates = _text_region_collect_text_candidates(gray, aw, ah)

    if not text_candidates:
        return {"ok": False, "reason": "no receipt-like text region"}

    text = max(text_candidates, key=lambda item: item["score"])
    tx, ty, tw, th = text["bbox"]
    paper_candidates = _text_region_collect_paper_candidates(gray, aw, ah, tx, ty, tw, th)

    if paper_candidates:
        paper = max(paper_candidates, key=lambda item: item["score"])
        x, y, w, h = paper["bbox"]
        component = {"text": text, "paper": paper}
    else:
        margin_x = max(8, int(tw * (0.16 + margin_ratio)))
        top_margin = max(18, int(th * (0.42 + margin_ratio)))
        bottom_margin = max(12, int(th * (0.16 + margin_ratio)))
        x = max(0, tx - margin_x)
        y = max(0, ty - top_margin)
        w = min(aw - x, tw + (2 * margin_x))
        h = min(ah - y, th + top_margin + bottom_margin)
        component = {"text": text, "paper": None}

    pad_x = max(3, int(w * max(0.0, margin_ratio)))
    pad_y = max(3, int(h * max(0.0, margin_ratio)))
    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(aw, x + w + pad_x)
    bottom = min(ah, y + h + pad_y)
    inv_scale = 1.0 / scale
    box = (
        max(0, int(math.floor(left * inv_scale))),
        max(0, int(math.floor(top * inv_scale))),
        min(original_width, int(math.ceil(right * inv_scale))),
        min(original_height, int(math.ceil(bottom * inv_scale))),
    )
    crop_width = box[2] - box[0]
    crop_height = box[3] - box[1]
    if crop_width < 50 or crop_height < 50:
        return {"ok": False, "reason": "text-region crop too small", "box": list(box)}
    bbox_area = (crop_width * crop_height) / float(original_width * original_height)
    if bbox_area > 0.72:
        return {"ok": False, "reason": "text-region crop too large", "box": list(box), "bboxArea": round(bbox_area, 4)}

    cropped = full.crop(box)
    oriented, orientation = _orient_document_image(cropped, auto_orient=auto_orient, prefer_portrait=prefer_portrait)

    target = ""
    if save:
        target_path = _resolve_output_path(source, output_path, output_dir)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        oriented.save(target_path, format="JPEG", quality=max(1, min(100, int(quality))), optimize=True)
        target = str(target_path)

    return {
        "ok": True,
        "method": "text-region",
        "path": target,
        "originalPath": str(source),
        "box": list(box),
        "coverage": round(float(component["text"]["area"]) / float(aw * ah), 4),
        "bboxArea": round(bbox_area, 4),
        "quadArea": None,
        "threshold": component["text"]["darkThreshold"],
        "fill": round(float(component["text"]["inkDensity"]), 4),
        "component": {
            "area": int(round(float(component["text"]["area"]))),
            "aspect": round(float(component["text"]["aspect"]), 4),
            "score": round(float(component["text"]["score"]), 4),
            "mask": "text-region",
            "darkThreshold": component["text"]["darkThreshold"],
            "brightThreshold": component["text"]["brightThreshold"],
            "inkDensity": round(float(component["text"]["inkDensity"]), 4),
            "paperDensity": round(float(component["text"]["paperDensity"]), 4),
            "paper": None if component["paper"] is None else {
                "area": int(round(float(component["paper"]["area"]))),
                "aspect": round(float(component["paper"]["aspect"]), 4),
                "bboxArea": round(float(component["paper"]["bboxArea"]), 4),
                "overlap": round(float(component["paper"]["overlap"]), 4),
                "brightThreshold": component["paper"]["brightThreshold"],
                "topOverhang": round(float(component["paper"]["topOverhang"]), 4),
                "bottomOverhang": round(float(component["paper"]["bottomOverhang"]), 4),
                "sideOverhang": round(float(component["paper"]["sideOverhang"]), 4),
            },
        },
        "orientation": orientation,
        "originalWidth": original_width,
        "originalHeight": original_height,
        "cropWidth": crop_width,
        "cropHeight": crop_height,
        "width": oriented.size[0],
        "height": oriented.size[1],
    }


def _fill_ratio_component_score(
    stats_row: Any, total: float, aw: int, ah: int
) -> "tuple[float, int, int, int, int, float, float] | None":
    """Score one connected component; return (score,x,y,bw,bh,fill,aspect) or None if rejected."""
    x, y, bw, bh, area = (int(v) for v in stats_row)
    box = bw * bh
    if box < 0.01 * total or box > 0.6 * total or bw < 20 or bh < 20:
        return None
    if x <= 1 or y <= 1 or x + bw >= aw - 1 or y + bh >= ah - 1:
        return None
    fill = area / float(box)
    aspect = max(bw, bh) / float(max(1, min(bw, bh)))
    if fill > 0.55 and aspect < 6:
        return (fill * area, x, y, bw, bh, fill, aspect)
    return None


def _fill_ratio_find_best_component(
    gray: Any, total: float, aw: int, ah: int
) -> "tuple[float, int, int, int, int, float, float] | None":
    """Scan percentile brightness thresholds; return best (score,x,y,bw,bh,fill,aspect) or None."""
    import cv2
    import numpy as np

    close = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
    open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    best: "tuple[float, int, int, int, int, float, float] | None" = None
    for pct in (96, 94, 92, 90):
        thr = float(np.percentile(gray, pct))
        mask = (gray >= thr).astype("uint8")
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close, iterations=1)
        count, _labels, stats, _c = cv2.connectedComponentsWithStats(mask, 8)
        for i in range(1, count):
            scored = _fill_ratio_component_score(stats[i], total, aw, ah)
            if scored is not None and (best is None or scored[0] > best[0]):
                best = scored
    return best


def _fill_ratio_document_crop(
    full: Any,
    source: Path,
    *,
    output_path: str | Path | None,
    output_dir: str | Path | None,
    save: bool,
    auto_orient: bool,
    prefer_portrait: bool,
    max_side: int,
    margin_ratio: float,
    quality: int,
) -> dict[str, Any]:
    """Pick the SOLID bright rectangle (the paper sheet) by connected-component fill-ratio.

    Robust to the hard real-world case the contour tier fails on: a small receipt next to a
    large bright distractor (tape, table edge, light wall). The receipt is a high-fill
    rectangle; the distractor is an L-shape/streak with a low fill-ratio, so it loses even
    when it is bigger or brighter. Threshold the brightest pixels at a few high percentiles,
    morphologically close text gaps, then keep the component maximising fill x area."""
    try:
        import cv2
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"opencv unavailable: {exc}"}

    original_width, original_height = full.size
    scale = min(1.0, max(64, int(max_side)) / max(original_width, original_height))
    rgb = np.asarray(full.convert("RGB"))
    analysis = cv2.resize(rgb, (max(1, int(original_width * scale)), max(1, int(original_height * scale))),
                          interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
    ah, aw = analysis.shape[:2]
    gray = cv2.cvtColor(analysis, cv2.COLOR_RGB2GRAY).astype(np.float32)
    total = float(gray.size)
    best = _fill_ratio_find_best_component(gray, total, aw, ah)
    if best is None:
        return {"ok": False, "reason": "no solid sheet component"}

    score, x, y, bw, bh, fill, aspect = best
    inv = 1.0 / scale
    px = int(bw * max(0.0, margin_ratio))
    py = int(bh * max(0.0, margin_ratio))
    left = max(0, int((x - px) * inv))
    top = max(0, int((y - py) * inv))
    right = min(original_width, int((x + bw + px) * inv))
    bottom = min(original_height, int((y + bh + py) * inv))
    crop_width, crop_height = right - left, bottom - top
    if crop_width < 50 or crop_height < 50:
        return {"ok": False, "reason": "fill-ratio crop too small"}
    bbox_area = (crop_width * crop_height) / float(original_width * original_height)

    oriented, orientation = _orient_document_image(full.crop((left, top, right, bottom)),
                                                   auto_orient=auto_orient, prefer_portrait=prefer_portrait)
    target = ""
    if save:
        target_path = _resolve_output_path(source, output_path, output_dir)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        oriented.save(target_path, format="JPEG", quality=max(1, min(100, int(quality))), optimize=True)
        target = str(target_path)

    return {
        "ok": True,
        "method": "fill-ratio",
        "path": target,
        "originalPath": str(source),
        "box": [left, top, right, bottom],
        "coverage": round((bw * bh * fill) / total, 4),
        "bboxArea": round(bbox_area, 4),
        "quadArea": None,
        "threshold": None,
        "fill": round(fill, 4),
        "component": {
            "area": int(round(bw * bh * fill)),
            "aspect": round(aspect, 4),
            "score": round(score, 4),
            "mask": "fill-ratio",
            "touchesEdge": False,
        },
        "orientation": orientation,
        "originalWidth": original_width,
        "originalHeight": original_height,
        "cropWidth": crop_width,
        "cropHeight": crop_height,
        "width": oriented.size[0],
        "height": oriented.size[1],
    }


def _orient_with_paddle(image, prefer_portrait: bool) -> "tuple[Any, dict[str, Any]] | None":
    """Apply the trained Paddle orientation classifier; return None when absent/not confident."""
    paddle = _paddle_document_angle(image)
    if paddle is None:
        return None
    angle = int(paddle["angle"])
    oriented = image.rotate(angle, expand=True) if angle else image
    return oriented, {
        "enabled": True,
        "angle": angle,
        "rotated": bool(angle),
        "preferPortrait": prefer_portrait,
        "source": "paddle-doc-orientation",
        "score": paddle["score"],
        "width": oriented.size[0],
        "height": oriented.size[1],
    }


def _orient_geometry_candidates(
    image, prefer_portrait: bool, osd_angle: "int | None"
) -> "list[dict[str, Any]]":
    """Score all four rotations with the geometric projection cascade."""
    candidates: list[dict[str, Any]] = []
    for angle in (0, 90, 180, 270):
        rotated = image.rotate(angle, expand=True) if angle else image
        width, height = rotated.size
        projection = _line_orientation_score(rotated)
        portrait_bonus = 0.28 if prefer_portrait and height >= width else 0.0
        osd_bonus = 0.0
        if osd_angle is not None:
            osd_bonus = 1.15 if angle == osd_angle else 0.0
        score = float(projection["score"]) + portrait_bonus + osd_bonus
        candidates.append({
            "angle": angle,
            "score": score,
            "width": width,
            "height": height,
            "portrait": height >= width,
            "projection": projection,
            "osdBonus": osd_bonus,
        })
    return candidates


def _orient_pick_best(
    candidates: "list[dict[str, Any]]", prefer_portrait: bool, osd_angle: "int | None"
) -> dict[str, Any]:
    """Pick the best rotation candidate, restricting to portrait ones when preferred."""
    pool = candidates
    if prefer_portrait and osd_angle is None:
        portrait_candidates = [item for item in candidates if item["portrait"]]
        if portrait_candidates:
            pool = portrait_candidates
    return max(pool, key=lambda item: item["score"])


def _orient_document_image(image, *, auto_orient: bool = True, prefer_portrait: bool = True) -> tuple[Any, dict[str, Any]]:
    if not auto_orient:
        return image, {"enabled": False, "angle": 0, "reason": "disabled", "width": image.size[0], "height": image.size[1]}

    # A trained orientation classifier is authoritative when available: tesseract OSD fails on
    # receipts and the geometric row/col score is backwards for narrow documents. Only the
    # geometric cascade below runs when the model is absent or not confident.
    paddle_oriented = _orient_with_paddle(image, prefer_portrait)
    if paddle_oriented is not None:
        return paddle_oriented

    osd = (
        _tesseract_orientation_correction(image)
        if _should_use_orientation_osd(image)
        else {"ok": False, "skipped": "geometry is not near-square"}
    )
    osd_angle = _osd_preferred_pil_angle(osd)
    candidates = _orient_geometry_candidates(image, prefer_portrait, osd_angle)
    best = _orient_pick_best(candidates, prefer_portrait, osd_angle)
    oriented = image.rotate(int(best["angle"]), expand=True) if best["angle"] else image
    return oriented, {
        "enabled": True,
        "angle": int(best["angle"]),
        "rotated": bool(best["angle"]),
        "preferPortrait": prefer_portrait,
        "width": oriented.size[0],
        "height": oriented.size[1],
        "score": round(float(best["score"]), 6),
        "osd": {
            "ok": bool(osd.get("ok")),
            "rotate": osd.get("rotate"),
            "appliedAngle": osd_angle,
            "confidence": osd.get("confidence"),
            "script": osd.get("script"),
            "scriptConfidence": osd.get("scriptConfidence"),
            **({"error": osd.get("error")} if osd.get("error") else {}),
            **({"skipped": osd.get("skipped")} if osd.get("skipped") else {}),
        },
        "candidates": [
            {
                "angle": item["angle"],
                "score": round(float(item["score"]), 6),
                "width": item["width"],
                "height": item["height"],
                "portrait": item["portrait"],
                "osdBonus": round(float(item["osdBonus"]), 6),
            }
            for item in candidates
        ],
    }


def orient_document_image(image, *, auto_orient: bool = True, prefer_portrait: bool = True) -> tuple[Any, dict[str, Any]]:
    """Public wrapper for callers that already have a cropped document image."""
    return _orient_document_image(image, auto_orient=auto_orient, prefer_portrait=prefer_portrait)



# PaddleOCR and Tesseract text-box detection extracted to _crop_ocr.
from ._crop_ocr import (  # noqa: E402
    _PADDLE_DETECTOR, _PADDLE_ORIENTER,
    _get_paddle_detector, _get_paddle_orienter, _paddle_document_angle,
    _paddleocr_text_boxes, _tesseract_text_boxes, _detect_text_boxes,
)

def _compute_text_extent(
    detected_text: dict[str, Any],
    boxes: list[Any],
) -> "tuple[float, float, float, float]":
    """Compute the (x0, y0, x1, y1) text extent from detected boxes.

    Uses exact min/max for clean detectors; 1st/99th percentile trimming for noisy ones.
    """
    import numpy as np

    lefts = [float(box[0]) for box in boxes]
    tops = [float(box[1]) for box in boxes]
    rights = [float(box[2]) for box in boxes]
    bottoms = [float(box[3]) for box in boxes]
    if detected_text.get("clean") or len(boxes) < 20:
        return min(lefts), min(tops), max(rights), max(bottoms)
    # For horizontal boundaries, trim 1st/99th percentiles only if there are many stray words,
    # but NEVER trim vertical boundaries (tops/bottoms) because receipt headers and totals reside on single edge lines.
    return (
        float(np.percentile(lefts, 1)),
        min(tops),
        float(np.percentile(rights, 99)),
        max(bottoms),
    )


def _apply_background_extension(
    full: Any,
    text_box: "tuple[float, float, float, float]",
    ow: int,
    oh: int,
) -> "tuple[float, float, float, float, bool, dict[str, bool], dict[str, Any]]":
    """Find the paper boundary around the text box and extend per-side where safe.

    Returns (x0, y0, x1, y1, background_used, extended_sides, background_box).
    """
    x0, y0, x1, y1 = text_box
    extended_sides: dict[str, bool] = {"left": False, "top": False, "right": False, "bottom": False}
    background_box = _background_box_around_text(full, text_box)
    if not background_box.get("ok") or not background_box.get("box"):
        return x0, y0, x1, y1, False, extended_sides, background_box
    extended_box, background_used = _extend_text_box_to_paper(
        text_box,
        background_box["box"],
        frame_width=ow,
        frame_height=oh,
    )
    if background_used:
        x0, y0, x1, y1 = extended_box
        extended_sides = {
            "left": x0 < text_box[0],
            "top": y0 < text_box[1],
            "right": x1 > text_box[2],
            "bottom": y1 > text_box[3],
        }
        background_box = {**background_box, "usedForCrop": True}
    else:
        background_box = {**background_box, "usedForCrop": False, "skipReason": "no safe per-side extension"}
    return x0, y0, x1, y1, background_used, extended_sides, background_box


def _text_boundary_document_crop(
    full: Any,
    source: Path,
    *,
    output_path: str | Path | None,
    output_dir: str | Path | None,
    save: bool,
    auto_orient: bool,
    prefer_portrait: bool,
    margin_ratio: float,
    quality: int,
    backend: str = "auto",
    min_conf: float = 45.0,
    min_words: int = 6,
    ocr_max_side: int = 1600,
) -> dict[str, Any]:
    """Crop a document to the boundary of its detected text.

    Detection comes from a dedicated, trained model (PaddleOCR by default, Tesseract as
    fallback) so the result is repeatable across document types and languages without
    per-image tuning. The union of the text boxes follows the document body instead of
    chasing the brightest patch, so the crop is neither cut through the middle nor overly
    tight. The text extent is then snapped out to the detected paper edge per side
    (``_background_box_around_text``) where that edge is a modest enlargement of the text;
    the residual margin is a fixed multiple of the detected text-line height, a
    scale-invariant typographic unit rather than a hand-tuned fraction of the frame.
    Returns ``ok: False`` (so the caller falls back to the geometric cascade) when no text
    backend is available or the frame has too little detected text (e.g. a blank sheet or
    a synthetic test image).
    """
    try:
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"text-boundary deps unavailable: {exc}"}

    ow, oh = full.size
    detected_text = _detect_text_boxes(full, backend=backend, min_conf=min_conf, min_words=min_words, ocr_max_side=ocr_max_side)
    if not detected_text.get("ok"):
        return detected_text

    boxes = detected_text.get("boxes") or []
    x0, y0, x1, y1 = _compute_text_extent(detected_text, boxes)
    text_box = (x0, y0, x1, y1)
    x0, y0, x1, y1, background_used, extended_sides, background_box = _apply_background_extension(full, text_box, ow, oh)

    bw = x1 - x0
    bh = y1 - y0
    if bw < 40 or bh < 40:
        return {"ok": False, "reason": "text region too small"}

    line_height = float(detected_text.get("lineHeight") or 0.0)
    if line_height <= 0.0:
        line_height = max(8.0, _median_box_height(boxes))

    def _side_pad(dim: float, extended: bool, lines: float) -> float:
        unit = (0.3 if extended else lines) * line_height
        return max(float(margin_ratio) * dim, unit)

    left_pad = _side_pad(bw, extended_sides["left"], 1.0)
    right_pad = _side_pad(bw, extended_sides["right"], 1.0)
    top_pad = _side_pad(bh, extended_sides["top"], 1.0)
    bottom_pad = _side_pad(bh, extended_sides["bottom"], 1.6)
    box = _clip_box((x0 - left_pad, y0 - top_pad, x1 + right_pad, y1 + bottom_pad), ow, oh)
    bbox_area = ((box[2] - box[0]) * (box[3] - box[1])) / float(ow * oh)
    if (not background_box.get("ok") and bbox_area > 0.82) or bbox_area > 0.985:
        box = (0, 0, ow, oh)
        bbox_area = 1.0

    cropped = full.crop(box)
    oriented, orientation = _orient_document_image(cropped, auto_orient=auto_orient, prefer_portrait=prefer_portrait)

    target = ""
    if save:
        target_path = _resolve_output_path(source, output_path, output_dir)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        oriented.save(target_path, format="JPEG", quality=max(1, min(100, int(quality))), optimize=True)
        target = str(target_path)

    return {
        "ok": True,
        "method": "text-boundary",
        "path": target,
        "originalPath": str(source),
        "box": list(box),
        "bboxArea": round(bbox_area, 4),
        "textBoundaryBackend": detected_text.get("backend"),
        "wordCount": int(detected_text.get("wordCount") or len(boxes)),
        "background": background_box if background_box.get("ok") else None,
        "backgroundUsedForCrop": background_used,
        "backgroundExtendedSides": extended_sides,
        "orientation": orientation,
        "originalWidth": ow,
        "originalHeight": oh,
        "cropWidth": box[2] - box[0],
        "cropHeight": box[3] - box[1],
        "width": oriented.size[0],
        "height": oriented.size[1],
    }


def _ddc_run_tier(
    runner: Any,
    accept: Any,
    partial_rejection: "dict[str, Any] | None",
    save: bool,
) -> "tuple[dict[str, Any], dict[str, Any] | None, bool]":
    """Run one cascade tier; return (result, partial_rejection, accepted).

    `runner(save)` produces the tier result; an accepted tier re-runs with save=True
    when persisting. The first partial-edge rejection seen is kept for diagnostics."""
    result = _reject_partial_edge_crop(runner(False))
    if result.get("partialEdge") and partial_rejection is None:
        partial_rejection = result
    if not (result.get("ok") and accept(result)):
        return result, partial_rejection, False
    if save:
        result = _reject_partial_edge_crop(runner(True))
    return result, partial_rejection, True


def _ddc_geometry_cascade(
    full: Any,
    source: Path,
    partial_rejection: "dict[str, Any] | None",
    save: bool,
    kwargs_opencv: dict[str, Any],
    kwargs_fill: dict[str, Any],
    kwargs_text_region: dict[str, Any],
) -> "tuple[dict[str, Any] | None, dict[str, Any] | None]":
    """Run opencv → fill-ratio → opencv-fallback → text-region; return (early_result | None, partial_rejection)."""
    def run_opencv(save_flag: bool) -> dict[str, Any]:
        return _opencv_document_crop(full, source, save=save_flag, **kwargs_opencv)

    def accept_opencv(result: dict[str, Any]) -> bool:
        area, _component, large_edge_component = _ddc_opencv_result_params(result)
        return area <= 0.55 and not large_edge_component

    opencv_result, partial_rejection, accepted = _ddc_run_tier(run_opencv, accept_opencv, partial_rejection, save)
    if accepted:
        return opencv_result, partial_rejection
    opencv_area, opencv_component, _large_edge = _ddc_opencv_result_params(opencv_result)

    fill_result, partial_rejection, accepted = _ddc_run_tier(
        lambda save_flag: _fill_ratio_document_crop(full, source, save=save_flag, **kwargs_fill),
        lambda result: _ddc_should_prefer_fill(result, opencv_result, opencv_component, opencv_area),
        partial_rejection, save,
    )
    if accepted:
        return fill_result, partial_rejection

    if opencv_result.get("ok"):
        if not save:
            return opencv_result, partial_rejection
        return _reject_partial_edge_crop(run_opencv(True)), partial_rejection

    text_region_result, partial_rejection, accepted = _ddc_run_tier(
        lambda save_flag: _text_region_document_crop(full, source, save=save_flag, **kwargs_text_region),
        lambda result: True,
        partial_rejection, save,
    )
    if accepted:
        return text_region_result, partial_rejection

    return None, partial_rejection


def _ddc_text_boundary_branch(
    full: Any,
    source: Path,
    partial_rejection: "dict[str, Any] | None",
    save: bool,
    kwargs_opencv: dict[str, Any],
    *,
    output_path: "str | Path | None",
    output_dir: "str | Path | None",
    auto_orient: bool,
    prefer_portrait: bool,
    margin_ratio: float,
    quality: int,
    text_boundary_backend: str,
) -> "tuple[dict[str, Any] | None, dict[str, Any] | None]":
    """Run the text-boundary tier; return (early_result | None, updated_partial_rejection)."""
    text_boundary_result = _text_boundary_document_crop(
        full, source, save=False, margin_ratio=margin_ratio, quality=quality,
        output_path=output_path, output_dir=output_dir,
        auto_orient=auto_orient, prefer_portrait=prefer_portrait, backend=text_boundary_backend,
    )
    text_boundary_result = _reject_partial_edge_crop(text_boundary_result)
    if text_boundary_result.get("partialEdge") and partial_rejection is None:
        partial_rejection = text_boundary_result
    if not text_boundary_result.get("ok"):
        return None, partial_rejection
    if _text_boundary_should_probe_geometry(text_boundary_result):
        geometry_probe = _reject_partial_edge_crop(_opencv_document_crop(full, source, save=False, **kwargs_opencv))
        if geometry_probe.get("partialEdge") and partial_rejection is None:
            partial_rejection = geometry_probe
        if _prefer_geometry_over_text_boundary(text_boundary_result, geometry_probe):
            return _reject_partial_edge_crop(_opencv_document_crop(full, source, save=save, **kwargs_opencv)), partial_rejection
    if not save:
        return text_boundary_result, partial_rejection
    return _reject_partial_edge_crop(_text_boundary_document_crop(
        full, source, save=True, margin_ratio=margin_ratio, quality=quality,
        output_path=output_path, output_dir=output_dir,
        auto_orient=auto_orient, prefer_portrait=prefer_portrait, backend=text_boundary_backend,
    )), partial_rejection


def _ddc_load_image(image_path: "str | Path") -> "tuple[Any, Path, int, int] | dict[str, Any]":
    """Load and validate the source image; return (full, source, width, height) or an error dict."""
    from PIL import Image, ImageOps

    source = Path(image_path).expanduser().resolve()
    if not source.is_file():
        return {"ok": False, "reason": f"image not found: {source}", "originalPath": str(source)}
    try:
        with Image.open(source) as opened:
            full = ImageOps.exif_transpose(opened).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"image decode failed: {exc}", "originalPath": str(source)}
    w, h = full.size
    if w < 80 or h < 80:
        return {"ok": False, "reason": "image too small", "originalPath": str(source), "originalWidth": w, "originalHeight": h}
    return full, source, w, h


def _ddc_opencv_result_params(opencv_result: dict[str, Any]) -> "tuple[float, dict[str, Any], bool]":
    """Return (opencv_area, opencv_component, large_edge_component) from an opencv result."""
    opencv_component = opencv_result.get("component") if isinstance(opencv_result.get("component"), dict) else {}
    opencv_area = float(opencv_result.get("bboxArea") or 1.0) if opencv_result.get("ok") else 1.0
    large_edge_component = bool(opencv_component.get("touchesEdge")) and opencv_area > 0.38
    return opencv_area, opencv_component, large_edge_component


def _ddc_should_prefer_fill(
    fill_result: dict[str, Any],
    opencv_result: dict[str, Any],
    opencv_component: dict[str, Any],
    opencv_area: float,
) -> bool:
    """Return True when the fill-ratio result should be preferred over opencv."""
    fill_area = float(fill_result.get("bboxArea") or 1.0)
    opencv_edge = float(opencv_component.get("edgeDensity") or 0.0)
    contained = _box_containment(fill_result.get("box"), opencv_result.get("box")) if opencv_result.get("ok") else 0.0
    fragment_of_document = contained >= 0.85 and opencv_edge >= 0.05
    return fill_area < 0.5 and not fragment_of_document and (not opencv_result.get("ok") or fill_area < 0.6 * opencv_area)


def _ddc_validate_component_crop(
    box: tuple[int, int, int, int],
    original_width: int,
    original_height: int,
    coverage: float,
    bbox_area: float,
    source: Path,
) -> "dict[str, Any] | None":
    """Validate the connected-component crop box; return an error dict or None if ok."""
    crop_width = box[2] - box[0]
    crop_height = box[3] - box[1]
    if crop_width < 50 or crop_height < 50:
        return {"ok": False, "reason": "crop too small", "originalPath": str(source), "box": list(box)}
    if box[0] <= 3 and box[1] <= 3 and box[2] >= original_width - 3 and box[3] >= original_height - 3:
        return {"ok": False, "reason": "crop equals original", "originalPath": str(source), "box": list(box)}
    partial_reason = _partial_edge_document_reason(
        {"box": list(box), "originalWidth": original_width, "originalHeight": original_height, "bboxArea": round(bbox_area, 4)}
    )
    if partial_reason:
        return {
            "ok": False,
            "reason": partial_reason,
            "partialEdge": True,
            "originalPath": str(source),
            "box": list(box),
            "coverage": round(coverage, 4),
            "bboxArea": round(bbox_area, 4),
            "originalWidth": original_width,
            "originalHeight": original_height,
            "cropWidth": crop_width,
            "cropHeight": crop_height,
        }
    return None


def _ddc_connected_component_crop(
    full: Any,
    source: Path,
    candidates: list[dict[str, Any]],
    scale: float,
    aw: int,
    ah: int,
    original_width: int,
    original_height: int,
    partial_rejection: "dict[str, Any] | None",
    *,
    save: bool,
    output_path: "str | Path | None",
    output_dir: "str | Path | None",
    quality: int,
    margin_ratio: float,
    auto_orient: bool,
    prefer_portrait: bool,
) -> dict[str, Any]:
    """Finalise the connected-component candidate into a crop result."""
    if not candidates:
        if partial_rejection is not None:
            return partial_rejection
        return {
            "ok": False,
            "reason": "no reliable document component",
            "originalPath": str(source),
            "originalWidth": original_width,
            "originalHeight": original_height,
        }

    best = max(candidates, key=lambda item: item["score"])
    left = int(best["left"])
    top = int(best["top"])
    right = int(best["right"])
    bottom = int(best["bottom"])
    bw = max(1, right - left + 1)
    bh = max(1, bottom - top + 1)
    coverage = best["area"] / float(aw * ah)
    bbox_area = best["bboxArea"]
    if bbox_area > 0.92:
        return {
            "ok": False,
            "reason": "document already fills frame",
            "originalPath": str(source),
            "coverage": round(coverage, 4),
            "bboxArea": round(bbox_area, 4),
            "originalWidth": original_width,
            "originalHeight": original_height,
        }

    pad_x = max(4, int(bw * max(0.0, margin_ratio)))
    pad_y = max(4, int(bh * max(0.0, margin_ratio)))
    left = max(0, left - pad_x)
    top = max(0, top - pad_y)
    right = min(aw - 1, right + pad_x)
    bottom = min(ah - 1, bottom + pad_y)
    inv_scale = 1.0 / scale
    box = (
        max(0, int(left * inv_scale)),
        max(0, int(top * inv_scale)),
        min(original_width, int((right + 1) * inv_scale)),
        min(original_height, int((bottom + 1) * inv_scale)),
    )
    crop_width = box[2] - box[0]
    crop_height = box[3] - box[1]
    validation_error = _ddc_validate_component_crop(box, original_width, original_height, coverage, bbox_area, source)
    if validation_error is not None:
        return validation_error

    cropped = full.crop(box)
    oriented, orientation = _orient_document_image(cropped, auto_orient=auto_orient, prefer_portrait=prefer_portrait)

    target = ""
    if save:
        target_path = _resolve_output_path(source, output_path, output_dir)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        oriented.save(target_path, format="JPEG", quality=max(1, min(100, int(quality))), optimize=True)
        target = str(target_path)

    return {
        "ok": True,
        "method": "connected-component",
        "path": target,
        "originalPath": str(source),
        "box": list(box),
        "coverage": round(coverage, 4),
        "bboxArea": round(bbox_area, 4),
        "threshold": best["threshold"],
        "fill": round(best["fill"], 4),
        "component": {
            "area": best["area"],
            "aspect": round(best["aspect"], 4),
            "score": round(best["score"], 4),
        },
        "orientation": orientation,
        "originalWidth": original_width,
        "originalHeight": original_height,
        "cropWidth": crop_width,
        "cropHeight": crop_height,
        "width": oriented.size[0],
        "height": oriented.size[1],
    }


def detect_document_crop(
    image: str | Path,
    *,
    output_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    save: bool = True,
    auto_orient: bool = True,
    prefer_portrait: bool = True,
    max_side: int = 700,
    margin_ratio: float = 0.035,
    quality: int = 94,
    min_component_area_ratio: float = 0.004,
    use_text_boundary: bool = True,
    text_boundary_backend: str = "auto",
) -> dict[str, Any]:
    """Detect and optionally write a cropped document image.

    Returns a metadata dict. ``ok`` is true only when a reliable crop is written
    or, with ``save=False``, when a reliable box is detected.
    """
    loaded = _ddc_load_image(image)
    if isinstance(loaded, dict):
        return loaded
    full, source, original_width, original_height = loaded

    _kwargs_opencv = dict(
        output_path=output_path, output_dir=output_dir, auto_orient=auto_orient,
        prefer_portrait=prefer_portrait, max_side=max_side, margin_ratio=margin_ratio,
        quality=quality, min_component_area_ratio=min_component_area_ratio,
    )
    _kwargs_fill = dict(
        output_path=output_path, output_dir=output_dir, auto_orient=auto_orient,
        prefer_portrait=prefer_portrait, max_side=max_side, margin_ratio=margin_ratio, quality=quality,
    )
    partial_rejection: dict[str, Any] | None = None

    if use_text_boundary:
        early, partial_rejection = _ddc_text_boundary_branch(
            full, source, partial_rejection, save, _kwargs_opencv,
            output_path=output_path, output_dir=output_dir, auto_orient=auto_orient,
            prefer_portrait=prefer_portrait, margin_ratio=margin_ratio, quality=quality,
            text_boundary_backend=text_boundary_backend,
        )
        if early is not None:
            return early

    _kwargs_text_region = dict(
        output_path=output_path, output_dir=output_dir, auto_orient=auto_orient,
        prefer_portrait=prefer_portrait, max_side=max_side, margin_ratio=margin_ratio, quality=quality,
    )
    cascade_result, partial_rejection = _ddc_geometry_cascade(
        full, source, partial_rejection, save, _kwargs_opencv, _kwargs_fill, _kwargs_text_region,
    )
    if cascade_result is not None:
        return cascade_result

    scale = min(1.0, max(64, int(max_side)) / max(original_width, original_height))
    analysis = full.resize((max(1, int(original_width * scale)), max(1, int(original_height * scale)))) if scale < 1.0 else full
    aw, ah = analysis.size
    raw = analysis.tobytes()
    candidates: list[dict[str, Any]] = []
    for threshold in (185, 180, 190, 175, 200, 170):
        candidates.extend(_candidate_components(raw, aw, ah, threshold, min_component_area_ratio=min_component_area_ratio))
    return _ddc_connected_component_crop(
        full, source, candidates, scale, aw, ah, original_width, original_height, partial_rejection,
        save=save, output_path=output_path, output_dir=output_dir, quality=quality,
        margin_ratio=margin_ratio, auto_orient=auto_orient, prefer_portrait=prefer_portrait,
    )


@conn.handler("document/query/detect", isolated=True, meta={"label": "Detect document crop box", "cliAlias": "detect"})
def document_detect(
    image: str = "",
    auto_orient: bool = True,
    prefer_portrait: bool = True,
    max_side: int = 700,
    margin_ratio: float = 0.035,
    min_component_area_ratio: float = 0.004,
    use_text_boundary: bool = True,
    text_boundary_backend: str = "auto",
) -> dict[str, Any]:
    """Detect a document/receipt bounding box without writing a cropped file."""
    if not image:
        return urirun.fail("image is required", connector=CONNECTOR_ID)
    result = detect_document_crop(
        image,
        save=False,
        auto_orient=auto_orient,
        prefer_portrait=prefer_portrait,
        max_side=max_side,
        margin_ratio=margin_ratio,
        min_component_area_ratio=min_component_area_ratio,
        use_text_boundary=use_text_boundary,
        text_boundary_backend=text_boundary_backend,
    )
    if result.get("ok"):
        return urirun.tag(urirun.ok(connector=CONNECTOR_ID, crop=result, image=str(_path(image))), "crop-detection")
    return urirun.fail(str(result.get("reason", "document not detected")), connector=CONNECTOR_ID, crop=result, image=str(_path(image)))


@conn.handler("document/query/crop", isolated=True, meta={"label": "Crop document from image", "cliAlias": "crop"})
def document_crop(
    image: str = "",
    output_path: str = "",
    output_dir: str = "",
    max_side: int = 700,
    margin_ratio: float = 0.035,
    quality: int = 94,
    auto_orient: bool = True,
    prefer_portrait: bool = True,
    fail_if_uncertain: bool = False,
    min_component_area_ratio: float = 0.004,
    use_text_boundary: bool = True,
    text_boundary_backend: str = "auto",
) -> dict[str, Any]:
    """Detect and crop a document/receipt from an image.

    With ``fail_if_uncertain=false`` (default), the route succeeds and returns the
    original path when no reliable crop is available. That makes it safe as a
    preprocessing step before OCR.
    """
    if not image:
        return urirun.fail("image is required", connector=CONNECTOR_ID)
    result = detect_document_crop(
        image,
        output_path=output_path or None,
        output_dir=output_dir or None,
        save=True,
        auto_orient=auto_orient,
        prefer_portrait=prefer_portrait,
        max_side=max_side,
        margin_ratio=margin_ratio,
        quality=quality,
        min_component_area_ratio=min_component_area_ratio,
        use_text_boundary=use_text_boundary,
        text_boundary_backend=text_boundary_backend,
    )
    if result.get("ok"):
        return urirun.tag(urirun.ok(
            connector=CONNECTOR_ID,
            image=str(_path(image)),
            path=result.get("path") or str(_path(image)),
            originalPath=result.get("originalPath") or str(_path(image)),
            crop=result,
        ), "document-crop")
    if fail_if_uncertain:
        return urirun.fail(str(result.get("reason", "document not detected")), connector=CONNECTOR_ID, image=str(_path(image)), crop=result)
    return urirun.tag(urirun.ok(
        connector=CONNECTOR_ID,
        image=str(_path(image)),
        path=str(_path(image)),
        originalPath=str(_path(image)),
        crop=result,
    ), "document-crop")

@conn.handler("smartcrop://host/doctor/query/report", isolated=True, meta={"label": "Connector readiness report"})
def doctor() -> dict[str, Any]:
    """Return a safe, read-only connector readiness report for CI smoke tests."""
    return {
        "ok": True,
        "connector": CONNECTOR_ID,
        "version": _connector_version(),
        "status": "ready",
    }


def _connector_version() -> str:
    try:
        from importlib.metadata import version

        return version("urirun-connector-smart-crop")
    except Exception:
        return "0.1.0"


def connector_manifest() -> dict[str, Any]:
    manifest_path = Path(__file__).with_name("connector.manifest.json")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def urirun_bindings() -> dict[str, Any]:
    return conn.bindings()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"--help", "-h"}:
        print("usage: urirun-smart-crop <image> [output-dir]", file=sys.stderr)
        return 2
    image = argv[0]
    output_dir = argv[1] if len(argv) > 1 else ""
    print(json.dumps(document_crop(image=image, output_dir=output_dir), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
