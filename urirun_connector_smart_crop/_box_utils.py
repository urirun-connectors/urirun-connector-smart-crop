# Author: Tom Sapletta · https://tom.sapletta.com
# Part of the ifURI solution.

"""Geometry and box-decision helpers for smart-crop.

Extracted from core.py to keep the main module under 1800 lines.
"""

from __future__ import annotations

import math
from typing import Any

def _distance(a: Any, b: Any) -> float:
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def _order_quad_points(points: Any) -> Any:
    import numpy as np

    pts = np.asarray(points, dtype="float32").reshape(4, 2)
    ordered = np.zeros((4, 2), dtype="float32")
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(4)
    ordered[0] = pts[int(np.argmin(sums))]
    ordered[2] = pts[int(np.argmax(sums))]
    ordered[1] = pts[int(np.argmin(diffs))]
    ordered[3] = pts[int(np.argmax(diffs))]
    return ordered


def _expand_quad(points: Any, margin_ratio: float, width: int, height: int) -> Any:
    import numpy as np

    pts = np.asarray(points, dtype="float32").reshape(4, 2)
    center = pts.mean(axis=0)
    factor = 1.0 + (2.0 * max(0.0, float(margin_ratio)))
    expanded = center + (pts - center) * factor
    expanded[:, 0] = np.clip(expanded[:, 0], 0, max(0, width - 1))
    expanded[:, 1] = np.clip(expanded[:, 1], 0, max(0, height - 1))
    return expanded.astype("float32")


def _quad_dimensions(points: Any) -> tuple[int, int]:
    ordered = _order_quad_points(points)
    width_a = _distance(ordered[2], ordered[3])
    width_b = _distance(ordered[1], ordered[0])
    height_a = _distance(ordered[1], ordered[2])
    height_b = _distance(ordered[0], ordered[3])
    return max(1, int(round(max(width_a, width_b)))), max(1, int(round(max(height_a, height_b))))


def _warp_quad(full: Any, points: Any) -> Any:
    import cv2
    import numpy as np
    from PIL import Image

    ordered = _order_quad_points(points)
    width, height = _quad_dimensions(ordered)
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(np.asarray(full.convert("RGB")), matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(warped)


def _contour_quad(contour: Any) -> Any | None:
    import cv2
    import numpy as np

    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return None
    for epsilon_ratio in (0.015, 0.025, 0.035, 0.05, 0.075):
        approx = cv2.approxPolyDP(contour, epsilon_ratio * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype("float32")

    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect).astype("float32")
    box_area = max(1.0, float(rect[1][0] * rect[1][1]))
    fill = float(cv2.contourArea(contour)) / box_area
    if fill >= 0.45:
        return box
    return None



def _box_containment(inner: Any, outer: Any) -> float:
    """Fraction of the ``inner`` box's area that lies inside the ``outer`` box.

    Both boxes are ``[left, top, right, bottom]``. Returns 0.0 when either box is
    missing or degenerate. 1.0 means ``inner`` is fully enclosed by ``outer``.
    """
    try:
        il, it, ir, ib = (float(v) for v in inner)
        ol, ot, orr, ob = (float(v) for v in outer)
    except (TypeError, ValueError):
        return 0.0
    inner_area = max(0.0, ir - il) * max(0.0, ib - it)
    if inner_area <= 0.0:
        return 0.0
    iw = max(0.0, min(ir, orr) - max(il, ol))
    ih = max(0.0, min(ib, ob) - max(it, ot))
    return (iw * ih) / inner_area


def _box_area(box: Any) -> float:
    try:
        left, top, right, bottom = (float(v) for v in box)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, right - left) * max(0.0, bottom - top)


def _box_size(box: Any) -> tuple[float, float]:
    try:
        left, top, right, bottom = (float(v) for v in box)
    except (TypeError, ValueError):
        return 0.0, 0.0
    return max(0.0, right - left), max(0.0, bottom - top)


def _box_union(a: Any, b: Any) -> list[float]:
    left_a, top_a, right_a, bottom_a = (float(v) for v in a)
    left_b, top_b, right_b, bottom_b = (float(v) for v in b)
    return [min(left_a, left_b), min(top_a, top_b), max(right_a, right_b), max(bottom_a, bottom_b)]


def _extend_text_box_to_paper(
    text_box: Any,
    paper_box: Any,
    *,
    max_side_overshoot: float = 0.5,
    max_top_overshoot: float = 0.45,
    max_bottom_overshoot: float = 0.85,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> tuple[list[float], bool]:
    """Extend the text box toward the paper box, per side, only where the paper is a
    modest enlargement of the text.

    A side where the paper reaches far beyond the text (the receipt merged with a
    textured/dark background, or OCR missed a faint margin) is left at the text edge,
    while a side where the paper extends only a little (the real sheet margin, or a
    footer the OCR missed) is accepted. This is a finer decision than an all-or-nothing
    accept/reject of the whole paper box, so it neither crops through a footer nor blows
    the box out to the background. Returns ``(box, extended_any)``.
    """
    tx0, ty0, tx1, ty1 = (float(v) for v in text_box)
    px0, py0, px1, py1 = (float(v) for v in paper_box)
    tw = max(1.0, tx1 - tx0)
    th = max(1.0, ty1 - ty0)
    def _allow_extension(overshoot: float, max_overshoot: float, touches_frame: bool) -> bool:
        # A background component touching the camera frame is often the document merged
        # with the table/wall. Keep tiny hairline extensions, but do not let such a
        # component drag the crop out to y=0/x=0 and leave a large slab of background.
        frame_limit = min(max_overshoot, 0.18) if touches_frame else max_overshoot
        return overshoot <= frame_limit

    touches_left = frame_width is not None and px0 <= 2
    touches_right = frame_width is not None and px1 >= frame_width - 3
    touches_top = frame_height is not None and py0 <= 2
    touches_bottom = frame_height is not None and py1 >= frame_height - 3
    left_overshoot = (tx0 - px0) / tw
    top_overshoot = (ty0 - py0) / th
    right_overshoot = (px1 - tx1) / tw
    bottom_overshoot = (py1 - ty1) / th

    nx0 = px0 if (px0 < tx0 and _allow_extension(left_overshoot, max_side_overshoot, touches_left)) else tx0
    ny0 = py0 if (py0 < ty0 and _allow_extension(top_overshoot, max_top_overshoot, touches_top)) else ty0
    nx1 = px1 if (px1 > tx1 and _allow_extension(right_overshoot, max_side_overshoot, touches_right)) else tx1
    ny1 = py1 if (py1 > ty1 and _allow_extension(bottom_overshoot, max_bottom_overshoot, touches_bottom)) else ty1
    extended = (nx0, ny0, nx1, ny1) != (tx0, ty0, tx1, ty1)
    return [nx0, ny0, nx1, ny1], extended


def _box_axis_containment(inner: Any, outer: Any) -> tuple[float, float]:
    try:
        il, it, ir, ib = (float(v) for v in inner)
        ol, ot, orr, ob = (float(v) for v in outer)
    except (TypeError, ValueError):
        return 0.0, 0.0
    inner_width = max(0.0, ir - il)
    inner_height = max(0.0, ib - it)
    if inner_width <= 0.0 or inner_height <= 0.0:
        return 0.0, 0.0
    overlap_width = max(0.0, min(ir, orr) - max(il, ol))
    overlap_height = max(0.0, min(ib, ob) - max(it, ot))
    return overlap_width / inner_width, overlap_height / inner_height


def _clip_box(box: Any, width: int, height: int) -> tuple[int, int, int, int]:
    left, top, right, bottom = (float(v) for v in box)
    return (
        max(0, min(width - 1, int(math.floor(left)))),
        max(0, min(height - 1, int(math.floor(top)))),
        max(1, min(width, int(math.ceil(right)))),
        max(1, min(height, int(math.ceil(bottom)))),
    )


def _background_box_is_safe_for_text_crop(background_box: dict[str, Any], width: int, height: int) -> tuple[bool, str]:
    box = background_box.get("box")
    if not box:
        return False, "missing box"
    left, top, right, bottom = (float(value) for value in box)
    touches_frame = left <= 2 or top <= 2 or right >= width - 3 or bottom >= height - 3
    bbox_area = float(background_box.get("bboxArea") or (_box_area(box) / float(width * height)))
    box_width = max(0.0, right - left) / float(max(1, width))
    box_height = max(0.0, bottom - top) / float(max(1, height))
    if touches_frame and (bbox_area > 0.45 or box_width > 0.80 or box_height > 0.80):
        return False, "background component touches frame and is too large"
    return True, ""


def _edge_fragment_reason(
    touches_left: bool,
    touches_right: bool,
    touches_top: bool,
    touches_bottom: bool,
    width_ratio: float,
    height_ratio: float,
    area_ratio: float,
) -> str:
    """Return a geometry-based rejection reason for an edge-touching crop fragment."""
    if (touches_left or touches_right) and width_ratio < 0.34 and height_ratio > 0.82:
        return "partial document at horizontal frame edge"
    if (touches_top or touches_bottom) and height_ratio < 0.34 and width_ratio > 0.82:
        return "partial document at vertical frame edge"
    if (touches_left or touches_right or touches_top or touches_bottom) and area_ratio < 0.035 and min(width_ratio, height_ratio) < 0.22:
        return "partial document fragment at frame edge"
    return ""


def _text_strip_reason(
    word_count: int,
    touches_left: bool,
    touches_right: bool,
    width_ratio: float,
    area_ratio: float,
) -> str:
    """Return a rejection reason when a text-dense strip is clipped at the frame edge."""
    if word_count >= 12 and (touches_left or touches_right) and width_ratio < 0.42 and area_ratio < 0.28:
        return "partial text strip at frame edge"
    return ""


def _partial_edge_document_reason(result: dict[str, Any], width: int | None = None, height: int | None = None) -> str:
    """Return a rejection reason when a crop is likely only a clipped edge fragment."""
    box = result.get("box")
    if not box:
        return ""
    try:
        ow = int(width or result.get("originalWidth") or 0)
        oh = int(height or result.get("originalHeight") or 0)
        left, top, right, bottom = (float(value) for value in box)
    except (TypeError, ValueError):
        return ""
    if ow <= 0 or oh <= 0:
        return ""
    crop_width = max(0.0, right - left)
    crop_height = max(0.0, bottom - top)
    if crop_width <= 0.0 or crop_height <= 0.0:
        return "empty crop box"

    width_ratio = crop_width / float(ow)
    height_ratio = crop_height / float(oh)
    area_ratio = (crop_width * crop_height) / float(ow * oh)
    touches_left = left <= 2
    touches_right = right >= ow - 3
    touches_top = top <= 2
    touches_bottom = bottom >= oh - 3

    geom_reason = _edge_fragment_reason(touches_left, touches_right, touches_top, touches_bottom, width_ratio, height_ratio, area_ratio)
    if geom_reason:
        return geom_reason
    try:
        word_count = int(result.get("wordCount") or 0)
    except (TypeError, ValueError):
        word_count = 0
    return _text_strip_reason(word_count, touches_left, touches_right, width_ratio, area_ratio)


def _reject_partial_edge_crop(result: dict[str, Any]) -> dict[str, Any]:
    if not result.get("ok"):
        return result
    reason = _partial_edge_document_reason(result)
    if not reason:
        return result
    return {
        **result,
        "ok": False,
        "reason": reason,
        "partialEdge": True,
    }


def _text_boundary_should_probe_geometry(result: dict[str, Any]) -> bool:
    if not result.get("ok") or result.get("method") != "text-boundary":
        return False
    if not result.get("backgroundUsedForCrop") and result.get("background"):
        return True
    box = result.get("box") or []
    try:
        top = float(box[1])
        bottom = float(box[3])
        height = float(result.get("originalHeight") or 0)
    except (TypeError, ValueError, IndexError):
        return False
    return height > 0 and (top <= 2 or bottom >= height - 3)


def _prefer_geometry_guard_result(geometry_result: dict[str, Any]) -> bool:
    """Return True when the geometry result is an ok opencv-perspective crop."""
    return bool(geometry_result.get("ok")) and geometry_result.get("method") == "opencv-perspective"


def _prefer_geometry_sizes_ok(text_box: Any, geometry_box: Any) -> bool:
    """Return True when both boxes have positive dimensions."""
    text_width, text_height = _box_size(text_box)
    geometry_width, geometry_height = _box_size(geometry_box)
    return text_width > 0 and text_height > 0 and geometry_width > 0 and geometry_height > 0


def _prefer_geometry_containment_ok(text_box: Any, geometry_box: Any) -> bool:
    """Return True when the text box is well-contained inside the geometry box."""
    horizontal_containment, vertical_containment = _box_axis_containment(text_box, geometry_box)
    return horizontal_containment >= 0.88 and vertical_containment >= 0.98


def _prefer_geometry_ratios(text_box: Any, geometry_box: Any) -> "tuple[float, float, float]":
    """Return (width_ratio, height_ratio, area_ratio) between geometry and text boxes."""
    text_width, text_height = _box_size(text_box)
    geometry_width, geometry_height = _box_size(geometry_box)
    width_ratio = geometry_width / text_width
    height_ratio = geometry_height / text_height
    area_ratio = _box_area(geometry_box) / max(1.0, _box_area(text_box))
    return width_ratio, height_ratio, area_ratio


def _prefer_geometry_edge_flags(
    text_result: dict[str, Any],
    geometry_result: dict[str, Any],
    text_box: Any,
    geometry_box: Any,
) -> "tuple[bool, bool]":
    """Return (reaches_bottom, restores_high_header) flags for geometry preference logic."""
    try:
        image_height = float(text_result.get("originalHeight") or geometry_result.get("originalHeight") or 0)
        text_top = float(text_box[1])
        text_bottom = float(text_box[3])
        geometry_top = float(geometry_box[1])
        geometry_bottom = float(geometry_box[3])
    except (TypeError, ValueError, IndexError):
        return False, False
    reaches_bottom = image_height > 0 and geometry_bottom >= image_height - 3 and text_bottom < image_height * 0.90
    restores_high_header = image_height > 0 and text_top > image_height * 0.25 and geometry_top < text_top - (image_height * 0.12)
    return reaches_bottom, restores_high_header


def _prefer_geometry_word_count(text_result: dict[str, Any]) -> int:
    """Return the word count from a text-boundary result, or 0 on error."""
    try:
        return int(text_result.get("wordCount") or 0)
    except (TypeError, ValueError):
        return 0


def _prefer_geometry_rules(
    width_ratio: float,
    height_ratio: float,
    area_ratio: float,
    word_count: int,
    reaches_bottom: bool,
    restores_high_header: bool,
) -> bool:
    """Decision rules once the guard chain has passed."""
    if width_ratio <= 1.35 and area_ratio <= 1.50 and height_ratio >= 1.05:
        return True
    if word_count and word_count < 18 and 1.12 <= width_ratio <= 1.55 and area_ratio <= 1.55:
        return True
    if restores_high_header and width_ratio <= 1.45 and area_ratio <= 2.20 and height_ratio >= 1.22:
        return True
    return reaches_bottom and width_ratio <= 1.40 and area_ratio <= 1.65 and height_ratio >= 1.08


def _prefer_geometry_over_text_boundary(text_result: dict[str, Any], geometry_result: dict[str, Any]) -> bool:
    if not _prefer_geometry_guard_result(geometry_result):
        return False
    text_box = text_result.get("box")
    geometry_box = geometry_result.get("box")
    if not text_box or not geometry_box:
        return False
    if not _prefer_geometry_sizes_ok(text_box, geometry_box):
        return False
    if not _prefer_geometry_containment_ok(text_box, geometry_box):
        return False
    width_ratio, height_ratio, area_ratio = _prefer_geometry_ratios(text_box, geometry_box)
    reaches_bottom, restores_high_header = _prefer_geometry_edge_flags(text_result, geometry_result, text_box, geometry_box)
    return _prefer_geometry_rules(
        width_ratio, height_ratio, area_ratio,
        _prefer_geometry_word_count(text_result), reaches_bottom, restores_high_header,
    )


def _background_box_around_text(full: Any, text_box: Any, *, max_side: int = 700) -> dict[str, Any]:
    """Find the background-contrast paper component that contains the OCR text box."""
    try:
        import cv2
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"opencv unavailable: {exc}"}

    original_width, original_height = full.size
    scale = min(1.0, max(64, int(max_side)) / max(original_width, original_height))
    rgb = np.asarray(full.convert("RGB"))
    analysis = cv2.resize(
        rgb,
        (max(1, int(original_width * scale)), max(1, int(original_height * scale))),
        interpolation=cv2.INTER_AREA,
    ) if scale < 1.0 else rgb
    ah, aw = analysis.shape[:2]
    lab = cv2.cvtColor(analysis, cv2.COLOR_RGB2LAB).astype("float32")
    band = max(4, int(min(aw, ah) * 0.055))
    border = np.concatenate((
        lab[:band, :, :].reshape(-1, 3),
        lab[-band:, :, :].reshape(-1, 3),
        lab[:, :band, :].reshape(-1, 3),
        lab[:, -band:, :].reshape(-1, 3),
    ), axis=0)
    background = np.median(border, axis=0)
    distance = np.sqrt(np.sum((lab - background) ** 2, axis=2))
    border_distance = np.sqrt(np.sum((border - background) ** 2, axis=1))
    threshold = min(105.0, max(24.0, float(np.percentile(border_distance, 85)) + 10.0))
    mask = (distance > threshold).astype("uint8") * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (23, 23)), iterations=2)

    text_scaled = [float(value) * scale for value in text_box]
    contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total = float(aw * ah)
    candidates: list[dict[str, Any]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < max(180.0, total * 0.012):
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 35 or h < 35:
            continue
        component_box = [float(x), float(y), float(x + w), float(y + h)]
        text_containment = _box_containment(text_scaled, component_box)
        if text_containment < 0.35:
            continue
        bbox_area = (w * h) / total
        if bbox_area < 0.018 or bbox_area > 0.96:
            continue
        fill = area / float(max(1, w * h))
        if fill < 0.14:
            continue
        score = area * fill * (0.7 + text_containment)
        candidates.append({
            "box": component_box,
            "score": score,
            "area": area,
            "fill": fill,
            "bboxArea": bbox_area,
            "textContainment": text_containment,
            "threshold": threshold,
        })

    if not candidates:
        return {"ok": False, "reason": "no background component around text"}

    best = max(candidates, key=lambda item: item["score"])
    inv = 1.0 / scale
    scaled_box = best["box"]
    box = _clip_box([value * inv for value in scaled_box], original_width, original_height)
    return {
        "ok": True,
        "box": list(box),
        "bboxArea": round(_box_area(box) / float(original_width * original_height), 4),
        "area": int(round(float(best["area"]) / float(scale * scale))),
        "fill": round(float(best["fill"]), 4),
        "score": round(float(best["score"]), 4),
        "textContainment": round(float(best["textContainment"]), 4),
        "threshold": round(float(best["threshold"]), 4),
    }


def _median_box_height(boxes: Any) -> float:
    """Median height of a list of ``[left, top, right, bottom]`` boxes.

    The detected text-line height is a natural, scale-invariant unit for document
    margins: a sheet's margin scales with its type size, not with the overall size of
    the text block, so padding by a fixed multiple of this is repeatable across
    resolutions and document formats.
    """
    heights = sorted(max(0.0, float(box[3]) - float(box[1])) for box in boxes)
    if not heights:
        return 0.0
    mid = len(heights) // 2
    if len(heights) % 2:
        return heights[mid]
    return (heights[mid - 1] + heights[mid]) / 2.0

