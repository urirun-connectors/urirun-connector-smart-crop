"""Pixel brightness, BFS component analysis, and document orientation helpers extracted from core.py."""
from __future__ import annotations

import re
import subprocess
from typing import Any


def _build_brightness_mask(raw: bytes, width: int, height: int, threshold: int) -> bytearray:
    """Build a brightness mask: 255 where pixel is bright and near-achromatic, else 0."""
    mask = bytearray(width * height)
    out = 0
    for idx in range(0, len(raw), 3):
        r, g, b = raw[idx], raw[idx + 1], raw[idx + 2]
        hi = max(r, g, b)
        lo = min(r, g, b)
        lum = (299 * r + 587 * g + 114 * b) // 1000
        sat = hi - lo
        if lum >= threshold and sat <= 90:
            mask[out] = 255
        out += 1
    return mask


def _bfs_component(data: bytearray, start: int, width: int, height: int, seen: bytearray) -> tuple[int, int, int, int, int]:
    """BFS flood-fill from *start*; return (area, minx, maxx, miny, maxy)."""
    queue = [start]
    seen[start] = 1
    area = 0
    minx = width
    maxx = 0
    miny = height
    maxy = 0
    for cur in queue:
        area += 1
        y, x = divmod(cur, width)
        if x < minx:
            minx = x
        if x > maxx:
            maxx = x
        if y < miny:
            miny = y
        if y > maxy:
            maxy = y
        for nxt in (cur - 1, cur + 1, cur - width, cur + width):
            if nxt < 0 or nxt >= len(data) or seen[nxt] or not data[nxt]:
                continue
            ny, nx = divmod(nxt, width)
            if abs(nx - x) + abs(ny - y) != 1:
                continue
            seen[nxt] = 1
            queue.append(nxt)
    return area, minx, maxx, miny, maxy


def _component_passes_filter(bw: int, bh: int, aspect: float, bbox_area: float, touches_edge: bool) -> bool:
    """Return True when a brightness component is a plausible document candidate."""
    return not (touches_edge or bw < 35 or bh < 35 or not (0.18 <= aspect <= 6.5) or bbox_area < 0.02 or bbox_area > 0.82)


def _candidate_components(
    raw: bytes,
    width: int,
    height: int,
    threshold: int,
    *,
    min_component_area_ratio: float,
) -> list[dict[str, Any]]:
    from PIL import Image, ImageFilter

    raw_mask = _build_brightness_mask(raw, width, height, threshold)
    closed = Image.frombytes("L", (width, height), bytes(raw_mask)).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    data = bytearray(closed.tobytes())
    seen = bytearray(len(data))
    min_area = max(120, int(width * height * max(0.0001, min_component_area_ratio)))
    found: list[dict[str, Any]] = []

    for start, value in enumerate(data):
        if not value or seen[start]:
            continue
        area, minx, maxx, miny, maxy = _bfs_component(data, start, width, height, seen)
        if area < min_area:
            continue

        bw = maxx - minx + 1
        bh = maxy - miny + 1
        aspect = bw / float(bh)
        bbox_area = (bw * bh) / float(width * height)
        touches_edge = minx <= 2 or miny <= 2 or maxx >= width - 3 or maxy >= height - 3
        if not _component_passes_filter(bw, bh, aspect, bbox_area, touches_edge):
            continue

        fill = area / float(bw * bh)
        aspect_penalty = 0.22 if aspect > 3.2 else 0.55 if aspect > 2.6 else 1.0
        score = area * min(1.0, fill * 1.6) * aspect_penalty
        found.append({
            "threshold": threshold,
            "area": area,
            "fill": fill,
            "score": score,
            "left": minx,
            "top": miny,
            "right": maxx,
            "bottom": maxy,
            "width": bw,
            "height": bh,
            "aspect": aspect,
            "bboxArea": bbox_area,
        })
    return found


def _projection_peakiness(values: list[int]) -> float:
    total = sum(values)
    if total <= 0:
        return 0.0
    mean = total / float(len(values))
    variance = sum((value - mean) ** 2 for value in values) / float(len(values))
    return variance / float(total + 1)


def _line_orientation_score(image) -> dict[str, Any]:
    max_side = 420
    scale = min(1.0, max_side / max(image.size))
    sample = image.resize((max(1, int(image.size[0] * scale)), max(1, int(image.size[1] * scale)))) if scale < 1.0 else image
    gray = sample.convert("L")
    width, height = gray.size
    pixels = gray.tobytes()
    threshold = 170
    row_counts = [0] * height
    col_counts = [0] * width
    dark = 0
    for idx, value in enumerate(pixels):
        if value >= threshold:
            continue
        y, x = divmod(idx, width)
        row_counts[y] += 1
        col_counts[x] += 1
        dark += 1
    if dark < max(24, int(width * height * 0.003)):
        return {"score": 0.0, "darkFraction": dark / float(width * height), "rowPeak": 0.0, "colPeak": 0.0}
    row_peak = _projection_peakiness(row_counts)
    col_peak = _projection_peakiness(col_counts)
    return {
        "score": row_peak - col_peak,
        "darkFraction": dark / float(width * height),
        "rowPeak": row_peak,
        "colPeak": col_peak,
    }


def _tesseract_orientation_correction(image) -> dict[str, Any]:
    """Return Tesseract OSD's clockwise rotate hint, when it is available.

    Projection scoring is good at detecting whether text lines are horizontal, but
    it cannot distinguish 90 from 270 degrees. Tesseract OSD is slower and less
    reliable on sparse text, so it is used only as an optional correction signal.
    """
    try:
        import pytesseract

        osd = pytesseract.image_to_osd(image, config="--psm 0")
    except Exception as exc:  # noqa: BLE001 - OSD is best-effort only
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    rotate_match = re.search(r"^\s*Rotate:\s*(\d+)", osd, re.M)
    confidence_match = re.search(r"^\s*Orientation confidence:\s*([0-9.]+)", osd, re.M)
    script_match = re.search(r"^\s*Script:\s*(.+)", osd, re.M)
    script_confidence_match = re.search(r"^\s*Script confidence:\s*([0-9.]+)", osd, re.M)
    if not rotate_match:
        return {"ok": False, "error": "tesseract OSD did not report Rotate"}
    rotate = int(rotate_match.group(1)) % 360
    confidence = float(confidence_match.group(1)) if confidence_match else 0.0
    script_confidence = float(script_confidence_match.group(1)) if script_confidence_match else 0.0
    return {
        "ok": True,
        "rotate": rotate,
        "confidence": confidence,
        "script": script_match.group(1).strip() if script_match else "",
        "scriptConfidence": script_confidence,
    }


def _osd_preferred_pil_angle(osd: dict[str, Any]) -> int | None:
    if not osd.get("ok"):
        return None
    # Tesseract's Rotate is clockwise; PIL's positive rotate is counter-clockwise.
    rotate = int(osd.get("rotate") or 0) % 360
    confidence = float(osd.get("confidence") or 0.0)
    script_confidence = float(osd.get("scriptConfidence") or 0.0)
    if rotate not in {0, 90, 180, 270} or confidence < 0.45 or script_confidence < 0.25:
        return None
    return (360 - rotate) % 360


def _should_use_orientation_osd(image) -> bool:
    width, height = image.size
    shortest = max(1, min(width, height))
    aspect = max(width, height) / float(shortest)
    return aspect <= 1.35
