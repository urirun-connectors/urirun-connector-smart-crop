"""PaddleOCR and Tesseract text-box detection helpers extracted from core.py."""
from __future__ import annotations

from typing import Any

from ._box_utils import _median_box_height

_PADDLE_DETECTOR: dict[str, Any] = {}
_PADDLE_ORIENTER: dict[str, Any] = {}


def _get_paddle_detector(model_name: str = "PP-OCRv6_medium_det") -> Any:
    """Return a process-cached PaddleOCR text-detection engine.

    Construction loads a model (~2s) and is the expensive part, so the engine is
    memoised for the life of the process (the urirun host stays warm across calls and
    pays it once). ``enable_mkldnn`` is forced off: the oneDNN/PIR path crashes on this
    Paddle build (``ConvertPirAttribute2RuntimeAttribute``), so detection runs on the
    default CPU kernels. Only the detector is loaded -- no recognition/orientation
    models -- so it returns box geometry and is language-agnostic.
    """
    engine = _PADDLE_DETECTOR.get(model_name)
    if engine is None:
        from paddleocr import TextDetection

        engine = TextDetection(model_name=model_name, enable_mkldnn=False)
        _PADDLE_DETECTOR[model_name] = engine
    return engine


def _get_paddle_orienter(model_name: str = "PP-LCNet_x1_0_doc_ori") -> Any | None:
    """Return a process-cached PaddleOCR document-orientation classifier (or None).

    A trained 0/90/180/270 classifier — the only reliable orientation signal for receipts,
    where tesseract OSD fails ("too few characters") and the geometric row/col heuristic is
    backwards (a narrow receipt's blank side margins make ``colPeak`` dominate ``rowPeak`` at
    the *upright* angle, so ``rowPeak - colPeak`` rewards laying it on its side). Cached like
    the detector; ``enable_mkldnn`` off for the same oneDNN/PIR crash reason.
    """
    if model_name in _PADDLE_ORIENTER:
        return _PADDLE_ORIENTER[model_name]
    try:
        from paddleocr import DocImgOrientationClassification
        engine = DocImgOrientationClassification(model_name=model_name, enable_mkldnn=False)
    except Exception:  # noqa: BLE001 - paddle/model unavailable: fall back to geometry
        engine = None
    _PADDLE_ORIENTER[model_name] = engine
    return engine


def _paddle_document_angle(image, *, min_score: float = 0.55) -> dict[str, Any] | None:
    """Pick the PIL rotation (0/90/180/270) the orientation model judges upright.

    Tries each rotation and keeps the one the model labels ``'0'`` with the highest score
    (the model is confident about upright-vs-sideways but conflates 0/180 and 90/270, so a
    direct scan beats trusting a single prediction). Returns ``{angle, score}`` or ``None``
    when the classifier is unavailable or never confident enough — caller then falls back to
    the geometric heuristic.
    """
    classifier = _get_paddle_orienter()
    if classifier is None:
        return None
    try:
        import numpy as np
    except Exception:  # noqa: BLE001
        return None
    best: tuple[float, int] | None = None
    max_side = 800
    if max(image.size) > max_side:
        scale = max_side / float(max(image.size))
        eval_image = image.resize((max(1, int(image.size[0] * scale)), max(1, int(image.size[1] * scale))))
    else:
        eval_image = image
    for angle in (0, 90, 270, 180):  # 180 last: the model is weakest distinguishing it
        rotated = eval_image.rotate(angle, expand=True) if angle else eval_image
        try:
            result = classifier.predict(np.asarray(rotated.convert("RGB")))[0]
            label = str(result["label_names"][0])
            scores = result["scores"]
            score = float(scores[0][0] if getattr(scores, "ndim", 1) > 1 else scores[0])
        except Exception:  # noqa: BLE001 - any inference error: abandon paddle, use geometry
            return None
        if label == "0":
            if best is None or score > best[0]:
                best = (score, angle)
    if best and best[0] >= min_score:
        return {"angle": best[1], "score": round(best[0], 4)}
    return None


def _paddleocr_text_boxes(full: Any, *, min_lines: int = 3, ocr_max_side: int = 1000) -> dict[str, Any]:
    """Detect text-line boxes with PaddleOCR (PP-OCRv6 detection).

    A trained detector finds every text line across document types and languages and,
    unlike Tesseract, does not emit stray boxes on background texture -- so the union of
    its boxes is a clean, repeatable document-text extent that needs no percentile
    trimming (``clean: True``). Returns line-level boxes, so ``min_lines`` counts lines.
    Any failure (missing package/model, no network for first download, inference error)
    returns ``ok: False`` so the caller falls back to Tesseract then the geometric cascade.
    """
    try:
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "backend": "paddleocr", "reason": f"numpy unavailable: {exc}"}
    try:
        detector = _get_paddle_detector()
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "backend": "paddleocr", "reason": f"paddleocr unavailable: {exc}"}

    ow, oh = full.size
    scale = min(1.0, float(ocr_max_side) / max(ow, oh))
    analysis = full.resize((max(1, int(ow * scale)), max(1, int(oh * scale)))) if scale < 1.0 else full
    try:
        results = detector.predict(np.asarray(analysis.convert("RGB")))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "backend": "paddleocr", "reason": f"paddleocr failed: {exc}"}
    if not results:
        return {"ok": False, "backend": "paddleocr", "reason": "no detection result"}

    result0 = results[0]
    try:
        polys = result0["dt_polys"]
    except (TypeError, KeyError):
        polys = getattr(result0, "dt_polys", None)
    polys = polys if polys is not None else []

    inv = 1.0 / scale
    boxes: list[list[float]] = []
    for poly in polys:
        pts = np.asarray(poly, dtype="float32").reshape(-1, 2)
        if pts.shape[0] < 2:
            continue
        boxes.append([
            float(pts[:, 0].min()) * inv,
            float(pts[:, 1].min()) * inv,
            float(pts[:, 0].max()) * inv,
            float(pts[:, 1].max()) * inv,
        ])

    if len(boxes) < min_lines:
        return {"ok": False, "backend": "paddleocr", "reason": "too little detected text", "wordCount": len(boxes)}
    return {
        "ok": True,
        "backend": "paddleocr",
        "boxes": boxes,
        "wordCount": len(boxes),
        "lineHeight": _median_box_height(boxes),
        "clean": True,
    }


def _tesseract_text_boxes(full: Any, *, min_conf: float = 45.0, min_words: int = 6, ocr_max_side: int = 1600) -> dict[str, Any]:
    try:
        import pytesseract
        from pytesseract import Output
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "backend": "tesseract", "reason": f"tesseract unavailable: {exc}"}

    ow, oh = full.size
    scale = min(1.0, float(ocr_max_side) / max(ow, oh))
    analysis = full.resize((max(1, int(ow * scale)), max(1, int(oh * scale)))) if scale < 1.0 else full
    try:
        data = pytesseract.image_to_data(analysis, output_type=Output.DICT)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "backend": "tesseract", "reason": f"tesseract failed: {exc}"}

    boxes: list[tuple[float, float, float, float]] = []
    for i, conf in enumerate(data.get("conf", [])):
        try:
            confidence = float(conf)
        except (TypeError, ValueError):
            confidence = -1.0
        if confidence < min_conf or not str(data["text"][i] or "").strip():
            continue
        boxes.append((
            float(data["left"][i]),
            float(data["top"][i]),
            float(data["left"][i] + data["width"][i]),
            float(data["top"][i] + data["height"][i]),
        ))

    if len(boxes) < min_words:
        return {"ok": False, "backend": "tesseract", "reason": "too little confident text", "wordCount": len(boxes)}
    inv = 1.0 / scale
    full_boxes = [[value * inv for value in box] for box in boxes]
    return {
        "ok": True,
        "backend": "tesseract",
        "boxes": full_boxes,
        "wordCount": len(boxes),
        "lineHeight": _median_box_height(full_boxes),
        # Word-level boxes include occasional stray detections on background texture, so
        # the crop math still percentile-trims this backend's extent.
        "clean": False,
    }


def _detect_text_boxes(
    full: Any,
    *,
    backend: str = "auto",
    min_conf: float = 45.0,
    min_words: int = 6,
    ocr_max_side: int = 1600,
) -> dict[str, Any]:
    normalized = str(backend or "auto").strip().lower()
    if normalized in {"off", "none", "false", "disabled"}:
        return {"ok": False, "backend": normalized, "reason": "text boundary backend disabled"}
    if normalized in {"paddle", "paddleocr", "ppocr", "pp-ocr"}:
        return _paddleocr_text_boxes(full)
    if normalized == "tesseract":
        return _tesseract_text_boxes(full, min_conf=min_conf, min_words=min_words, ocr_max_side=ocr_max_side)
    if normalized in {"", "auto"}:
        # Fast path first: Tesseract (~0.5s) reads a clear receipt fine. Escalate to the
        # heavier but more robust trained PaddleOCR detector (~4s on CPU) ONLY when Tesseract
        # is uncertain (too few confident words: faint/low-contrast/non-Latin text), then
        # (via the caller) to the geometric cascade. This keeps the common case ~8x faster
        # while still recovering hard scans where the trained detector earns its cost.
        tesseract = _tesseract_text_boxes(full, min_conf=min_conf, min_words=min_words, ocr_max_side=ocr_max_side)
        if tesseract.get("ok"):
            return tesseract
        paddle = _paddleocr_text_boxes(full)
        if paddle.get("ok"):
            return paddle
        # Neither produced usable text; surface Tesseract's reason (the first attempt) so the
        # caller falls back to the geometric cascade.
        return tesseract
    return {
        "ok": False,
        "backend": normalized,
        "reason": f"unsupported text boundary backend: {normalized}",
        "supportedBackends": ["auto", "paddleocr", "tesseract", "off"],
    }
