"""Marks results as AI-edited: a visible badge plus machine-readable metadata."""
from __future__ import annotations

import struct
import zlib

import cv2
import numpy as np

TEXT = "AI-edited"
_FONT = cv2.FONT_HERSHEY_SIMPLEX

# IPTC's standard term for a photo partly altered by a generative model.
_XMP = (
    '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
    '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    '<rdf:Description rdf:about="" xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"'
    ' Iptc4xmpExt:DigitalSourceType='
    '"http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia"/>'
    "</rdf:RDF></x:xmpmeta>"
)


def add_badge(img: np.ndarray) -> np.ndarray:
    """Draw the badge in the bottom-right corner, sized relative to the image."""
    h, w = img.shape[:2]
    (unit_w, unit_h), _ = cv2.getTextSize(TEXT, _FONT, 1.0, 1)
    text_h = max(10.0, min(h, w) * 0.03)
    # Never wider than 80% of the image, however small it is.
    scale = min(text_h / unit_h, 0.8 * w / unit_w)
    thickness = max(1, round(scale * 1.6))
    (text_w, text_h), baseline = cv2.getTextSize(TEXT, _FONT, scale, thickness)
    pad = max(2, text_h // 2)
    x1, y1 = max(0, w - text_w - 2 * pad), max(0, h - text_h - baseline - 2 * pad)

    out = img.copy()
    out[y1:, x1:] = (out[y1:, x1:] * 0.35).astype(np.uint8)
    cv2.putText(out, TEXT, (x1 + pad, y1 + pad + text_h), _FONT, scale,
                (255, 255, 255), thickness, cv2.LINE_AA)
    return out


def add_metadata(png: bytes) -> bytes:
    """Insert the XMP packet as an iTXt chunk straight after the PNG header."""
    body = b"iTXt" + b"XML:com.adobe.xmp" + b"\0" * 5 + _XMP.encode()
    chunk = struct.pack(">I", len(body) - 4) + body + struct.pack(">I", zlib.crc32(body))
    header_end = 8 + 25  # signature + IHDR
    return png[:header_end] + chunk + png[header_end:]
