import io
import struct
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from starlette.formparsers import MultiPartParser

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import label  # noqa: E402
import main  # noqa: E402
import pipeline  # noqa: E402
import registry  # noqa: E402
from geometry import TEMPLATES  # noqa: E402

# Not used as a context manager, so startup (model loading) does not run.
client = TestClient(main.app)


def _guard():
    """The live middleware instance, once a request has built the stack."""
    client.get("/health")
    layer = main.app.middleware_stack
    while not isinstance(layer, main.UploadGuard):
        layer = layer.app
    return layer


def test_oversized_image_is_rejected_before_decoding(monkeypatch):
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    monkeypatch.setattr(pipeline.cv2, "imdecode", lambda *a: pytest.fail("decoded an oversized image"))
    for side in (7000, 30000):                              # over our limit; over Pillow's too
        ihdr = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", b"") + chunk(b"IEND", b"")
        with pytest.raises(ValueError, match="too large"):
            pipeline.decode_image(png)


@pytest.mark.parametrize("ext", [".jpg", ".png", ".webp"])
def test_supported_formats_still_decode(ext):
    _, buf = cv2.imencode(ext, np.full((40, 60, 3), 90, np.uint8))
    assert pipeline.decode_image(buf.tobytes()).shape == (40, 60, 3)


def test_uploads_stay_in_memory(monkeypatch):
    rolled = []

    def detect(data, purpose):
        return []

    original = main._read

    def read(upload, name):
        rolled.append(upload.file._rolled)
        return original(upload, name)

    monkeypatch.setattr(main, "_read", read)
    monkeypatch.setattr(main.pipeline, "detect", detect)
    big = b"x" * (15 * 1024 * 1024)
    res = client.post("/detect_faces", files={"meme_file": ("a.png", big, "image/png")})
    assert res.status_code == 200 and rolled == [False]
    assert MultiPartParser.spool_max_size > max(size for size, _ in main.UPLOAD_LIMITS.values())


def test_body_limit_with_and_without_content_length():
    size = main.UPLOAD_LIMITS["/detect_faces"][0] + 1
    files = {"meme_file": ("a.png", b"x" * size, "image/png")}
    assert client.post("/detect_faces", files=files).status_code == 413

    def chunks():
        yield (b'--b\r\nContent-Disposition: form-data; name="meme_file"; filename="a.png"\r\n'
               b"Content-Type: image/png\r\n\r\n")
        for _ in range(size // (1 << 20) + 1):
            yield b"x" * (1 << 20)
        yield b"\r\n--b--\r\n"

    res = client.post("/detect_faces", content=chunks(),
                      headers={"Content-Type": "multipart/form-data; boundary=b"})
    assert res.status_code == 413
    assert _guard().active["/detect_faces"] == 0            # slots are released


def test_busy_server_refuses_more_uploads(monkeypatch):
    monkeypatch.setitem(_guard().active, "/detect_faces", main.UPLOAD_LIMITS["/detect_faces"][1])
    res = client.post("/detect_faces", files={"meme_file": ("a.png", b"x", "image/png")})
    assert res.status_code == 503 and res.headers["retry-after"]


@pytest.mark.parametrize("shape", [(20, 30, 3), (300, 500, 3), (3000, 2000, 3)])
def test_label_is_visible_and_in_metadata(shape):
    img = np.full(shape, 128, np.uint8)
    out = label.add_badge(img)
    assert out.shape == shape and (img == 128).all()
    changed = np.argwhere((out != img).any(axis=2))
    # White text was drawn; on a tiny image anti-aliasing keeps it below full white.
    assert len(changed) and out.max() > (200 if min(shape[:2]) >= 300 else 150)
    assert (out[:shape[0] // 4] == 128).all()               # only the bottom is touched

    png = label.add_metadata(pipeline.encode_image(out))
    with Image.open(io.BytesIO(png)) as parsed:
        parsed.load()
        assert "compositeWithTrainedAlgorithmicMedia" in parsed.info["XML:com.adobe.xmp"]
    assert np.array_equal(pipeline.decode_image(png), out)


def test_core_mode_blocks_optional_downloads(monkeypatch):
    monkeypatch.setattr(registry, "ALLOW_DOWNLOAD", False)
    monkeypatch.setattr(type(registry.CATALOG["codeformer"]), "installed", False)
    assert client.post("/models/codeformer/download").status_code == 403


def test_swap_result_is_labelled(monkeypatch):
    """Full pipeline with synthetic images: a hand-drawn box and a stubbed detector."""
    monkeypatch.setattr(registry, "model_path", lambda *a: Path("unused"))
    source = pipeline.Face(bbox=np.array([20, 20, 180, 180], np.float32), kind="real",
                           kps=(TEMPLATES["arcface_128"] * 200).astype(np.float32))
    monkeypatch.setattr(pipeline, "detect_real_faces", lambda img: [source])
    monkeypatch.setattr(pipeline, "detect_meme_faces", lambda img: [])
    meme = pipeline.encode_image(np.full((300, 400, 3), 60, np.uint8))
    photo = pipeline.encode_image(np.full((200, 200, 3), 200, np.uint8))

    res = client.post("/swap", data={"manual_faces": "[[50, 50, 150, 170]]"},
                      files=[("meme_file", ("m.png", meme, "image/png")),
                             ("face_file", ("f.png", photo, "image/png"))])
    assert res.status_code == 200, res.text
    assert b"compositeWithTrainedAlgorithmicMedia" in res.content
    out = pipeline.decode_image(res.content)
    assert out[110, 100].min() > 150                        # the face was pasted
    assert out[-3, -3].max() < 60                           # the badge is there
