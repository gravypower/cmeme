"""Check the Rust port against the Python implementation, step by step.

Uses synthetic images only. Needs the core models. Run from face_api_rs:

    ../face_api/.venv/Scripts/python tools/compare.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent / "face_api"))

import detection  # noqa: E402
import geometry  # noqa: E402
import processors  # noqa: E402
import registry  # noqa: E402

rng = np.random.default_rng(7)
failed = False


def report(name, ours, theirs, worst, mean):
    """Compare arrays; `worst` and `mean` are the largest allowed differences."""
    global failed
    if ours.shape != theirs.shape:
        failed = True
        return print(f"FAIL {name:16} shape {ours.shape} != {theirs.shape}")
    if not ours.size:
        return print(f"ok   {name:16} nothing found by either")
    diff = np.abs(ours.astype(np.float64) - theirs)
    ok = diff.max() <= worst and diff.mean() <= mean
    failed |= not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name:16} max {diff.max():.4g}  mean {diff.mean():.4g}")


def texture(h, w):
    """Smooth random colours: detail at several scales, like a photo."""
    out = np.zeros((h, w, 3), np.float32)
    for cells, weight in ((4, 0.6), (16, 0.3), (64, 0.1)):
        noise = rng.random((cells, cells, 3)).astype(np.float32)
        out += weight * cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    return (out.clip(0, 1) * 255).astype(np.uint8)


def drawing(size):
    """A randomised cartoon face on a plain background."""
    img = np.full((size, size, 3), rng.integers(120, 250, 3).tolist(), np.uint8)
    c, r = size // 2 + int(rng.integers(-20, 20)), size * float(rng.uniform(0.2, 0.3))

    def oval(x, y, rx, ry, color, start=0, end=360):
        cv2.ellipse(img, (int(c + x * r), int(c + y * r)), (int(rx * r), int(ry * r)), 0, start, end, color, -1, cv2.LINE_AA)

    hair = rng.integers(20, 130, 3).tolist()
    skin = (190, 215, 250)
    oval(0, -0.15, 1.15, 1.2, hair)
    oval(0, 0.1, 0.9, 1.0, skin)
    oval(0, -0.5, 1.0, 0.45, hair, 180, 360)
    for side in (-1, 1):
        oval(0.42 * side, 0.12, 0.24, 0.27, (255, 255, 255))
        oval(0.42 * side, 0.14, 0.17, 0.24, rng.integers(20, 110, 3).tolist())
        oval(0.42 * side, 0.14, 0.09, 0.14, (10, 10, 10))
        oval(0.38 * side, 0.04, 0.05, 0.06, (255, 255, 255))
        oval(0.42 * side, -0.22, 0.24, 0.04, (40, 40, 60))
    oval(0, 0.45, 0.05, 0.07, (140, 165, 215))
    oval(0, 0.72, 0.22, 0.06, (90, 90, 190))
    return cv2.GaussianBlur(img, (0, 0), 1.0)


def main():
    frame = texture(480, 640)
    kps = (geometry.TEMPLATES["arcface_128"] * 170 + (210, 120)).astype(np.float32)
    kps += rng.normal(0, 4, kps.shape).astype(np.float32)
    box = np.array([50, 60, 230, 300], np.float32)
    embedding = rng.normal(size=512).astype(np.float32)
    drawings = [drawing(int(rng.integers(220, 480))) for _ in range(30)]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        names = [f"drawing{i}.png" for i in range(len(drawings))]
        for name, img in zip(["frame.png", *names], [frame, *drawings]):
            cv2.imwrite(str(tmp / name), img)
        (tmp / "case.json").write_text(json.dumps({
            "kps": kps.tolist(), "box": box.tolist(), "embedding": embedding.tolist(), "drawings": names}))
        subprocess.run(["cargo", "run", "-q", "--example", "parity", str(tmp), str(registry.MODELS_DIR)],
                       cwd=ROOT, check=True)

        def png(name):
            return cv2.imread(str(tmp / name))

        def floats(name, size):
            return np.fromfile(tmp / name, "<f4").reshape(size, size)

        real = detection.Face(bbox=box, kps=kps, embedding=embedding)
        # OpenCV's 8-bit resize truncates, so about one value in nine is off by one.
        report("resize down", png("rs_resize_down.png"), cv2.resize(frame, (333, 210)), 1, 0.15)
        report("resize up", png("rs_resize_up.png"), cv2.resize(frame, (1000, 777)), 1, 0.15)
        report("face crop", png("rs_warp.png"), geometry.warp_face(frame, kps, "ffhq_512", 512)[0], 2, 0.3)
        report("box mask", floats("rs_box_mask.f32", 256), geometry.box_mask(256), 1e-4, 1e-5)
        report("ellipse mask", floats("rs_ellipse_mask.f32", 512),
               geometry.ellipse_mask(512, geometry.FFHQ_FACE_RECT), 0.025, 3e-3)
        manual = detection.Face(bbox=box, kind="manual")
        report("pasted face", png("rs_paste_face.png"), processors.paste_face(frame, manual, frame, real), 5, 0.3)
        report("swapped face", png("rs_swap.png"),
               processors.Swapper("inswapper_128").swap(frame, frame, real, real), 6, 0.3)

        found = json.loads((tmp / "rs_found.json").read_text())
        counts = {"cartoon": 0, "real": 0}
        for i, (img, rust) in enumerate(zip(drawings, found)):
            cartoon = [[*f.bbox[:2], *(f.bbox[2:] - f.bbox[:2])] for f in detection.detect_cartoon_faces(img)]
            by_place = sorted(rust["cartoon"], key=lambda f: (2 * f[0] + f[2], f[1]))
            counts["cartoon"] += len(cartoon)
            report(f"cartoon {i}", np.array(by_place, float).reshape(-1, 4), np.array(cartoon, float).reshape(-1, 4), 0, 0)
            faces = detection.detect_real_faces(img)
            counts["real"] += len(faces)
            report(f"real box {i}", np.array([f["box"] for f in rust["real"]], float).reshape(-1, 4),
                   np.array([f.bbox for f in faces], float).reshape(-1, 4), 1, 1)
            for ours, theirs in zip(rust["real"], faces):
                a = np.array(ours["embedding"])
                similarity = float(a @ theirs.embedding / np.linalg.norm(a) / np.linalg.norm(theirs.embedding))
                report(f"identity {i}", np.array([similarity]), np.ones(1), 0.01, 0.01)
        print("faces compared:", counts)
    sys.exit(failed)


if __name__ == "__main__":
    np.seterr(all="ignore")
    import warnings
    warnings.simplefilter("ignore")
    main()
