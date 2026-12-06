"""Export the final video with the five synchronized recorded cameras around it."""

import argparse
from pathlib import Path
from fractions import Fraction
import tempfile
import av
import cv2
import numpy as np

cv2.setNumThreads(1)
# (id, label, x, y, width, height), full frame visible in each box.
cameras = [
    (0, "Front", 760, 0, 400, 242),
    (1, "Front left", 8, 207, 424, 282),
    (2, "Front right", 1488, 207, 424, 282),
    (3, "Side left", 8, 628, 424, 282),
    (4, "Side right", 1488, 628, 424, 282),
]


def tile(canvas, img, label, x, y, w, h):
    scale = min(w / img.shape[1], (h - 32) / img.shape[0])
    nw, nh = round(img.shape[1] * scale), round(img.shape[0] * scale)
    left = x + (w - nw) // 2
    top = y + (h - 32 - nh) // 2
    patch = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas[top : top + nh, left : left + nw] = patch
    caption(canvas, label, x + w // 2, y + h - 8, 0.65)
    return (left, top, nw, nh), signature(patch)


def caption(canvas, msg, cx, baseline, scale):
    tw = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
    cv2.putText(
        canvas,
        msg,
        (cx - tw // 2, baseline),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (233, 235, 238),
        1,
        cv2.LINE_AA,
    )


def signature(img):
    return cv2.resize(img, (32, 24), interpolation=cv2.INTER_AREA).astype(float)


def publish(root, scene, climb):
    target = root / "synchronized-novel-and-five-cameras.mp4"
    checks = []
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        partial = Path(tmp) / target.name
        with (
            av.open(str(root / "video.mp4")) as inp,
            av.open(str(partial), "w", options={"movflags": "+faststart"}) as out,
        ):
            dst = out.add_stream("libx264", rate=10)
            dst.width = 1920
            dst.height = 1080
            dst.pix_fmt = "yuv420p"
            dst.options = {"crf": "17", "preset": "veryfast", "threads": "2"}
            for i, f in enumerate(inp.decode(video=0)):
                assert f.pts * f.time_base == Fraction(i, 10)
                canvas = np.full((1080, 1920, 3), (22, 20, 18), np.uint8)
                frame = f.to_ndarray(format="bgr24")
                assert frame.shape == (576, 1024, 3)
                canvas[252:828, 448:1472] = frame
                caption(
                    canvas,
                    "Recorded lead-in" if i < climb else "Generated drone view",
                    960,
                    862,
                    0.87,
                )
                caption(
                    canvas,
                    f"Waymo {scene.name}   |   Frame {i:03d}   |   {i/10:.1f} s",
                    960,
                    972,
                    0.68,
                )
                row = [((448, 252, 1024, 576), signature(frame))]
                for cid, label, x, y, w, h in cameras:
                    p = scene / "images" / f"{i:06d}_{cid}.png"
                    img = cv2.imread(str(p), cv2.IMREAD_REDUCED_COLOR_2)
                    if img is None:
                        raise ValueError(str(p))
                    row.append(tile(canvas, img, label, x, y, w, h))
                checks.append(row)
                v = av.VideoFrame.from_ndarray(canvas, format="bgr24")
                v.pts = i
                v.time_base = Fraction(1, 10)
                for pkt in dst.encode(v):
                    out.mux(pkt)
            for pkt in dst.encode():
                out.mux(pkt)
        assert checks
        with av.open(str(partial)) as test:
            s = test.streams.video[0]
            assert s.duration * s.time_base == Fraction(len(checks), 10)
            count = 0
            peak = 0
            for i, f in enumerate(test.decode(s)):
                assert f.pts * f.time_base == Fraction(i, 10)
                img = f.to_ndarray(format="bgr24")
                for (x, y, w, h), ref in checks[i]:
                    err = np.abs(signature(img[y : y + h, x : x + w]) - ref).mean()
                    peak = max(peak, err)
                    assert err < 5, (i, x, y, err)
                count += 1
            assert count == len(checks)
        partial.replace(target)
    print(target, count, peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--climb", type=int, default=0)
    args = parser.parse_args()
    publish(args.root, args.scene, args.climb)
