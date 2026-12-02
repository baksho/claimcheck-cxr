"""Make every ChestAgentBench image readable by MedRAX's tools, so A, B and C see the same pixels.

MedRAX's classifier and segmentation tools read images with skimage.io.imread and expect one
8-bit 2-D (grey) or 3-D (RGB/RGBA) array. Current imageio returns every frame of a multi-frame
GIF/TIFF (a 4-D array), and 16-bit files exceed the 0-255 range MedRAX normalises with; both make
the tools fail. (Older imageio returned only the first frame, so this is a library-version
effect, not part of MedRAX's design.)

For each such file this writes `<file>.frame0.png` (first frame; 8-bit; 16-bit/float scaled
min-max to grey) and points metadata.jsonl at it. The original metadata is kept as
metadata.orig.jsonl and every rerun starts from it, so the step is idempotent. A manifest lists
what was converted and why. Files that Pillow cannot open at all are left alone and reported.

  python -m mverify.bench.prepare_images --data-dir DATA [--manifest out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import warnings

import numpy as np

from .common import image_paths

warnings.filterwarnings("ignore")


def medrax_problem(path: str) -> str | None:
    """None if MedRAX's tools can read the file as-is, else the reason."""
    import skimage.io
    from PIL import Image
    try:
        with Image.open(path) as im:
            if im.mode in ("CMYK", "YCbCr", "LAB", "HSV"):   # MedRAX takes channel 0: cyan/luma-less, wrong
                return f"colour mode {im.mode}"
    except Exception:  # noqa: BLE001 - let skimage report it below
        pass
    try:
        a = skimage.io.imread(path)
    except Exception as e:  # noqa: BLE001
        return f"skimage cannot read it ({type(e).__name__})"
    if not (a.ndim == 2 or (a.ndim == 3 and a.shape[2] in (3, 4))):
        return f"array shape {a.shape} (multi-frame or unusual layout)"
    if a.size and float(a.max()) > 255:
        return f"pixel values up to {float(a.max()):.0f} (more than 8 bits)"
    if a.dtype == bool:
        return "1-bit image"
    if a.dtype.kind == "f":
        return f"floating-point pixels (max {float(a.max()):.3g}); MedRAX assumes 0-255"
    return None


def first_frame_8bit(path: str, out: str) -> None:
    from PIL import Image
    with Image.open(path) as im:
        im.seek(0)
        if im.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
            a = np.asarray(im, dtype=np.float64)
            a = a[:, :, 0] if a.ndim == 3 else a
            lo, hi = float(a.min()), float(a.max())
            img = Image.fromarray(((a - lo) / (hi - lo) * 255 if hi > lo else a * 0).astype(np.uint8), "L")
        elif im.mode in ("L", "RGB"):
            img = im.copy()
        elif im.mode in ("LA",):
            img = im.convert("L")
        else:
            img = im.convert("RGB")
        img.save(out, "PNG")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--manifest", help="where to write the list of converted files (default: DATA/prepared_images.json)")
    a = ap.parse_args()
    meta, orig = os.path.join(a.data_dir, "metadata.jsonl"), os.path.join(a.data_dir, "metadata.orig.jsonl")
    if not os.path.exists(orig):
        shutil.copy(meta, orig)
    with open(orig, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    paths = sorted({p for r in rows for p in image_paths(r, a.data_dir)})
    from tqdm import tqdm
    converted, unreadable, new_rel = [], [], {}
    for p in tqdm(paths, desc="images", mininterval=10):
        why = medrax_problem(p)
        if why is None:
            continue
        out = p + ".frame0.png"
        try:
            if not os.path.exists(out):
                first_frame_8bit(p, out)
            assert medrax_problem(out) is None, f"converted copy still unreadable: {medrax_problem(out)}"
        except Exception as e:  # noqa: BLE001
            unreadable.append({"file": os.path.relpath(p, a.data_dir), "reason": why,
                               "conversion_error": f"{type(e).__name__}: {e}"})
            continue
        new_rel[p] = out
        converted.append({"file": os.path.relpath(p, a.data_dir), "to": os.path.relpath(out, a.data_dir), "reason": why})

    def fix(row):
        imgs = row.get("images")
        if not imgs:
            return row
        lst = [imgs] if isinstance(imgs, str) else list(imgs)
        absp = image_paths({"images": lst}, a.data_dir)
        lst = [os.path.relpath(new_rel[q], a.data_dir) if q in new_rel and not os.path.isabs(p0) else new_rel.get(q, p0)
               for p0, q in zip(lst, absp)]
        return {**row, "images": lst[0] if isinstance(imgs, str) else lst}

    tmp = meta + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(fix(r), ensure_ascii=False) + "\n")
    os.replace(tmp, meta)
    man = {"n_images": len(paths), "converted": converted, "unreadable": unreadable}
    mpath = a.manifest or os.path.join(a.data_dir, "prepared_images.json")
    os.makedirs(os.path.dirname(os.path.abspath(mpath)), exist_ok=True)
    with open(mpath, "w") as f:
        json.dump(man, f, indent=1)
    print(f"{len(paths)} images: {len(converted)} converted to first-frame 8-bit PNG, "
          f"{len(unreadable)} unreadable (left as is; those questions run without usable pixels)")
    for c in converted[:10]:
        print("  converted", c["file"], "-", c["reason"])
    for u in unreadable[:10]:
        print("  UNREADABLE", u["file"], "-", u["reason"], "-", u["conversion_error"])


if __name__ == "__main__":
    main()
