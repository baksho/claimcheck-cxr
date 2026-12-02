"""Data audit before spending GPU time: how many benchmark images pass the frontal-CXR guard,
and how many options the verifier can check at all.

  python -m mverify.bench.audit_data --data-dir DATA --split-file splits/cab_subset.json --split test
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

from .common import load_metadata, rows_in_split, image_paths, categories


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    from ..guard import check
    from ..mc import parse_question, option_claims, NEGATED_STEM
    from ..findings import VERIFIABLE

    rows = rows_in_split(load_metadata(a.data_dir), json.load(open(a.split_file)), a.split)
    if a.limit:
        rows = rows[:a.limit]
    imgs = sorted({p for r in rows for p in image_paths(r, a.data_dir)})
    from tqdm import tqdm
    from PIL import Image

    def describe(p):   # file format census: what the loaders have to cope with
        try:
            with Image.open(p) as im:
                return f"{im.format}/{im.mode}" + ("/multi-frame" if getattr(im, "n_frames", 1) > 1 else ""), max(im.size)
        except Exception as e:  # noqa: BLE001
            return f"unreadable ({type(e).__name__})", 0
    desc = {p: describe(p) for p in imgs}
    formats = Counter(d[0] for d in desc.values())
    sides = sorted(d[1] for d in desc.values() if d[1])
    g = {p: check(p) for p in tqdm(imgs, desc='guard', mininterval=10)}
    reasons = Counter(x.split(" (")[0] for v in g.values() if not v.ok for x in v.reasons)
    q_any_frontal = sum(any(g[p].ok for p in image_paths(r, a.data_dir)) for r in rows)
    ans_checkable, by_cat = 0, defaultdict(lambda: [0, 0])
    hows = Counter()
    for r in rows:
        stem, opts = parse_question(r["question"])
        ok = False
        if not NEGATED_STEM.search(stem) and r["answer"] in opts:
            cl, how = option_claims(stem, opts[r["answer"]])
            hows[how] += 1
            ok = any(c.finding in VERIFIABLE for c in cl) and any(g[p].ok for p in image_paths(r, a.data_dir))
        else:
            hows["negated/unparsed"] += 1
        ans_checkable += ok
        for c in categories(r) or ["unknown"]:
            by_cat[c][0] += ok
            by_cat[c][1] += 1
    n_img_q = Counter(len(image_paths(r, a.data_dir)) for r in rows)
    res = {"n_questions": len(rows), "n_images": len(imgs),
           "image_formats": dict(formats.most_common()),
           "image_longest_side_px": {"median": sides[len(sides) // 2] if sides else None,
                                     "max": sides[-1] if sides else None,
                                     "share_over_1024": sum(x > 1024 for x in sides) / max(len(sides), 1)},
           "images_per_question": dict(sorted(n_img_q.items())),
           "images_pass_guard": sum(v.ok for v in g.values()) / max(len(imgs), 1),
           "guard_fail_reasons": dict(reasons.most_common()),
           "questions_with_frontal_image": q_any_frontal / max(len(rows), 1),
           "correct_option_checkable": ans_checkable / max(len(rows), 1),
           "claim_source": dict(hows),
           "checkable_by_category": {k: v[0] / v[1] for k, v in sorted(by_cat.items())}}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
