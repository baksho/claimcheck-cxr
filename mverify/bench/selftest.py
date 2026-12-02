"""Quick checks before any long run (about 1-3 minutes on a T4).

  python -m mverify.bench.selftest specialists --data-dir DATA --split-file SPLIT [--n 4]
      Runs the verifier's models (guard + classifiers + segmenter) on a few benchmark images on
      the default device (GPU if present) and again on CPU in a subprocess, and checks that the
      scores agree. Prints seconds per image on each device.

  python -m mverify.bench.selftest medrax-tools --medrax-dir M --data-dir DATA --split-file SPLIT
      Loads MedRAX's tools as the benchmark run does and calls each one on one image. MedRAX's
      tools return errors inside their output instead of raising, so the output is inspected.

Exit code is non-zero on any failure.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

from .common import load_metadata, rows_in_split, image_paths


def _images(data_dir, split_file, n):
    rows = rows_in_split(load_metadata(data_dir), json.load(open(split_file)), "test")
    out = []
    for r in rows:
        for p in image_paths(r, data_dir):
            if p not in out and os.path.exists(p):
                out.append(p)
        if len(out) >= n:
            break
    if not out:
        raise SystemExit("no benchmark images found: is the dataset unpacked?")
    return out[:n]


def _measure(paths):
    """Guard + analysis for each image -> JSON-able summary, and seconds per image."""
    from ..guard import check
    from ..specialists import analyse, DEVICE
    res, t0 = {}, None
    for i, p in enumerate(paths):
        if i == 1:
            t0 = time.time()          # first image includes model loading
        g, a = check(p), analyse(p)
        res[p] = {"guard_ok": g.ok, "ae_err": g.ae_err, "ctr": a.ctr,
                  "scores": {k: v.mean for k, v in a.scores.items()}}
    spi = (time.time() - t0) / (len(paths) - 1) if len(paths) > 1 else float("nan")
    return {"device": str(DEVICE), "sec_per_image": spi, "res": res}


def specialists(a):
    paths = _images(a.data_dir, a.split_file, a.n)
    if a.worker:
        print(json.dumps(_measure(paths)))
        return
    dflt = _measure(paths)
    env = dict(os.environ, MVERIFY_DEVICE="cpu")
    cmd = [sys.executable, "-m", "mverify.bench.selftest", "specialists", "--worker",
           "--data-dir", a.data_dir, "--split-file", a.split_file, "--n", str(a.n)]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if out.returncode:
        print(out.stderr[-3000:])
        raise SystemExit("CPU reference run failed")
    cpu = json.loads(out.stdout.strip().splitlines()[-1])
    worst, bad = 0.0, []
    for p, r in dflt["res"].items():
        c = cpu["res"][p]
        if r["guard_ok"] != c["guard_ok"]:
            bad.append(f"guard differs on {os.path.basename(p)}")
        diffs = [abs(r["scores"][k] - c["scores"][k]) for k in r["scores"]
                 if r["scores"][k] == r["scores"][k] and c["scores"][k] == c["scores"][k]]
        diffs.append(abs(r["ae_err"] - c["ae_err"]))
        if r["ctr"] == r["ctr"] and c["ctr"] == c["ctr"]:
            diffs.append(abs(r["ctr"] - c["ctr"]))
        worst = max(worst, max(diffs))
    print(f"default device: {dflt['device']}  {dflt['sec_per_image']:.2f} s/image | "
          f"cpu: {cpu['sec_per_image']:.2f} s/image | {len(paths)} images, "
          f"guard pass {sum(r['guard_ok'] for r in dflt['res'].values())}/{len(paths)}, "
          f"max score difference {worst:.4f}")
    if dflt["device"] == "cpu":
        print("WARNING: no GPU visible; the verifier will run on CPU (slow)")
    if bad or worst > 0.02:     # GPU vs CPU float differences are ~1e-4; 0.02 means something is wrong
        raise SystemExit("GPU and CPU results disagree: " + "; ".join(bad or [f"max diff {worst:.4f}"]))
    print("specialists OK")


def medrax_tools(a):
    from .run import DEFAULT_TOOLS
    sys.path.insert(0, os.path.abspath(a.medrax_dir))
    cwd = os.getcwd()
    os.chdir(a.medrax_dir)
    from main import build_tools
    os.chdir(cwd)
    tools = a.tools.split(",") if a.tools else DEFAULT_TOOLS
    t0 = time.time()
    built = build_tools(tools, model_dir=a.model_dir or os.path.expanduser("~/.cache/huggingface/hub"),
                        temp_dir="/tmp/medrax_tmp", device=a.device)
    print(f"built {list(built)} on {a.device} in {time.time() - t0:.0f}s")
    from .prepare_images import medrax_problem
    img = next((p for p in _images(a.data_dir, a.split_file, 20) if medrax_problem(p) is None), None)
    if img is None:
        raise SystemExit("none of the first 20 test images is readable by MedRAX's tools: run prepare_images first")
    failed = []
    for name, tool in built.items():
        t0 = time.time()
        try:
            out = tool.invoke({"image_path": img})
        except Exception as e:  # noqa: BLE001
            out = {"error": f"{type(e).__name__}: {e}"}
        parts = out if isinstance(out, (tuple, list)) else [out]
        err = next((p["error"] for p in parts if isinstance(p, dict) and p.get("error")), None)
        text = json.dumps(parts[0], default=str)[:300]
        print(f"{name}: {'FAILED ' + str(err)[:500] if err else 'ok'} ({time.time() - t0:.1f}s)  {'' if err else text}")
        if err:
            failed.append(name)
    if failed:
        raise SystemExit(f"MedRAX tools failed: {failed}")
    print("MedRAX tools OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["specialists", "medrax-tools"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--medrax-dir")
    ap.add_argument("--tools", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model-dir")
    a = ap.parse_args()
    specialists(a) if a.what == "specialists" else medrax_tools(a)


if __name__ == "__main__":
    main()
