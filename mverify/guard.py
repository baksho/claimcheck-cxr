"""Input guard: is this image a frontal chest radiograph the specialists can be trusted on?

ChestAgentBench figures come from Eurorad cases and may include CT, lateral views or other
modalities. TorchXRayVision classifiers will happily score a CT slice, so the verifier must
refuse to judge anything that is not a frontal CXR.

Two independent signals, both must pass:
  1. TorchXRayVision chest-X-ray autoencoder (ResNetAE "101-elastic") reconstruction error.
     Low on radiographs, high on CT / non-CXR images. Does NOT reject lateral views.
  2. Anatomy plausibility from the ChestX-Det segmenter: two lungs of plausible size,
     patient-left lung on the image right, and a segmented heart. Rejects laterals.

Thresholds were set on 9 frontal CXRs vs 4 CT slices and 3 lateral views (see
tests/test_guard.py); they are sanity thresholds, not calibrated. On the benchmark the guard's
pass rate is reported and should be spot-checked.
"""
from __future__ import annotations

import functools
import os
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torchxrayvision as xrv

from .specialists import load_xray, _resize, analyse, DEVICE


@dataclass(frozen=True)
class GuardThresholds:
    max_ae_err: float = 0.09      # frontal CXRs <= 0.068, CT >= 0.118 on the reference set
    min_lung_area: float = 0.08   # each lung, fraction of the 512x512 crop
    min_heart_area: float = 0.04  # laterals: heart not segmented (0.000)
    left_lung_min_x: float = 0.55  # patient-left lung centroid must be on the image right
    right_lung_max_x: float = 0.45


@functools.lru_cache(maxsize=1)
def _ae():
    return xrv.autoencoders.ResNetAE(weights="101-elastic").eval().to(DEVICE)


@dataclass
class GuardResult:
    ok: bool
    reasons: list
    ae_err: float
    lung_area_left: float
    lung_area_right: float
    heart_area: float

    def to_dict(self):
        return asdict(self)


@functools.lru_cache(maxsize=512)
def _check_cached(path: str, mtime: float, T: GuardThresholds) -> GuardResult:
    try:
        img = load_xray(path)
    except (OSError, ValueError, SyntaxError) as e:   # unreadable or not an image; model errors still raise
        return GuardResult(False, [f"unreadable image ({type(e).__name__}: {str(e)[:120]})"],
                           float("nan"), float("nan"), float("nan"), float("nan"))
    x = _resize(img, 224)
    with torch.no_grad():
        rec = _ae()(x.to(DEVICE))["out"].cpu()
    ae_err = float(((rec - x) / 1024).abs().mean())
    a = analyse(path)
    L, R, H = a.masks["Left Lung"], a.masks["Right Lung"], a.masks["Heart"]

    def cx(m):
        xs = np.nonzero(m)[1]
        return xs.mean() / m.shape[1] if len(xs) else float("nan")

    reasons = []
    if ae_err > T.max_ae_err:
        reasons.append(f"does not look like a radiograph (autoencoder error {ae_err:.3f})")
    if L.mean() < T.min_lung_area or R.mean() < T.min_lung_area:
        reasons.append(f"two lungs not found (areas {L.mean():.2f}/{R.mean():.2f})")
    elif not (cx(L) > T.left_lung_min_x and cx(R) < T.right_lung_max_x):
        reasons.append("lungs not side by side in frontal orientation")
    if H.mean() < T.min_heart_area:
        reasons.append(f"heart not segmented (likely lateral view or non-chest image)")
    return GuardResult(not reasons, reasons, round(ae_err, 4), round(float(L.mean()), 3),
                       round(float(R.mean()), 3), round(float(H.mean()), 3))


def check(path: str, T: GuardThresholds | None = None) -> GuardResult:
    return _check_cached(path, os.path.getmtime(path), T or GuardThresholds())
