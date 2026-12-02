"""Specialist tools. All are TorchXRayVision models (weights from the library's GitHub
releases), CPU-friendly.

* ClassifierEnsemble - 4 DenseNet-121 pathology classifiers trained on different data
  mixes (all / CheXpert / MIMIC-CXR / NIH), each run under light test-time augmentation.
  Scores are TorchXRayVision's operating-point-normalised outputs: 0.5 = that model's
  operating threshold. They are NOT calibrated probabilities.
* AnatomySegmenter - PSPNet trained on ChestX-Det (14 anatomical structures). Gives lung
  and heart masks and a cardiothoracic ratio (CTR).
* side_test - counterfactual laterality test: replace one lung (segmenter mask) with the
  mirror image of the other lung and see whether each classifier's score drops. A
  heuristic localiser, not a detector. (Grad-CAM was tried first and dropped: per-model
  maps were peaky and contradicted each other.)
* gradcam - kept only for the visual overlay in the demo.

Caveat: the four classifiers share some training data (the "all" model saw NIH,
CheXpert and MIMIC), so their agreement is not four independent opinions.
"""
from __future__ import annotations

import functools
import os
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchxrayvision as xrv

torch.set_num_threads(max(1, os.cpu_count() or 1))
# GPU when there is one (Colab); MVERIFY_DEVICE=cpu forces CPU. Models are small (~370 MB in total),
# so they fit next to a 7B backbone on a T4.
DEVICE = torch.device(os.getenv("MVERIFY_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))

ALL_WEIGHTS = (
    "densenet121-res224-all",       # also the model inside MedRAX's ChestXRayClassifierTool
    "densenet121-res224-chex",
    "densenet121-res224-mimic_ch",
    "densenet121-res224-nih",
)
AGENT_TOOL_WEIGHTS = "densenet121-res224-all"
# Active ensemble. Use set_ensemble(independent=True) to drop the model the agent itself uses,
# so the verifier is not partly re-asking the agent's own tool.
CLASSIFIER_WEIGHTS = list(ALL_WEIGHTS)


def set_ensemble(independent: bool = False):
    global CLASSIFIER_WEIGHTS
    CLASSIFIER_WEIGHTS[:] = [w for w in ALL_WEIGHTS if not (independent and w == AGENT_TOOL_WEIGHTS)]
    _analyse_cached.cache_clear()
# patient side. PSPNet's "Left Lung" is the patient's left (image right): checked on samples.
LUNG = {"left": "Left Lung", "right": "Right Lung"}


_HIGH_DEPTH = ("I;16", "I;16B", "I;16L", "I;16N", "I", "F")


def read_pixels(path: str) -> np.ndarray:
    """-> (H,W) array scaled to [-1024,1024], like xrv.utils.load_image, but for any image Pillow
    can open: multi-frame GIF/TIFF (first frame), palette, CMYK, 1-bit and 16-bit/float images.
    For 8-bit grey, RGB(A) and grey+alpha files the result is identical to xrv.utils.load_image
    (grey level, or the first channel). DICOM files go to TorchXRayVision's own reader."""
    with open(path, "rb") as f:
        header = f.read(132)
    if len(header) >= 132 and header[128:132] == b"DICM":
        return np.asarray(xrv.utils.read_xray_dcm(path), dtype=np.float32)
    from PIL import Image
    with Image.open(path) as im:
        im.seek(0)
        if im.mode in _HIGH_DEPTH:
            a = np.asarray(im, dtype=np.float64)
            if a.ndim == 3:
                a = a[:, :, 0]
            lo, hi = float(a.min()), float(a.max())
            a = (a - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(a)
        else:
            if im.mode not in ("L", "LA", "RGB", "RGBA"):
                im = im.convert("RGB")
            a = np.asarray(im)
            if a.ndim == 3:
                a = a[:, :, 0]
    if a.ndim != 2 or min(a.shape) < 16:
        raise ValueError(f"not a 2-D image: shape {a.shape}")
    return (2 * (a.astype(np.float32) / 255) - 1.0) * 1024


def load_xray(path: str) -> np.ndarray:
    """-> (1,H,W) float array in [-1024,1024], centre-cropped to square."""
    return xrv.datasets.XRayCenterCrop()(read_pixels(path)[None])


def _resize(img: np.ndarray, size: int) -> torch.Tensor:
    return torch.from_numpy(xrv.datasets.XRayResizer(size)(img)).float()[None]


def _tta_views(x: torch.Tensor) -> list[torch.Tensor]:
    """Mild, label-preserving perturbations (no flips: they would swap sides)."""
    rot = torchvision.transforms.functional.rotate
    h = x.shape[-1]
    c = int(h * 0.04)
    zoom = F.interpolate(x[..., c:h - c, c:h - c], size=(h, h), mode="bilinear", align_corners=False)
    return [x, rot(x, 4.0), rot(x, -4.0), zoom]


@functools.lru_cache(maxsize=1)
def _all_classifiers():
    return {w: xrv.models.DenseNet(weights=w).eval().to(DEVICE) for w in ALL_WEIGHTS}


def _classifiers():
    allc = _all_classifiers()
    return [allc[w] for w in CLASSIFIER_WEIGHTS]


@functools.lru_cache(maxsize=1)
def _segmenter():
    return xrv.baseline_models.chestx_det.PSPNet().eval().to(DEVICE)


@dataclass
class FindingScore:
    label: str
    per_model: dict          # weights name -> mean score over TTA (nan if model lacks label)
    tta_std: float           # mean over models of std across TTA views
    @property
    def valid(self):
        return {k: v for k, v in self.per_model.items() if not np.isnan(v)}
    @property
    def mean(self) -> float:
        v = list(self.valid.values())
        return float(np.mean(v)) if v else float("nan")
    @property
    def votes(self) -> tuple[int, int]:
        v = list(self.valid.values())
        return sum(s > 0.5 for s in v), len(v)


@dataclass
class ImageAnalysis:
    path: str
    scores: dict                         # pathology label -> FindingScore
    masks: dict = field(default_factory=dict)   # structure -> bool mask (512x512)
    ctr: float = float("nan")
    img512: np.ndarray | None = None     # for overlays


def classify(img: np.ndarray) -> dict:
    x = _resize(img, 224)
    views = torch.cat(_tta_views(x.to(DEVICE)))
    per_model, stds = {}, {}
    with torch.no_grad():
        for w, m in zip(CLASSIFIER_WEIGHTS, _classifiers()):
            out = m(views).cpu().numpy()            # (n_views, 18)
            for j, lab in enumerate(m.pathologies):
                if not lab:
                    continue
                per_model.setdefault(lab, {})[w] = float(out[:, j].mean())
                stds.setdefault(lab, []).append(float(out[:, j].std()))
    res = {}
    for lab, d in per_model.items():
        for w in CLASSIFIER_WEIGHTS:
            d.setdefault(w, float("nan"))
        s = [v for v in stds[lab] if not np.isnan(v)]
        res[lab] = FindingScore(lab, d, float(np.mean(s)) if s else float("nan"))
    return res


def segment(img: np.ndarray) -> tuple[dict, float]:
    x = _resize(img, 512)
    seg = _segmenter()
    with torch.no_grad():
        prob = torch.sigmoid(seg(x.to(DEVICE)))[0].cpu().numpy()
    masks = {t: prob[i] > 0.5 for i, t in enumerate(seg.targets)}
    return masks, cardiothoracic_ratio(masks)


def cardiothoracic_ratio(masks: dict) -> float:
    """Max horizontal heart width / max horizontal thoracic (both-lung) width.
    Standard on PA films; AP/supine films magnify the heart, so CTR overestimates there."""
    heart = masks["Heart"]
    lungs = masks["Left Lung"] | masks["Right Lung"]
    if heart.sum() < 50 or lungs.sum() < 500:
        return float("nan")
    hx = np.nonzero(heart.any(0))[0]
    lx = np.nonzero(lungs.any(0))[0]
    return float((hx.max() - hx.min()) / (lx.max() - lx.min()))


@functools.lru_cache(maxsize=256)
def _analyse_cached(path: str, mtime: float) -> ImageAnalysis:
    img = load_xray(path)
    scores = classify(img)
    masks, ctr = segment(img)
    img512 = xrv.datasets.XRayResizer(512)(img)[0]
    return ImageAnalysis(path, scores, masks, ctr, img512)


def analyse(path: str) -> ImageAnalysis:
    return _analyse_cached(path, os.path.getmtime(path))


def gradcam(img224: torch.Tensor, model, label: str) -> np.ndarray:
    """Grad-CAM on the last dense block for one pathology logit -> (224,224) in [0,1]."""
    j = model.pathologies.index(label)
    feats = model.features(img224)
    feats.retain_grad()
    logits = model.classifier(F.adaptive_avg_pool2d(F.relu(feats), 1).flatten(1))
    logits[0, j].backward()
    w = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=img224.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def side_attribution(analysis: ImageAnalysis, label: str) -> dict:
    """Share of Grad-CAM mass falling in the patient's left lung, per classifier."""
    img = load_xray(analysis.path)
    x = _resize(img, 224)
    lm = {s: torch.from_numpy(analysis.masks[LUNG[s]].astype(np.float32))[None, None] for s in LUNG}
    lm = {s: F.interpolate(m, size=(224, 224), mode="nearest")[0, 0].numpy() > 0.5 for s, m in lm.items()}
    shares, cams = {}, []
    for w, m in zip(CLASSIFIER_WEIGHTS, _classifiers()):
        if label not in m.pathologies or np.isnan(analysis.scores[label].per_model[w]):
            continue
        cam = gradcam(x.clone().to(DEVICE), m, label)
        cams.append(cam)
        # density (mean CAM per lung), not mass: the heart makes the left lung smaller
        L, R = float(cam[lm["left"]].mean()), float(cam[lm["right"]].mean())
        if L + R > 0:
            shares[w] = L / (L + R)
        m.zero_grad(set_to_none=True)
    cam_mean = np.mean(cams, 0) if cams else None
    return {"left_share": shares, "cam": cam_mean}


def _mirror_swap(x: np.ndarray, target: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Replace pixels of `target` lung with the horizontally mirrored `source` lung.
    Target pixels whose mirror falls outside the source lung get the source lung's median."""
    out = x.copy()
    xf = x[:, ::-1]
    src_m = source[:, ::-1]
    fill = np.median(x[source]) if source.any() else np.median(x)
    use = target & src_m
    out[use] = xf[use]
    out[target & ~src_m] = fill
    return out


def side_test(analysis: ImageAnalysis, label: str) -> dict:
    """Per classifier: score drop when the left (resp. right) lung is replaced by the mirrored
    contralateral lung. Unilateral finding -> only one swap removes it; bilateral -> neither does."""
    img = load_xray(analysis.path)
    x = _resize(img, 224)[0, 0].numpy()
    lm = {}
    for s_, name in LUNG.items():
        m = torch.from_numpy(analysis.masks[name].astype(np.float32))[None, None]
        lm[s_] = F.interpolate(m, size=(224, 224), mode="nearest")[0, 0].numpy() > 0.5
    batch = np.stack([x, _mirror_swap(x, lm["left"], lm["right"]), _mirror_swap(x, lm["right"], lm["left"])])
    batch = torch.from_numpy(batch).float()[:, None].to(DEVICE)
    drops = {}
    with torch.no_grad():
        for w, m in zip(CLASSIFIER_WEIGHTS, _classifiers()):
            if label not in m.pathologies or np.isnan(analysis.scores[label].per_model[w]):
                continue
            o = m(batch)[:, m.pathologies.index(label)].cpu().numpy()
            drops[w] = {"orig": float(o[0]), "drop_if_left_removed": float(o[0] - o[1]),
                        "drop_if_right_removed": float(o[0] - o[2])}
    return drops
