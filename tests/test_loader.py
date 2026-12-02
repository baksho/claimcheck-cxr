"""Image loader: same pixels as TorchXRayVision on ordinary files, no crash on the others.
ChestAgentBench contains multi-frame images that make xrv.utils.load_image return 4-D arrays."""
import glob
import os

import numpy as np
import pytest
import torchxrayvision as xrv
from PIL import Image

from mverify.guard import check
from mverify.specialists import load_xray, read_pixels

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = sorted(glob.glob(os.path.join(ROOT, "data", "samples", "*")))


@pytest.fixture(scope="module")
def imgs(tmp_path_factory):
    d = tmp_path_factory.mktemp("img")
    im = Image.open(SAMPLES[0]).convert("L")
    im.thumbnail((512, 512))
    g = np.asarray(im)
    rgb = np.stack([g, (g * 0.8).astype(np.uint8), (g * 0.5).astype(np.uint8)], -1)
    f = {}
    def save(name, obj, **kw):
        f[name] = str(d / name); obj.save(f[name], **kw)
    save("gray.png", Image.fromarray(g)); save("rgb.jpg", Image.fromarray(rgb), quality=95)
    save("rgba.png", Image.fromarray(np.dstack([rgb, np.full(g.shape, 255, np.uint8)])))
    save("la.png", Image.fromarray(np.dstack([g, np.full(g.shape, 255, np.uint8)]), "LA"))
    save("palette.png", Image.fromarray(rgb).quantize(256))
    frames = [Image.fromarray(rgb), Image.fromarray(255 - rgb)]
    save("anim.gif", frames[0], save_all=True, append_images=frames[1:])
    save("multi.tif", frames[0], save_all=True, append_images=frames[1:])
    save("rgb.png", Image.fromarray(rgb))
    save("g16.png", Image.fromarray(g.astype(np.uint16) * 257))
    f["corrupt.png"] = str(d / "corrupt.png"); open(f["corrupt.png"], "wb").write(b"\x89PNG\r\n\x1a\ngarbage")
    f["text.jpg"] = str(d / "text.jpg"); open(f["text.jpg"], "w").write("not an image")
    return f


def test_identical_to_xrv_on_ordinary_files(imgs):
    for p in SAMPLES + [imgs[n] for n in ("gray.png", "rgb.jpg", "rgba.png", "la.png", "palette.png", "rgb.png")]:
        assert np.array_equal(xrv.utils.load_image(p)[0], read_pixels(p)), p


def test_multiframe_and_16bit_load(imgs):
    assert xrv.utils.load_image(imgs["anim.gif"]).ndim == 4          # the case that crashed the audit
    for n in ("anim.gif", "multi.tif", "g16.png"):
        a = load_xray(imgs[n])
        assert a.ndim == 3 and a.shape[0] == 1 and a.min() >= -1024.5 and a.max() <= 1024.5
    assert np.array_equal(read_pixels(imgs["multi.tif"]), read_pixels(imgs["rgb.png"]))  # first frame


def test_unreadable_files_fail_the_guard_not_the_run(imgs):
    for n in ("corrupt.png", "text.jpg"):
        r = check(imgs[n])
        assert not r.ok and r.reasons[0].startswith("unreadable image")
