# Tests

| File | What it checks | Needs |
|---|---|---|
| `test_logic.py` | claim extraction, verdict logic, decisions (pure functions) | nothing |
| `test_mc.py` | multiple-choice adapter | nothing |
| `test_loader.py` | image reading (multi-frame, 16-bit, CMYK, palette) | Pillow, numpy |
| `test_guard.py` | input guard on real images | TorchXRayVision weights (~370 MB, downloaded once) |
| `e2e/run_e2e.sh` | whole benchmark pipeline on a fake 8-question benchmark with a mock LLM | `scripts/setup_medrax.sh` first |

`test_guard.py` expects frontal chest X-rays in `data/samples/` (accepted) and non-frontal
images in `tests/guard_negatives/` (rejected: CT slices and lateral views). The negatives
were cropped from journal figures (Elsevier, NEJM, JKMS) and are not redistributable, so
they are not in this repository. Without that folder the "must reject" cases are skipped and
only the "must accept" cases run. To run them, put your own CT slices and lateral
radiographs there, named anything you like.
