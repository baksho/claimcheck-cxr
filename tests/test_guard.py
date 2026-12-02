"""Guard on real images: 9 frontal CXRs must pass, 4 CT + 3 lateral must fail. Needs model weights."""
import glob
import pytest

from mverify.guard import check

POS = sorted(glob.glob("data/samples/*"))
NEG = sorted(glob.glob("tests/guard_negatives/*"))


@pytest.mark.slow
@pytest.mark.parametrize("p", POS)
def test_frontal_passes(p):
    assert check(p).ok, check(p).reasons


@pytest.mark.slow
@pytest.mark.parametrize("p", NEG)
def test_ct_and_lateral_rejected(p):
    assert not check(p).ok
