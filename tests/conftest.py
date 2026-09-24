"""Shared fixtures, and the sys.path setup that lets the tests import coreclean as a package.

coreclean is used by dropping the package directory next to a script, so the importable root is
the directory *above* this package rather than the package itself.
"""
import os
import sys

import matplotlib
import numpy as np
import pytest
import torch

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(PACKAGE_ROOT))

# several modules plot at import time or inside the functions under test, so keep it off-screen
matplotlib.use("Agg")


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture(scope="session")
def model_file(tmp_path_factory):
    """a randomly initialised SegNet(kernel_size=3) checkpoint, written once per session

    Session scope matters: the checkpoint is 61 MB, and a per-test fixture wrote gigabytes into
    /tmp, which is a small tmpfs on this machine.
    """
    from coreclean import segmentation
    path = tmp_path_factory.mktemp("model") / "model.pth"
    torch.save(segmentation.SegNet(kernel_size=3).state_dict(), str(path))
    return str(path)


@pytest.fixture
def core_image(rng):
    """a BGRA core section: mid-grey sediment with a dark void and a bright artefact"""
    image = np.zeros((300, 700, 4), np.uint8)
    image[..., :3] = np.clip(rng.normal(120, 8, (300, 700, 3)), 0, 255).astype(np.uint8)
    image[..., 3] = 255
    image[40:80, 100:200, :3] = np.clip(rng.normal(35, 5, (40, 100, 3)), 0, 255).astype(np.uint8)
    image[200:230, 400:480, :3] = np.clip(rng.normal(235, 5, (30, 80, 3)), 0, 255).astype(np.uint8)
    return image
