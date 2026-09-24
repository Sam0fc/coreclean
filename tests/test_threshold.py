"""Tests for the thresholding baseline used to compare against the CNN."""
import numpy as np
import pytest

from coreclean import threshold


@pytest.fixture
def synthetic_core(rng):
    """BGR core: mid-grey sediment, a dark void and a bright artefact"""
    image = np.clip(rng.normal(120, 8, (200, 200, 3)), 0, 255).astype(np.uint8)
    image[20:40, 20:60] = np.clip(rng.normal(35, 5, (20, 40, 3)), 0, 255).astype(np.uint8)
    image[150:165, 100:140] = np.clip(rng.normal(235, 5, (15, 40, 3)), 0, 255).astype(np.uint8)
    return image


DARK = (slice(20, 40), slice(20, 60))
BRIGHT = (slice(150, 165), slice(100, 140))
SEDIMENT = (slice(60, 140), slice(None))


class TestRemoveLowIntensityPixels:
    def test_rejects_dark_pixels(self, synthetic_core):
        mask = threshold.remove_low_intensity_pixels(synthetic_core, plot=False)
        assert not mask[DARK].any()

    def test_keeps_bright_pixels(self, synthetic_core):
        # regression: the mask was a symmetric band around the mean, so it also rejected
        # unusually bright pixels despite being named for low intensity
        mask = threshold.remove_low_intensity_pixels(synthetic_core, plot=False)
        assert mask[BRIGHT].all()

    def test_keeps_the_bulk_of_clean_sediment(self, synthetic_core):
        mask = threshold.remove_low_intensity_pixels(synthetic_core, plot=False)
        assert mask[SEDIMENT].mean() > 0.95

    def test_returns_a_boolean_mask_shaped_like_the_image(self, synthetic_core):
        mask = threshold.remove_low_intensity_pixels(synthetic_core, plot=False)
        assert mask.dtype == bool
        assert mask.shape == synthetic_core.shape[:2]

    def test_a_larger_threshold_sd_keeps_more(self, synthetic_core):
        loose = threshold.remove_low_intensity_pixels(synthetic_core, threshold_sd=3.0, plot=False)
        tight = threshold.remove_low_intensity_pixels(synthetic_core, threshold_sd=0.5, plot=False)
        assert loose.sum() > tight.sum()

    def test_otsu_does_not_reject_the_whole_image(self, rng):
        # regression: mean - otsu_threshold was negative, making the mask empty everywhere
        image = np.clip(rng.normal(120, 8, (200, 200, 3)), 0, 255).astype(np.uint8)
        image[20:40, 20:60] = np.clip(rng.normal(35, 5, (20, 40, 3)), 0, 255).astype(np.uint8)
        mask = threshold.remove_low_intensity_pixels(image, otsu=True, plot=False)
        assert mask.any(), "otsu rejected every pixel"
        assert mask[SEDIMENT].mean() > 0.9

    def test_otsu_still_rejects_the_void(self, rng):
        image = np.clip(rng.normal(120, 8, (200, 200, 3)), 0, 255).astype(np.uint8)
        image[20:40, 20:60] = np.clip(rng.normal(35, 5, (20, 40, 3)), 0, 255).astype(np.uint8)
        mask = threshold.remove_low_intensity_pixels(image, otsu=True, plot=False)
        assert mask[DARK].mean() < 0.05

    def test_uniform_image_is_kept_whole(self):
        image = np.full((50, 50, 3), 120, np.uint8)
        assert threshold.remove_low_intensity_pixels(image, plot=False).all()
