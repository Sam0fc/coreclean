"""Tests for cropping the tray and background away from a core photograph."""
import cv2
import numpy as np
import pytest

from coreclean import background_removal


def lightness_of(bgr_image):
    """the L* channel auto_crop thresholds on"""
    return cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)[:, :, 0]


@pytest.fixture
def cored_tray(rng):
    """a BGR photo with the three tonal populations auto_crop expects

    auto_crop thresholds with three multi-otsu classes and keeps the middle one, so a realistic
    frame needs a dark background, the mid-toned core, and a bright tray or label strip.
    """
    image = np.full((400, 1000, 3), 20, np.uint8)
    image[100:300, 60:940] = np.clip(rng.normal(130, 6, (200, 880, 3)), 0, 255).astype(np.uint8)
    image[:40, :] = 235
    return image


@pytest.fixture
def two_tone_tray(rng):
    """a BGR photo with only background and core, which auto_crop does not support"""
    image = np.full((400, 1000, 3), 15, np.uint8)
    image[120:280, 80:920] = np.clip(rng.normal(130, 6, (160, 840, 3)), 0, 255).astype(np.uint8)
    return image


class TestThresholdImage:
    def test_returns_a_binary_mask(self, cored_tray):
        out = background_removal.threshold_image(lightness_of(cored_tray), classes=3)
        assert set(np.unique(out)).issubset({0, 255})

    def test_selects_the_core_rather_than_the_background(self, cored_tray):
        out = background_removal.threshold_image(lightness_of(cored_tray), classes=3)
        assert out[200, 500] == 255, "middle of the core should be selected"
        assert out[350, 20] == 0, "background below the core should not be"

    def test_rejects_the_bright_strip(self, cored_tray):
        out = background_removal.threshold_image(lightness_of(cored_tray), classes=3)
        assert out[20, 500] == 0, "the bright tray strip should not be selected"


class TestErodeAndDilate:
    def test_erode_shrinks_a_block(self):
        img = np.zeros((50, 50), np.uint8)
        img[10:40, 10:40] = 255
        assert background_removal.erode_image(img).sum() < img.sum()

    def test_dilate_grows_a_block(self):
        img = np.zeros((50, 50), np.uint8)
        img[10:40, 10:40] = 255
        assert background_removal.dilate_image(img).sum() > img.sum()

    def test_iterations_compound(self):
        img = np.zeros((80, 80), np.uint8)
        img[20:60, 20:60] = 255
        once = background_removal.dilate_image(img, iterations=1).sum()
        twice = background_removal.dilate_image(img, iterations=2).sum()
        assert twice > once


class TestAutoCrop:
    def test_crops_away_the_background(self, cored_tray):
        cropped = background_removal.auto_crop(cored_tray, edge_pixels=0, core_end_pixels=0)
        assert cropped.shape[0] < cored_tray.shape[0]
        assert cropped.shape[1] < cored_tray.shape[1]

    def test_keeps_the_core_and_drops_the_dark_frame(self, cored_tray):
        cropped = background_removal.auto_crop(cored_tray, edge_pixels=0, core_end_pixels=0)
        # the crop should be dominated by core-coloured pixels, not the value-15 background
        assert cropped.mean() > 100

    def test_edge_pixels_trims_further(self, cored_tray):
        loose = background_removal.auto_crop(cored_tray, edge_pixels=0, core_end_pixels=0)
        tight = background_removal.auto_crop(cored_tray, edge_pixels=20, core_end_pixels=0)
        assert tight.shape[0] == loose.shape[0] - 40

    def test_core_end_pixels_trims_along_the_core(self, cored_tray):
        loose = background_removal.auto_crop(cored_tray, edge_pixels=0, core_end_pixels=0)
        tight = background_removal.auto_crop(cored_tray, edge_pixels=0, core_end_pixels=30)
        assert tight.shape[1] == loose.shape[1] - 60

    def test_produce_vis_returns_the_intermediate_stages(self, cored_tray):
        out = background_removal.auto_crop(cored_tray, edge_pixels=0, produce_vis=True)
        assert len(out) == 5
        thresholded, eroded, dilated, mask, cropped = out
        assert thresholded.shape == cored_tray.shape[:2]
        assert mask.shape == cored_tray.shape

    def test_does_not_print_bounding_box_debug_output(self, cored_tray, capsys):
        background_removal.auto_crop(cored_tray, edge_pixels=0)
        assert capsys.readouterr().out == ""

    def test_an_image_with_only_two_tones_is_unsupported(self, two_tone_tray):
        # documents the module's standing Todo: classes=3 is hard-coded and the middle multi-otsu
        # class is the one kept, so a frame without a third tonal population finds no contour
        with pytest.raises(ValueError):
            background_removal.auto_crop(two_tone_tray, edge_pixels=0)
