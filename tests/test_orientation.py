"""Tests for detecting which way round a core section lies."""
import cv2
import numpy as np
import pytest

from coreclean import background_removal, orientation


def image(height, width, channels=3):
    return np.zeros((height, width, channels), np.uint8)


class TestLongAxis:
    def test_a_wide_core_runs_along_the_columns(self):
        assert orientation.long_axis(image(200, 1000)) == orientation.COLUMNS

    def test_a_tall_core_runs_down_the_rows(self):
        assert orientation.long_axis(image(1000, 200)) == orientation.ROWS

    def test_a_square_core_counts_as_horizontal(self):
        # matches chronology.get_core, which only rotates when the height strictly exceeds the width
        assert orientation.long_axis(image(256, 256)) == orientation.COLUMNS

    def test_across_axis_is_the_other_one(self):
        for shape in [(200, 1000), (1000, 200), (256, 256)]:
            img = image(*shape)
            assert orientation.across_axis(img) == 1 - orientation.long_axis(img)

    def test_is_vertical_agrees_with_long_axis(self):
        assert orientation.is_vertical(image(1000, 200))
        assert not orientation.is_vertical(image(200, 1000))

    def test_works_from_a_bare_shape(self):
        assert orientation.long_axis_of(1000, 200) == orientation.ROWS
        assert orientation.long_axis_of(200, 1000) == orientation.COLUMNS

    def test_describe_names_the_downcore_extent(self):
        assert "1000 px downcore" in orientation.describe(image(200, 1000))
        assert "1000 px downcore" in orientation.describe(image(1000, 200))


@pytest.fixture
def horizontal_tray(rng):
    """a core lying on its side, with the three tonal populations auto_crop needs"""
    frame = np.full((200, 600, 3), 20, np.uint8)
    frame[60:160, 40:560] = np.clip(rng.normal(130, 6, (100, 520, 3)), 0, 255).astype(np.uint8)
    frame[:20, :] = 235
    return frame


class TestAutoCropFollowsTheCore:
    def test_edge_pixels_trims_the_sides_of_a_horizontal_core(self, horizontal_tray):
        loose = background_removal.auto_crop(horizontal_tray, edge_pixels=0, core_end_pixels=0)
        tight = background_removal.auto_crop(horizontal_tray, edge_pixels=20, core_end_pixels=0)
        assert tight.shape[0] == loose.shape[0] - 40, "the short axis should shrink"
        assert tight.shape[1] == loose.shape[1], "the core's length should be untouched"

    def test_core_end_pixels_trims_the_ends_of_a_horizontal_core(self, horizontal_tray):
        loose = background_removal.auto_crop(horizontal_tray, edge_pixels=0, core_end_pixels=0)
        tight = background_removal.auto_crop(horizontal_tray, edge_pixels=0, core_end_pixels=30)
        assert tight.shape[1] == loose.shape[1] - 60, "the core's length should shrink"
        assert tight.shape[0] == loose.shape[0], "the short axis should be untouched"

    def test_edge_pixels_trims_the_sides_of_an_upright_core(self, horizontal_tray):
        # regression: the trims were tied to the image axes, so they swapped meaning on an
        # upright section, taking 200 px off the core's length instead of its sides
        upright = cv2.rotate(horizontal_tray, cv2.ROTATE_90_CLOCKWISE)
        loose = background_removal.auto_crop(upright, edge_pixels=0, core_end_pixels=0)
        tight = background_removal.auto_crop(upright, edge_pixels=20, core_end_pixels=0)
        assert tight.shape[1] == loose.shape[1] - 40, "the short axis should shrink"
        assert tight.shape[0] == loose.shape[0], "the core's length should be untouched"

    def test_core_end_pixels_trims_the_ends_of_an_upright_core(self, horizontal_tray):
        upright = cv2.rotate(horizontal_tray, cv2.ROTATE_90_CLOCKWISE)
        loose = background_removal.auto_crop(upright, edge_pixels=0, core_end_pixels=0)
        tight = background_removal.auto_crop(upright, edge_pixels=0, core_end_pixels=30)
        assert tight.shape[0] == loose.shape[0] - 60, "the core's length should shrink"
        assert tight.shape[1] == loose.shape[1], "the short axis should be untouched"

    def test_a_rotated_core_crops_to_the_same_section(self, horizontal_tray):
        flat = background_removal.auto_crop(horizontal_tray, edge_pixels=15, core_end_pixels=25)
        upright = background_removal.auto_crop(cv2.rotate(horizontal_tray, cv2.ROTATE_90_CLOCKWISE),
                                              edge_pixels=15, core_end_pixels=25)
        assert sorted(flat.shape[:2]) == sorted(upright.shape[:2])

    def test_the_error_message_names_both_trims(self, horizontal_tray):
        with pytest.raises(ValueError, match="off its height"):
            background_removal.auto_crop(horizontal_tray, edge_pixels=500)
