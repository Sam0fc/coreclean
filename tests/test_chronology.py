"""Tests for assembling spliced composite records from individual sections."""
import numpy as np
import pytest
import tifffile

from coreclean import chronology

#: get_core converts offsets in centimetres at this many pixels per centimetre
PIXELS_PER_CM = 200


def write_section(directory, name, height, width):
    """write a .tif that file_utils.tif2png reads back as (height, width)

    tif2png transposes the array, so the file is stored with the axes the other way round.
    """
    source = np.zeros((width, height, 4), np.uint8)
    source[..., 3] = 255
    # a gradient along the core's length, so a rotation is visible in the pixels
    source[..., 0] = np.linspace(0, 255, width, dtype=np.uint8)[:, None]
    tifffile.imwrite(str(directory / f"{name}.tif"), source)
    return str(directory) + "/"


class TestGetCore:
    def test_leaves_a_horizontal_section_alone(self, tmp_path):
        path = write_section(tmp_path, "core", height=20, width=300)
        assert chronology.get_core("core", path=path).shape[:2] == (20, 300)

    def test_lays_an_upright_section_on_its_side(self, tmp_path):
        # regression: the rotation rule is what keeps the splice running along the image width
        path = write_section(tmp_path, "core", height=300, width=20)
        assert chronology.get_core("core", path=path).shape[:2] == (20, 300)

    def test_a_square_section_is_not_rotated(self, tmp_path):
        path = write_section(tmp_path, "core", height=64, width=64)
        assert chronology.get_core("core", path=path).shape[:2] == (64, 64)

    def test_top_offset_trims_from_the_start(self, tmp_path):
        path = write_section(tmp_path, "core", height=20, width=1000)
        cropped = chronology.get_core("core", top=2, path=path)
        assert cropped.shape[1] == 1000 - 2 * PIXELS_PER_CM

    def test_bottom_offset_trims_to_a_length(self, tmp_path):
        path = write_section(tmp_path, "core", height=20, width=1000)
        cropped = chronology.get_core("core", bottom=3, path=path)
        assert cropped.shape[1] == 3 * PIXELS_PER_CM

    def test_offsets_apply_along_the_core_after_rotation(self, tmp_path):
        # the offsets are downcore, so they must act on the long axis whichever way it was stored
        upright = write_section(tmp_path / "up", "core", height=1000, width=20)
        flat = write_section(tmp_path / "flat", "core", height=20, width=1000)
        assert (chronology.get_core("core", top=2, path=upright).shape
                == chronology.get_core("core", top=2, path=flat).shape)

    @pytest.fixture(autouse=True)
    def _directories(self, tmp_path):
        (tmp_path / "up").mkdir(exist_ok=True)
        (tmp_path / "flat").mkdir(exist_ok=True)


class TestCombineCores:
    def test_joins_sections_end_to_end(self):
        sections = [np.full((20, 100, 3), 10, np.uint8), np.full((20, 150, 3), 20, np.uint8)]
        combined = chronology.combine_cores(sections, plot=False)
        assert combined.shape[:2] == (20, 250)

    def test_crops_to_the_shortest_cross_section(self):
        sections = [np.full((30, 100, 3), 10, np.uint8), np.full((20, 100, 3), 20, np.uint8)]
        assert chronology.combine_cores(sections, plot=False).shape[0] == 20

    def test_takes_the_middle_of_an_oversized_section(self):
        tall = np.arange(30, dtype=np.uint8).reshape(30, 1, 1).repeat(10, axis=1).repeat(3, axis=2)
        short = np.zeros((10, 10, 3), np.uint8)
        combined = chronology.combine_cores([tall, short], plot=False)
        # 30 rows cropped to 10 should start at row 10, not row 0
        assert combined[0, 0, 0] == 10

    def test_a_single_section_passes_through(self):
        only = np.full((20, 100, 3), 7, np.uint8)
        assert chronology.combine_cores([only], plot=False).shape == only.shape

    def test_plot_false_draws_nothing(self, monkeypatch):
        # a server or batch run must not block on a display
        shown = []
        monkeypatch.setattr(chronology.plt, "show", lambda *a, **k: shown.append(1))
        chronology.combine_cores([np.zeros((10, 10, 3), np.uint8)], plot=False)
        assert not shown
