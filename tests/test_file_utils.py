"""Tests for reading and writing images and iterating over image directories."""
import os
import stat

import cv2
import numpy as np
import pytest

from coreclean import file_utils


@pytest.fixture
def patch_img():
    return np.full((8, 8, 4), 200, np.uint8)


class TestSaveImage:
    def test_writes_to_exactly_the_given_path(self, tmp_path, patch_img):
        target = tmp_path / "core.png"
        file_utils.save_image(patch_img, str(target))
        assert target.exists()

    def test_creates_missing_parent_directories(self, tmp_path, patch_img):
        target = tmp_path / "nested" / "deeper" / "core.png"
        file_utils.save_image(patch_img, str(target))
        assert target.exists()

    def test_round_trips_the_pixels(self, tmp_path, patch_img):
        target = tmp_path / "core.png"
        file_utils.save_image(patch_img, str(target))
        assert np.array_equal(cv2.imread(str(target), cv2.IMREAD_UNCHANGED), patch_img)

    def test_bare_filename_without_a_directory_works(self, tmp_path, patch_img, monkeypatch):
        monkeypatch.chdir(tmp_path)
        file_utils.save_image(patch_img, "core.png")
        assert (tmp_path / "core.png").exists()

    def test_raises_when_the_write_fails(self, tmp_path, patch_img):
        # cv2.imwrite signals this by returning False, which used to be discarded
        readonly = tmp_path / "readonly"
        readonly.mkdir()
        readonly.chmod(stat.S_IRUSR | stat.S_IXUSR)
        try:
            with pytest.raises(OSError):
                file_utils.save_image(patch_img, str(readonly / "core.png"))
        finally:
            readonly.chmod(stat.S_IRWXU)


class TestSaveImages:
    def test_appends_index_and_extension(self, tmp_path, patch_img):
        file_utils.save_images([patch_img] * 3, str(tmp_path / "core.png-"))
        assert sorted(os.listdir(tmp_path)) == ["core.png-0.png", "core.png-1.png", "core.png-2.png"]

    def test_a_single_image_is_still_indexed(self, tmp_path, patch_img):
        # regression: the old count-based branch wrote a single patch to the bare prefix, which
        # later made restitch_images raise ValueError on its numeric sort key
        file_utils.save_images([patch_img], str(tmp_path / "core.png-"))
        names = os.listdir(tmp_path)
        assert names == ["core.png-0.png"]
        names.sort(key=lambda f: int(f.split('-')[-1].split('.')[0]))

    def test_names_sort_the_way_restitch_images_expects(self, tmp_path, patch_img):
        file_utils.save_images([patch_img] * 12, str(tmp_path / "core.png-"))
        names = [f for f in os.listdir(tmp_path) if f.startswith("core.png-")]
        names.sort(key=lambda f: int(f.split('-')[-1].split('.')[0]))
        assert [int(f.split('-')[-1].split('.')[0]) for f in names] == list(range(12))

    def test_empty_list_writes_nothing(self, tmp_path):
        file_utils.save_images([], str(tmp_path / "core.png-"))
        assert os.listdir(tmp_path) == []


@pytest.fixture
def image_dir(tmp_path):
    for i in (1, 2, 10):
        cv2.imwrite(str(tmp_path / f"core{i}.png"), np.full((4, 4, 4), i, np.uint8))
    return tmp_path


class TestImageReader:
    def test_yields_every_image_with_its_filename(self, image_dir):
        items = list(file_utils.ImageReader(str(image_dir)))
        assert len(items) == 3
        assert all(isinstance(name, str) for _, name in items)

    def test_natural_sort_order(self, image_dir):
        names = [name for _, name in file_utils.ImageReader(str(image_dir))]
        assert names == ["core1.png", "core2.png", "core10.png"]

    def test_can_be_iterated_more_than_once(self, image_dir):
        # regression: __iter__ returned self without rewinding, so a second pass yielded nothing
        reader = file_utils.ImageReader(str(image_dir))
        first = [name for _, name in reader]
        second = [name for _, name in reader]
        assert first == second != []

    def test_len_matches_the_number_of_files(self, image_dir):
        assert len(file_utils.ImageReader(str(image_dir))) == 3


class TestReadImage:
    def test_single_file_returns_a_one_item_list(self, image_dir):
        images = file_utils.read_image(str(image_dir / "core1.png"))
        assert len(images) == 1
        assert images[0].shape == (4, 4, 4)

    def test_directory_returns_every_image_naturally_sorted(self, image_dir):
        images = file_utils.read_image(str(image_dir))
        assert [int(img[0, 0, 0]) for img in images] == [1, 2, 10]

    def test_head_limits_the_number_read(self, image_dir):
        assert len(file_utils.read_image(str(image_dir), head=2)) == 2

    def test_head_of_minus_one_reads_everything(self, image_dir):
        assert len(file_utils.read_image(str(image_dir), head=-1)) == 3


class TestTif2Png:
    def test_reads_a_tif_as_bgra(self, tmp_path):
        import tifffile
        # tif2png transposes and flips, so the source is written in the (W, H, C) orientation
        source = np.zeros((6, 4, 4), np.uint8)
        source[..., 0] = 10   # R
        source[..., 3] = 255
        tifffile.imwrite(str(tmp_path / "core.tif"), source)

        image = file_utils.tif2png(str(tmp_path / "core.tif"))
        assert image.shape == (4, 6, 4)
        assert (image[..., 2] == 10).all(), "red channel should land in BGRA position 2"

    def test_read_image_dispatches_on_the_tif_extension(self, tmp_path):
        import tifffile
        source = np.zeros((6, 4, 4), np.uint8)
        source[..., 3] = 255
        tifffile.imwrite(str(tmp_path / "core.tif"), source)
        assert file_utils.read_image(str(tmp_path / "core.tif"))[0].shape == (4, 6, 4)
