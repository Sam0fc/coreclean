"""Tests for splitting core sections into patches and putting them back together."""
import numpy as np
import pytest

from coreclean import patching


class TestPatchOrigins:
    def test_exact_multiple_has_no_overlap(self):
        assert patching.patch_origins(1024, 256) == [0, 256, 512, 768]

    def test_one_patch_when_length_equals_patch_size(self):
        assert patching.patch_origins(256, 256) == [0]

    def test_final_origin_is_pulled_back_to_the_edge(self):
        origins = patching.patch_origins(1000, 256)
        assert origins == [0, 256, 512, 744]
        assert origins[-1] + 256 == 1000

    def test_axis_shorter_than_a_patch_yields_nothing(self):
        assert patching.patch_origins(200, 256) == []

    @pytest.mark.parametrize("length", range(256, 600))
    def test_origins_always_cover_the_whole_axis(self, length):
        covered = np.zeros(length, bool)
        for origin in patching.patch_origins(length, 256):
            covered[origin:origin + 256] = True
        assert covered.all()

    @pytest.mark.parametrize("length", range(256, 600))
    def test_origins_never_run_past_the_edge(self, length):
        assert all(o + 256 <= length for o in patching.patch_origins(length, 256))


class TestPatchImage:
    def test_every_patch_is_square_and_full_size(self, core_image):
        for patch in patching.patch_image(core_image, 128):
            assert patch.shape[:2] == (128, 128)

    def test_row_major_order(self):
        image = np.arange(4 * 512 * 512, dtype=np.uint8).reshape(512, 512, 4)
        patches = patching.patch_image(image, 256)
        assert np.array_equal(patches[0], image[0:256, 0:256])
        assert np.array_equal(patches[1], image[0:256, 256:512])
        assert np.array_equal(patches[2], image[256:512, 0:256])

    def test_count_matches_the_origin_grid(self, core_image):
        expected = (len(patching.patch_origins(core_image.shape[0], 128))
                    * len(patching.patch_origins(core_image.shape[1], 128)))
        assert len(patching.patch_image(core_image, 128)) == expected


class TestRestitchImage:
    # 512x1024 is the regression case: before the origins were shared, an exact multiple of
    # patch_size lost its last row and column of patches to an off-by-one wrap condition.
    @pytest.mark.parametrize("shape", [(512, 1024), (512, 1000), (600, 1024), (513, 1025), (300, 700)])
    def test_round_trip_is_lossless(self, shape, rng):
        image = rng.integers(0, 255, (*shape, 4), dtype=np.uint8)
        patches = patching.patch_image(image, 256)
        stitched = patching.restitch_image(image, patches, 256)
        assert np.array_equal(stitched, image)

    def test_exact_multiple_keeps_its_last_row_and_column(self, rng):
        image = rng.integers(1, 255, (512, 1024, 4), dtype=np.uint8)
        stitched = patching.restitch_image(image, patching.patch_image(image, 256), 256)
        assert stitched[256:512, :].any(), "bottom row of patches was dropped"
        assert stitched[:, 768:1024].any(), "last column of patches was dropped"

    def test_output_matches_the_original_shape(self, core_image):
        stitched = patching.restitch_image(core_image, patching.patch_image(core_image, 128), 128)
        assert stitched.shape == (*core_image.shape[:2], 4)

    def test_missing_patches_are_reported(self, rng, capsys):
        image = rng.integers(0, 255, (512, 512, 4), dtype=np.uint8)
        patches = patching.patch_image(image, 256)
        patching.restitch_image(image, patches[:-1], 256)
        assert "warning" in capsys.readouterr().out

    def test_too_few_patches_does_not_raise(self, rng):
        image = rng.integers(0, 255, (512, 512, 4), dtype=np.uint8)
        stitched = patching.restitch_image(image, [], 256)
        assert not stitched.any()
