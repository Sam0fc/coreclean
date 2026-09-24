"""Tests for the per-run pipeline stages that the web app drives."""
import os

import cv2
import numpy as np
import pytest

import coreclean
from coreclean import patching, pipeline, segmentation

PATCH = 32


@pytest.fixture
def core_photo(rng):
    """a BGR photo with the three tonal populations auto_crop expects"""
    image = np.full((200, 400, 3), 20, np.uint8)
    image[60:160, 40:360] = np.clip(rng.normal(130, 6, (100, 320, 3)), 0, 255).astype(np.uint8)
    image[:20, :] = 235
    return image


@pytest.fixture
def workspace(tmp_path, core_photo):
    """a per-run workspace with one core waiting in TO_PROCESS"""
    base = tmp_path / "run"
    coreclean.setup_directories(str(base))
    cv2.imwrite(str(base / "TO_PROCESS" / "core.png"), core_photo)
    return base


class TestSetupDirectories:
    def test_creates_every_stage_directory_under_base(self, tmp_path):
        base = tmp_path / "run"
        coreclean.setup_directories(str(base))
        assert sorted(os.listdir(base)) == sorted(coreclean.STAGE_DIRECTORIES)

    def test_is_idempotent(self, tmp_path):
        coreclean.setup_directories(str(tmp_path / "run"))
        coreclean.setup_directories(str(tmp_path / "run"))

    def test_two_runs_are_independent(self, tmp_path):
        # the app processes cores concurrently, so runs must not share directories
        one, two = tmp_path / "one", tmp_path / "two"
        coreclean.setup_directories(str(one))
        coreclean.setup_directories(str(two))
        cv2.imwrite(str(one / "TO_PROCESS" / "a.png"), np.zeros((8, 8, 3), np.uint8))
        assert os.listdir(two / "TO_PROCESS") == []

    def test_defaults_to_the_working_directory(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        coreclean.setup_directories()
        assert sorted(os.listdir(tmp_path)) == sorted(coreclean.STAGE_DIRECTORIES)


class TestRemoveBackground:
    def test_writes_a_cropped_core_to_no_bg(self, workspace):
        coreclean.remove_background(str(workspace), edge_pixels=5)
        assert os.listdir(workspace / "NO_BG") == ["core.png"]

    def test_the_crop_is_smaller_than_the_upload(self, workspace, core_photo):
        coreclean.remove_background(str(workspace), edge_pixels=5)
        cropped = cv2.imread(str(workspace / "NO_BG" / "core.png"), cv2.IMREAD_UNCHANGED)
        assert cropped.shape[0] < core_photo.shape[0]

    def test_reports_an_unusable_frame_rather_than_hanging(self, tmp_path):
        base = tmp_path / "run"
        coreclean.setup_directories(str(base))
        flat = np.full((100, 200, 3), 30, np.uint8)
        cv2.imwrite(str(base / "TO_PROCESS" / "core.png"), flat)
        with pytest.raises(ValueError):
            coreclean.remove_background(str(base), edge_pixels=5)

    def test_trimming_more_than_the_core_is_reported_clearly(self, workspace):
        # the default 200 px trim leaves nothing of a small core, which used to surface as an
        # opaque "!_img.empty()" assertion from imwrite much further down the pipeline
        with pytest.raises(ValueError, match="cropping left nothing"):
            coreclean.remove_background(str(workspace), edge_pixels=200)


class TestMakePatches:
    def test_patches_every_cropped_core(self, workspace):
        coreclean.remove_background(str(workspace), edge_pixels=5)
        coreclean.make_patches(str(workspace), patch_size=PATCH)
        assert len(os.listdir(workspace / "PATCHES")) > 0

    def test_patch_count_matches_the_origin_grid(self, workspace):
        coreclean.remove_background(str(workspace), edge_pixels=5)
        coreclean.make_patches(str(workspace), patch_size=PATCH)
        cropped = cv2.imread(str(workspace / "NO_BG" / "core.png"), cv2.IMREAD_UNCHANGED)
        expected = (len(patching.patch_origins(cropped.shape[0], PATCH))
                    * len(patching.patch_origins(cropped.shape[1], PATCH)))
        assert len(os.listdir(workspace / "PATCHES")) == expected


class TestProcessAndStitch:
    def test_end_to_end_produces_a_stitched_core(self, workspace, model_file):
        coreclean.remove_background(str(workspace), edge_pixels=5)
        coreclean.make_patches(str(workspace), patch_size=PATCH)
        coreclean.process_patches(str(workspace), model_path=str(model_file),
                                  kernel_size=3, patch_size=PATCH, batch_size=8)
        coreclean.stitch_patches(str(workspace), patch_size=PATCH)

        stitched = cv2.imread(str(workspace / "STITCHED" / "core.png"), cv2.IMREAD_UNCHANGED)
        cropped = cv2.imread(str(workspace / "NO_BG" / "core.png"), cv2.IMREAD_UNCHANGED)
        assert stitched.shape[:2] == cropped.shape[:2]
        assert stitched.shape[2] == 4, "the stitched core carries the predicted mask in alpha"

    def test_kernel_size_must_match_the_checkpoint(self, workspace, model_file):
        coreclean.remove_background(str(workspace), edge_pixels=5)
        coreclean.make_patches(str(workspace), patch_size=PATCH)
        with pytest.raises(RuntimeError):
            coreclean.process_patches(str(workspace), model_path=str(model_file),
                                      kernel_size=5, patch_size=PATCH, batch_size=8)


@pytest.fixture
def patches_dir(tmp_path, rng):
    directory = tmp_path / "PATCHES"
    directory.mkdir()
    for i in range(4):
        image = rng.integers(0, 255, (PATCH, PATCH, 4), dtype=np.uint8)
        image[..., 3] = 255
        cv2.imwrite(str(directory / f"core.png-{i}.png"), image)
    return directory


class TestRunModelDualOutput:
    def test_greyscale_path_writes_confidence_maps(self, patches_dir, model_file, tmp_path):
        cutouts, greys = tmp_path / "cut", tmp_path / "grey"
        pipeline.run_model(patches_path=str(patches_dir), save_path=str(cutouts),
                           greyscale_path=str(greys), model_path=str(model_file),
                           kernel_size=3, batch_size=2)
        assert sorted(os.listdir(cutouts)) == sorted(os.listdir(patches_dir))
        assert sorted(os.listdir(greys)) == sorted(os.listdir(patches_dir))

    def test_both_outputs_come_from_one_forward_pass(self, patches_dir, model_file, tmp_path, monkeypatch):
        # asking for a mask and a confidence map must not cost two passes over the core
        calls = []
        real = segmentation.SegNet.forward

        def counting_forward(self, batch):
            calls.append(1)
            return real(self, batch)

        monkeypatch.setattr(segmentation.SegNet, "forward", counting_forward)
        pipeline.run_model(patches_path=str(patches_dir), save_path=str(tmp_path / "cut"),
                           greyscale_path=str(tmp_path / "grey"), model_path=str(model_file),
                           kernel_size=3, batch_size=2)
        assert len(calls) == 2, f"4 patches at batch_size 2 should be 2 passes, got {len(calls)}"

    def test_output_greyscale_still_writes_to_save_path(self, patches_dir, model_file, tmp_path):
        out = tmp_path / "grey_only"
        pipeline.run_model(patches_path=str(patches_dir), save_path=str(out),
                           model_path=str(model_file), kernel_size=3, batch_size=2,
                           output_greyscale=True)
        assert sorted(os.listdir(out)) == sorted(os.listdir(patches_dir))

    def test_resume_accounts_for_both_output_directories(self, patches_dir, model_file, tmp_path):
        cutouts, greys = tmp_path / "cut", tmp_path / "grey"
        cutouts.mkdir()
        # a crash after the cut-outs of a batch were written but before its confidence maps
        for name in sorted(os.listdir(patches_dir))[:2]:
            cv2.imwrite(str(cutouts / name), np.zeros((PATCH, PATCH, 4), np.uint8))

        pipeline.run_model(patches_path=str(patches_dir), save_path=str(cutouts),
                           greyscale_path=str(greys), model_path=str(model_file),
                           kernel_size=3, batch_size=2)
        assert sorted(os.listdir(greys)) == sorted(os.listdir(patches_dir))

    def test_progress_callback_reports_completion(self, patches_dir, model_file, tmp_path):
        seen = []
        pipeline.run_model(patches_path=str(patches_dir), save_path=str(tmp_path / "cut"),
                           model_path=str(model_file), kernel_size=3, batch_size=2,
                           progress=lambda done, total: seen.append((done, total)))
        assert seen[-1] == (4, 4)
        assert [done for done, _ in seen] == sorted(done for done, _ in seen)


class TestColourRecord:
    def test_runs_on_a_core_that_was_never_segmented(self, tmp_path, rng):
        # stages are independently selectable, so the colour record may see a 3-channel image
        from coreclean import visualisation
        directory = tmp_path / "cores"
        directory.mkdir()
        cv2.imwrite(str(directory / "core.png"), rng.integers(0, 255, (20, 30, 3), dtype=np.uint8))
        frame = visualisation.colour_from_composite(str(directory))
        assert (frame["nanratio"] == 0).all(), "with no alpha every pixel counts as sediment"

    def test_a_horizontal_core_gives_one_row_per_position_along_its_length(self, tmp_path, rng):
        # regression: the axes were collapsed the wrong way, giving an across-core profile
        from coreclean import visualisation
        directory = tmp_path / "cores"
        directory.mkdir()
        cv2.imwrite(str(directory / "core.png"), rng.integers(0, 255, (20, 300, 3), dtype=np.uint8))
        assert len(visualisation.colour_from_composite(str(directory))) == 300

    def test_a_vertical_core_gives_one_row_per_position_along_its_length(self, tmp_path, rng):
        from coreclean import visualisation
        directory = tmp_path / "cores"
        directory.mkdir()
        cv2.imwrite(str(directory / "core.png"), rng.integers(0, 255, (300, 20, 3), dtype=np.uint8))
        assert len(visualisation.colour_from_composite(str(directory))) == 300

    def test_the_same_core_reads_the_same_either_way_round(self, tmp_path, rng):
        # the whole point of detecting orientation: a section gives the same downcore series
        # whether it is stored lying down or upright
        from coreclean import visualisation
        horizontal = rng.integers(0, 255, (20, 300, 3), dtype=np.uint8)
        results = []
        for name, image in [("h", horizontal), ("v", cv2.rotate(horizontal, cv2.ROTATE_90_CLOCKWISE))]:
            directory = tmp_path / name
            directory.mkdir()
            cv2.imwrite(str(directory / "core.png"), image)
            results.append(visualisation.colour_from_composite(str(directory)))
        # a clockwise rotation maps column i onto row i, so the order along the core is preserved
        assert results[0]["Lstar"].tolist() == pytest.approx(results[1]["Lstar"].tolist())
        assert results[0]["sdL"].tolist() == pytest.approx(results[1]["sdL"].tolist())

    def test_masked_pixels_are_excluded_when_alpha_is_present(self, tmp_path, rng):
        from coreclean import visualisation
        directory = tmp_path / "cores"
        directory.mkdir()
        image = rng.integers(0, 255, (20, 30, 4), dtype=np.uint8)
        image[..., 3] = 255
        image[:10, :, 3] = 0  # half of every cross-section is masked out
        cv2.imwrite(str(directory / "core.png"), image)
        frame = visualisation.colour_from_composite(str(directory))
        assert np.allclose(frame["nanratio"], 0.5)
