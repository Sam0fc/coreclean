"""Tests for the inference pipeline: model setup, batching and resume behaviour."""
import os

import cv2
import numpy as np
import pytest
import torch

from coreclean import pipeline

PATCH = 32


@pytest.fixture
def patches_dir(tmp_path, rng):
    """a directory of RGBA patches, named the way make_patches names them"""
    directory = tmp_path / "PATCHES"
    directory.mkdir()
    for i in range(5):
        image = rng.integers(0, 255, (PATCH, PATCH, 4), dtype=np.uint8)
        image[..., 3] = 255
        cv2.imwrite(str(directory / f"core.png-{i}.png"), image)
    return directory


class TestSetupModel:
    def test_returns_the_model_in_eval_mode(self, model_file):
        # regression: BatchNorm stayed in training mode, so predictions depended on batch contents
        model = pipeline.setup_model(kernel_size=3, model_path=str(model_file))
        assert not model.training

    def test_predictions_do_not_depend_on_the_rest_of_the_batch(self, model_file, rng):
        model = pipeline.setup_model(kernel_size=3, model_path=str(model_file))
        one = torch.from_numpy(rng.random((1, 3, PATCH, PATCH)).astype(np.float32))
        padding = torch.from_numpy(rng.random((3, 3, PATCH, PATCH)).astype(np.float32))
        with torch.no_grad():
            alone = model(one)
            batched = model(torch.cat([one, padding]))[:1]
        assert torch.allclose(alone, batched, atol=1e-5)


class TestSetupDataLoader:
    def test_evaluation_returns_the_dataset_alongside_the_loader(self, patches_dir):
        loader, dataset = pipeline.setup_data_loader(str(patches_dir), batch_size=2, evaluation=True)
        assert len(dataset) == 5
        assert len(list(loader)) == 3

    def test_evaluation_order_matches_the_sorted_file_list(self, patches_dir):
        loader, dataset = pipeline.setup_data_loader(str(patches_dir), batch_size=2, evaluation=True)
        assert dataset.image_files == sorted(dataset.image_files)

    def test_training_split_covers_the_dataset(self, patches_dir):
        train, test = pipeline.setup_data_loader(str(patches_dir), batch_size=1,
                                                test_train_split=0.6, evaluation=False)
        assert len(train.dataset) + len(test.dataset) == 5


class TestRunModel:
    def test_writes_one_output_per_patch(self, patches_dir, model_file, tmp_path):
        save_path = tmp_path / "PATCHRESULT"
        pipeline.run_model(patches_path=str(patches_dir), save_path=str(save_path),
                           model_path=str(model_file), kernel_size=3, batch_size=2)
        assert sorted(os.listdir(save_path)) == sorted(os.listdir(patches_dir))

    def test_creates_the_save_directory(self, patches_dir, model_file, tmp_path):
        save_path = tmp_path / "does" / "not" / "exist"
        pipeline.run_model(patches_path=str(patches_dir), save_path=str(save_path),
                           model_path=str(model_file), kernel_size=3, batch_size=2)
        assert len(os.listdir(save_path)) == 5

    def test_greyscale_output_also_covers_every_patch(self, patches_dir, model_file, tmp_path):
        save_path = tmp_path / "ERRORPATCH"
        pipeline.run_model(patches_path=str(patches_dir), save_path=str(save_path),
                           model_path=str(model_file), kernel_size=3, batch_size=2,
                           output_greyscale=True)
        assert len(os.listdir(save_path)) == 5

    def test_resume_completes_a_partially_written_batch(self, patches_dir, model_file, tmp_path):
        # regression: the skip test looked only at the first file of the batch, so a run
        # interrupted mid-batch left the remainder unwritten on every later attempt
        save_path = tmp_path / "PATCHRESULT"
        save_path.mkdir()
        names = sorted(os.listdir(patches_dir))
        # simulate a crash after the first file of the first batch of 2
        cv2.imwrite(str(save_path / names[0]), np.zeros((PATCH, PATCH, 4), np.uint8))

        pipeline.run_model(patches_path=str(patches_dir), save_path=str(save_path),
                           model_path=str(model_file), kernel_size=3, batch_size=2)
        assert sorted(os.listdir(save_path)) == names

    def test_a_complete_run_is_skipped_on_the_second_pass(self, patches_dir, model_file, tmp_path):
        save_path = tmp_path / "PATCHRESULT"
        pipeline.run_model(patches_path=str(patches_dir), save_path=str(save_path),
                           model_path=str(model_file), kernel_size=3, batch_size=2)
        stamps = {f: os.path.getmtime(save_path / f) for f in os.listdir(save_path)}

        pipeline.run_model(patches_path=str(patches_dir), save_path=str(save_path),
                           model_path=str(model_file), kernel_size=3, batch_size=2)
        assert {f: os.path.getmtime(save_path / f) for f in os.listdir(save_path)} == stamps

    def test_output_patches_keep_their_size_and_channels(self, patches_dir, model_file, tmp_path):
        save_path = tmp_path / "PATCHRESULT"
        pipeline.run_model(patches_path=str(patches_dir), save_path=str(save_path),
                           model_path=str(model_file), kernel_size=3, batch_size=2)
        out = cv2.imread(str(save_path / sorted(os.listdir(save_path))[0]), cv2.IMREAD_UNCHANGED)
        assert out.shape == (PATCH, PATCH, 4)
