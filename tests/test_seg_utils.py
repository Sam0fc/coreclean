"""Tests for the IoU metric, the dataset and the LAB colour augmentations."""
import cv2
import numpy as np
import pytest
import torch

from coreclean import seg_utils

from .helpers import CLUSTER_1_LAB, CLUSTER_2_LAB, lab_to_opencv

PATCH = 8


def logits_for(mask):
    """logits whose argmax is `mask`, i.e. class 1 where the mask is 1"""
    mask = torch.as_tensor(mask, dtype=torch.float32)
    return torch.stack([1 - mask, mask], dim=1)


def gt_mask(disturbed_rows=0, n=1):
    """ground truth masks: 1 is undisturbed sediment, 0 is disturbance"""
    mask = torch.ones(n, PATCH, PATCH)
    mask[:, :disturbed_rows, :] = 0
    return mask


class TestIoUmetric:
    def test_perfect_prediction_scores_one(self):
        gt = gt_mask(disturbed_rows=4)
        assert seg_utils.IoUmetric(logits_for(gt), gt).item() == pytest.approx(1.0, abs=1e-4)

    def test_clean_patch_predicted_clean_scores_one(self):
        # regression: union was 0 so the score was 0/1e-6 = 0, and a perfect prediction on a
        # patch with no disturbance dragged the batch mean down
        gt = gt_mask(disturbed_rows=0)
        assert seg_utils.IoUmetric(logits_for(gt), gt).item() == pytest.approx(1.0, abs=1e-4)

    def test_missing_all_the_disturbance_scores_zero(self):
        gt = gt_mask(disturbed_rows=4)
        pred = logits_for(gt_mask(disturbed_rows=0))
        assert seg_utils.IoUmetric(pred, gt).item() == pytest.approx(0.0, abs=1e-4)

    def test_false_positive_on_a_clean_patch_scores_zero(self):
        gt = gt_mask(disturbed_rows=0)
        pred = logits_for(gt_mask(disturbed_rows=2))
        assert seg_utils.IoUmetric(pred, gt).item() == pytest.approx(0.0, abs=1e-4)

    def test_half_overlap_scores_one_half(self):
        gt = gt_mask(disturbed_rows=4)
        pred = logits_for(gt_mask(disturbed_rows=2))
        assert seg_utils.IoUmetric(pred, gt).item() == pytest.approx(0.5, abs=1e-4)

    def test_measures_disturbance_not_undisturbed_sediment(self):
        # one row of 8 disturbed; predicting it exactly is IoU 1.0 on disturbance, whereas IoU on
        # the undisturbed class would be ~1.0 for almost any prediction, so use a bad prediction
        gt = gt_mask(disturbed_rows=1)
        pred = logits_for(gt_mask(disturbed_rows=0))
        iou = seg_utils.IoUmetric(pred, gt).item()
        assert iou == pytest.approx(0.0, abs=1e-4), "a total miss on the minority class must score 0"

    def test_batch_mean_of_clean_and_disturbed_patches(self):
        gt = torch.cat([gt_mask(0, n=6), gt_mask(4, n=2)])
        assert seg_utils.IoUmetric(logits_for(gt), gt).item() == pytest.approx(1.0, abs=1e-4)


class TestIoUloss:
    def test_is_finite_on_a_clean_patch(self):
        # -log(IoU) was +inf when a clean patch scored 0
        gt = gt_mask(disturbed_rows=0)
        loss = seg_utils.IoUloss()(logits_for(gt), gt)
        assert torch.isfinite(loss)

    def test_is_zero_for_a_perfect_prediction(self):
        gt = gt_mask(disturbed_rows=4)
        assert seg_utils.IoUloss()(logits_for(gt), gt).item() == pytest.approx(0.0, abs=1e-4)

    def test_grows_as_the_prediction_worsens(self):
        gt = gt_mask(disturbed_rows=4)
        good = seg_utils.IoUloss()(logits_for(gt_mask(disturbed_rows=3)), gt)
        bad = seg_utils.IoUloss()(logits_for(gt_mask(disturbed_rows=1)), gt)
        assert bad > good


class TestReplaceAlphaChannel:
    def test_keeps_rgb_and_swaps_in_the_new_alpha(self):
        image = torch.rand(4, PATCH, PATCH)
        alpha = torch.zeros(PATCH, PATCH)
        out = seg_utils.replace_alpha_channel(image, alpha)
        assert out.shape == (4, PATCH, PATCH)
        assert torch.equal(out[:3], image[:3])
        assert torch.equal(out[3], alpha)

    def test_accepts_an_already_channelled_alpha(self):
        image = torch.rand(4, PATCH, PATCH)
        alpha = torch.zeros(1, PATCH, PATCH)
        assert seg_utils.replace_alpha_channel(image, alpha).shape == (4, PATCH, PATCH)


def solid_rgb_tensor(lab_opencv):
    """a solid-colour RGB tensor, (C, H, W) in 0..1, with the given 8-bit OpenCV LAB value"""
    lab = np.zeros((PATCH, PATCH, 3), np.uint8) + np.array(lab_opencv, np.uint8)
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return torch.from_numpy(rgb.astype(np.float32) / 255).permute(2, 0, 1)


def mean_lab_of(tensor):
    """the mean 8-bit OpenCV LAB value of an RGB (C, H, W) tensor in 0..1"""
    rgb = (tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32).mean(axis=(0, 1))


class TestRandomLABColorTransform:
    def test_is_a_near_identity_when_no_shift_is_drawn(self, monkeypatch):
        # all three branches are gated on random() > 0.5
        monkeypatch.setattr(seg_utils.random, "random", lambda: 0.0)
        source = solid_rgb_tensor(lab_to_opencv(*CLUSTER_1_LAB))
        out = seg_utils.RandomLABColorTransform()(source)
        assert np.allclose(mean_lab_of(out), mean_lab_of(source), atol=2.0)

    def test_a_round_trip_with_no_shift_keeps_the_colour(self, monkeypatch):
        monkeypatch.setattr(seg_utils.random, "random", lambda: 0.0)
        red = torch.zeros(3, PATCH, PATCH)
        red[0] = 1.0
        out = seg_utils.RandomLABColorTransform()(red)
        assert out[0].mean() > 0.5, "red channel should stay red"
        assert out[2].mean() < 0.2, "red must not come back as blue"

    def test_an_a_shift_moves_only_the_a_channel(self, monkeypatch):
        # regression: BGR2LAB/LAB2BGR on RGB input put the shift on a mirrored axis, which leaked
        # roughly -23 into b* and -5 into L* for a nominal +20 on a*. A no-shift round trip cannot
        # detect this, because either consistent pair of conversions is self-inverse.
        monkeypatch.setattr(seg_utils.random, "random", lambda: 1.0)
        monkeypatch.setattr(seg_utils.random, "gauss", lambda mu, sigma: sigma)
        grey = torch.full((3, PATCH, PATCH), 0.5)
        transform = seg_utils.RandomLABColorTransform(lightness_shift=0.0, a_shift=20.0,
                                                     b_shift=0.0, noise_fraction=1.0)
        delta = mean_lab_of(transform(grey)) - mean_lab_of(grey)
        assert delta[1] > 15.0, f"a* moved by {delta[1]}, expected about +20"
        assert abs(delta[0]) < 3.0, f"L* leaked by {delta[0]}"
        assert abs(delta[2]) < 3.0, f"b* leaked by {delta[2]}"

    def test_shift_is_in_lab_units_not_scaled_by_255(self, monkeypatch):
        # regression: shift_A * 255 applied a shift ~250x larger than a_shift documents
        monkeypatch.setattr(seg_utils.random, "random", lambda: 1.0)
        monkeypatch.setattr(seg_utils.random, "gauss", lambda mu, sigma: sigma)
        source = solid_rgb_tensor(lab_to_opencv(*CLUSTER_1_LAB))
        out = seg_utils.RandomLABColorTransform(a_shift=1.0, noise_fraction=1.0)(source)
        delta_a = mean_lab_of(out)[1] - mean_lab_of(source)[1]
        assert abs(delta_a) < 5.0, f"a* moved by {delta_a}, expected about 1"

    def test_output_shape_and_range(self):
        source = solid_rgb_tensor(lab_to_opencv(*CLUSTER_1_LAB))
        out = seg_utils.RandomLABColorTransform()(source)
        assert out.shape == source.shape
        assert out.min() >= 0.0 and out.max() <= 1.0


class TestSwitchClusterTransform:
    # The real defaults sit only ~3.3 LAB units apart, which is the same order as the error from
    # round-tripping uint8 RGB through LAB. These synthetic clusters are far enough apart that a
    # correct switch is unambiguous; the defaults are exercised separately below.
    LOW = (30.0, -10.0, -10.0)
    HIGH = (70.0, 10.0, 10.0)

    @pytest.fixture
    def transform(self):
        return seg_utils.SwitchClusterTransform(
            cluster1=lab_to_opencv(*self.LOW),
            cluster2=lab_to_opencv(*self.HIGH),
            cluster_size=8.0,
        )

    def assert_lands_on(self, out, target_lab, origin_lab):
        to_target = np.linalg.norm(mean_lab_of(out) - np.array(lab_to_opencv(*target_lab)))
        to_origin = np.linalg.norm(mean_lab_of(out) - np.array(lab_to_opencv(*origin_lab)))
        assert to_target < to_origin, f"{to_target} from the target but {to_origin} from the origin"
        assert to_target < 8.0, f"landed {to_target} from the target cluster"

    def test_a_patch_on_cluster_one_lands_on_cluster_two(self, transform, monkeypatch):
        # regression: an unconditional extra shift overshot to C2 + (C2 - C1)
        monkeypatch.setattr(seg_utils.random, "random", lambda: 1.0)
        out = transform(solid_rgb_tensor(lab_to_opencv(*self.LOW)))
        self.assert_lands_on(out, self.HIGH, self.LOW)

    def test_a_patch_on_cluster_two_lands_on_cluster_one(self, transform, monkeypatch):
        # regression: the two shifts cancelled here, making the transform a silent no-op
        monkeypatch.setattr(seg_utils.random, "random", lambda: 1.0)
        out = transform(solid_rgb_tensor(lab_to_opencv(*self.HIGH)))
        self.assert_lands_on(out, self.LOW, self.HIGH)

    def test_does_not_overshoot_past_the_target_cluster(self, transform, monkeypatch):
        # the old double shift landed a full inter-cluster hop beyond cluster 2
        monkeypatch.setattr(seg_utils.random, "random", lambda: 1.0)
        out = transform(solid_rgb_tensor(lab_to_opencv(*self.LOW)))
        low, high = np.array(lab_to_opencv(*self.LOW)), np.array(lab_to_opencv(*self.HIGH))
        overshoot = high + (high - low)
        assert np.linalg.norm(mean_lab_of(out) - high) < np.linalg.norm(mean_lab_of(out) - overshoot)

    def test_a_patch_near_neither_cluster_is_left_alone(self, transform, monkeypatch):
        monkeypatch.setattr(seg_utils.random, "random", lambda: 1.0)
        source = solid_rgb_tensor(lab_to_opencv(95.0, 40.0, 45.0))
        out = transform(source)
        assert np.allclose(mean_lab_of(out), mean_lab_of(source), atol=3.0)

    def test_does_nothing_when_no_shift_is_drawn(self, transform, monkeypatch):
        monkeypatch.setattr(seg_utils.random, "random", lambda: 0.0)
        source = solid_rgb_tensor(lab_to_opencv(*self.LOW))
        assert np.allclose(mean_lab_of(transform(source)), mean_lab_of(source), atol=3.0)

    def test_dark_pixels_do_not_wrap_to_white(self, transform, monkeypatch):
        # regression: a bare .astype(uint8) turned a negative L into a bright value
        monkeypatch.setattr(seg_utils.random, "random", lambda: 1.0)
        source = solid_rgb_tensor(lab_to_opencv(*self.HIGH))  # shifts down to LOW
        source[:, 0, 0] = 0.0  # a black pixel, as a void or crack would be
        out = transform(source)
        assert out[:, 0, 0].max() < 0.25, "a black pixel must not come back bright"

    def test_default_clusters_switch_in_the_expected_direction(self, monkeypatch):
        monkeypatch.setattr(seg_utils.random, "random", lambda: 1.0)
        transform = seg_utils.SwitchClusterTransform(
            cluster1=lab_to_opencv(*CLUSTER_1_LAB),
            cluster2=lab_to_opencv(*CLUSTER_2_LAB),
            cluster_size=4.0,
        )
        source = solid_rgb_tensor(lab_to_opencv(*CLUSTER_1_LAB))
        delta = mean_lab_of(transform(source)) - mean_lab_of(source)
        expected = np.array(lab_to_opencv(*CLUSTER_2_LAB)) - np.array(lab_to_opencv(*CLUSTER_1_LAB))
        assert np.dot(delta, expected) > 0, "shifted away from cluster 2 rather than toward it"


class TestRandomFlip:
    def test_flips_when_the_draw_succeeds(self, monkeypatch):
        monkeypatch.setattr(seg_utils.random, "random", lambda: 0.0)
        image = torch.arange(2 * 4 * 4, dtype=torch.float32).reshape(2, 4, 4)
        assert torch.equal(seg_utils.RandomFlip(p=1.0)(image), torch.flip(image, [1]))

    def test_leaves_the_image_alone_when_the_draw_fails(self, monkeypatch):
        monkeypatch.setattr(seg_utils.random, "random", lambda: 1.0)
        image = torch.arange(2 * 4 * 4, dtype=torch.float32).reshape(2, 4, 4)
        assert torch.equal(seg_utils.RandomFlip(p=0.0)(image), image)


class TestCustomImageDataset:
    @pytest.fixture
    def patch_dir(self, tmp_path):
        for i in (1, 2, 10):
            image = np.full((PATCH, PATCH, 4), 120, np.uint8)
            image[..., 3] = 255 if i != 2 else 0  # patch 2 is entirely disturbance
            cv2.imwrite(str(tmp_path / f"patch{i}.png"), image)
        (tmp_path / "notes.txt").write_text("ignored")
        return tmp_path

    def test_only_picks_up_image_files(self, patch_dir):
        assert len(seg_utils.CustomImageDataset(str(patch_dir))) == 3

    def test_splits_rgb_from_the_alpha_mask(self, patch_dir):
        img_rgb, mask = seg_utils.CustomImageDataset(str(patch_dir))[0]
        assert img_rgb.shape == (3, PATCH, PATCH)
        assert mask.shape == (PATCH, PATCH)

    def test_mask_is_binary_with_one_for_undisturbed(self, patch_dir):
        dataset = seg_utils.CustomImageDataset(str(patch_dir))
        masks = {dataset.image_files[i]: dataset[i][1] for i in range(len(dataset))}
        assert masks["patch1.png"].unique().tolist() == [1.0]
        assert masks["patch2.png"].unique().tolist() == [0.0]

    def test_ordering_is_deterministic(self, patch_dir):
        first = seg_utils.CustomImageDataset(str(patch_dir)).image_files
        second = seg_utils.CustomImageDataset(str(patch_dir)).image_files
        assert first == second == sorted(first)

    def test_colour_transform_is_applied_to_rgb_only(self, patch_dir):
        dataset = seg_utils.CustomImageDataset(str(patch_dir), color_transform=lambda x: x * 0)
        img_rgb, mask = dataset[0]
        assert img_rgb.abs().sum() == 0
        assert mask.sum() > 0, "the mask must not be touched by a colour transform"
