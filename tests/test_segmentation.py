"""Tests for the network definitions and model loading."""
import pytest
import torch

from coreclean import segmentation

PATCH = 32


class TestGetDevice:
    def test_returns_a_torch_device(self):
        assert isinstance(segmentation.get_device(), torch.device)

    def test_agrees_with_cuda_availability(self):
        expected = "cuda" if torch.cuda.is_available() else "cpu"
        assert segmentation.get_device().type == expected


class TestLoadModel:
    def test_returns_the_model_with_the_weights_applied(self, tmp_path):
        # regression: map_location was passed to load_state_dict instead of torch.load, and the
        # function returned load_state_dict's result rather than the model
        source = segmentation.SegNet(kernel_size=3)
        path = tmp_path / "model.pth"
        torch.save(source.state_dict(), str(path))

        loaded = segmentation.load_model(segmentation.SegNet(kernel_size=3), str(path))
        assert isinstance(loaded, torch.nn.Module)
        for a, b in zip(source.state_dict().values(), loaded.state_dict().values()):
            assert torch.equal(a, b)


@pytest.mark.parametrize("kernel_size", [3, 5])
class TestSegNet:
    def test_output_shape_is_two_classes_at_input_resolution(self, kernel_size):
        model = segmentation.SegNet(kernel_size=kernel_size).eval()
        with torch.no_grad():
            out = model(torch.rand(2, 3, PATCH, PATCH))
        assert out.shape == (2, 2, PATCH, PATCH)

    def test_is_differentiable(self, kernel_size):
        model = segmentation.SegNet(kernel_size=kernel_size)
        out = model(torch.rand(1, 3, PATCH, PATCH))
        out.sum().backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


class TestUNet:
    def test_output_shape(self):
        model = segmentation.UNet(in_channels=3, out_channels=2, kernel_size=3).eval()
        with torch.no_grad():
            out = model(torch.rand(1, 3, 64, 64))
        assert out.shape == (1, 2, 64, 64)


class TestGetUpsampleFilter:
    def test_is_square_and_symmetric(self):
        filt = segmentation.get_upsample_filter(4)
        assert filt.shape == (4, 4)
        assert torch.allclose(filt, filt.T)

    def test_peaks_in_the_centre(self):
        filt = segmentation.get_upsample_filter(5)
        assert filt[2, 2] == filt.max()

    def test_runs_without_numpy_in_scope(self):
        # regression: a shadowed earlier definition used np.ogrid with numpy never imported
        assert segmentation.get_upsample_filter(8).shape == (8, 8)


class TestFCN8s:
    def test_output_shape_matches_the_input(self):
        model = segmentation.FCN8s(n_class=2).eval()
        with torch.no_grad():
            out = model(torch.rand(1, 3, 64, 64))
        assert out.shape == (1, 2, 64, 64)
