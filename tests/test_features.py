"""Two-scale features, support views and image loading."""
import numpy as np
import pytest
import torch
from PIL import Image

from spantrust.core.backbone import TinyRandom, build_backbone
from spantrust.core.features import join_windows, split_windows, two_scale_tokens
from spantrust.data.images import dihedral_views, load_scales


def test_windows_split_and_join_are_inverse():
    x = torch.arange(2 * 3 * 8 * 12, dtype=torch.float32).view(2, 3, 8, 12)
    w = split_windows(x)
    assert w.shape == (8, 3, 4, 6) and torch.equal(w[1], x[0, :, :4, 6:]) and torch.equal(w[2], x[0, :, 4:, :6])
    assert torch.equal(join_windows(w.permute(0, 2, 3, 1)).permute(0, 3, 1, 2), x)


def test_detail_tokens_describe_the_same_place_as_the_context_token():
    backbone = lambda x: x.unfold(2, 16, 16).unfold(3, 16, 16).mean((-1, -2)).permute(0, 2, 3, 1)  # noqa: E731
    small = torch.rand(3, 3, 64, 64)
    large = small.repeat_interleave(2, 2).repeat_interleave(2, 3)
    c, f = two_scale_tokens(backbone, small, large, batch=4)
    assert c.shape == (3, 4, 4, 3) and f.shape == (3, 8, 8, 3)
    pooled = f.view(3, 4, 2, 4, 2, 3).mean((2, 4))
    assert torch.allclose(pooled, c, atol=1e-6)


def test_the_batch_size_does_not_change_the_tokens():
    backbone = TinyRandom("cpu")
    small, large = torch.randn(3, 3, 32, 32), torch.randn(3, 3, 64, 64)
    a, b = two_scale_tokens(backbone, small, large, batch=1), two_scale_tokens(backbone, small, large, batch=7)
    assert all(torch.allclose(x, y, atol=1e-5) for x, y in zip(a, b))


def test_the_large_image_must_be_twice_the_small_one():
    with pytest.raises(ValueError):
        two_scale_tokens(TinyRandom("cpu"), torch.zeros(1, 3, 32, 32), torch.zeros(1, 3, 32, 64), batch=2)


def test_eight_distinct_views_start_with_the_image_itself():
    x = torch.arange(9.0).view(1, 3, 3)
    views = [v(x) for v in dihedral_views()]
    assert torch.equal(views[0], x) and len({tuple(v.flatten().tolist()) for v in views}) == 8


def test_loading_gives_both_scales_of_one_image(tmp_path):
    a = np.random.default_rng(0).integers(0, 255, (40, 60, 3), dtype=np.uint8)
    Image.fromarray(a).save(tmp_path / "x.png")
    small, large, size = load_scales(tmp_path / "x.png", 32)
    assert small.shape == (3, 32, 32) and large.shape == (3, 64, 64) and size == (40, 60)
    assert abs(float(small.mean() - large.mean())) < 0.05


def test_unknown_backbone_and_missing_weights_are_refused(tmp_path):
    with pytest.raises(ValueError):
        build_backbone("resnet", None, "cpu")
    with pytest.raises(SystemExit):
        build_backbone("dinov3_vitb16", tmp_path / "none.safetensors", "cpu")


def test_the_backbone_averages_exactly_the_chosen_blocks():
    """The real architecture with random weights: compared with the outputs of the blocks, prefix tokens removed."""
    import timm
    from spantrust.core.backbone import DINOV3_VITB16, DINOv3ViTB16
    torch.manual_seed(0)
    net = object.__new__(DINOv3ViTB16)  # without the weight file
    net.model = timm.create_model(DINOV3_VITB16["timm"], pretrained=False, num_classes=0, dynamic_img_size=True).eval()
    net.device, net.dtype, net.span = torch.device("cpu"), torch.float32, (2, 9)
    seen = {}
    for i, block in enumerate(net.model.blocks):
        block.register_forward_hook(lambda _m, _x, out, i=i: seen.__setitem__(i, out[:, net.prefix:]))
    x = torch.randn(2, 3, 64, 96)
    got = net(x)
    assert sorted(seen) == list(range(10))  # blocks after the last one needed are not run
    want = torch.stack([seen[i] for i in range(2, 10)]).mean(0).reshape(2, 4, 6, 768)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    first, last = net.spans(x, [(0, 0), (4, 11)])
    torch.testing.assert_close(first, seen[0].reshape(2, 4, 6, 768))
    torch.testing.assert_close(last, torch.stack([seen[i] for i in range(4, 12)]).mean(0).reshape(2, 4, 6, 768),
                               rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        net(torch.randn(1, 3, 60, 96))
