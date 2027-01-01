"""Maps, streaming pixel metrics, and operating points."""
import numpy as np
import pytest
import torch
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score

from spantrust.post_process.maps import eval_size, smooth_maps, top_mean
from spantrust.post_process.metrics import PixelMetrics, auroc, conformal_threshold, image_metrics


def test_maps_keep_aspect_ratio_constants_and_range():
    assert eval_size((1000, 2000), 512) == (256, 512) and eval_size((700, 700), 512) == (512, 512)
    g = torch.rand(2, 6, 6)
    m = smooth_maps(g, (64, 48))
    assert m.shape == (2, 64, 48) and m.min() >= g.min() - 1e-6 and m.max() <= g.max() + 1e-6
    torch.testing.assert_close(smooth_maps(torch.ones(1, 6, 6), (30, 30)), torch.ones(1, 30, 30))


def test_smoothing_matches_scipy():
    g = torch.rand(1, 32, 32)
    k = np.exp(-np.array([-1.0, 0, 1]) ** 2 / 32)
    k /= k.sum()
    want = ndimage.convolve1d(ndimage.convolve1d(g[0].numpy(), k, 0, mode="mirror"), k, 1, mode="mirror")
    np.testing.assert_allclose(smooth_maps(g, (32, 32))[0].numpy(), want, atol=1e-6)


def test_image_score_is_the_mean_of_the_top_percent():
    assert float(top_mean(torch.arange(1000.0).reshape(1, 20, 50), 0.01)) == pytest.approx(np.arange(990, 1000).mean())


def toy(n=6, h=40, w=30, seed=0):
    rng = np.random.default_rng(seed)
    masks = np.zeros((n, h, w), bool)
    masks[1, 3:9, 4:12] = masks[1, 20:22, 20:22] = masks[2, 10:30, 5:9] = masks[4, 0:3, 0:3] = True
    return np.exp(rng.normal(size=(n, h, w)) + 1.5 * masks).astype(np.float32), masks


def exact_au_pro(maps, masks, limit):
    neg = np.sort(maps[~masks])[::-1]
    regions = []
    for m, s in zip(masks, maps):
        lab, k = ndimage.label(m, np.ones((3, 3)))
        regions += [np.sort(s[lab == i])[::-1] for i in range(1, k + 1)]
    thr = np.unique(maps)[::-1]
    fpr = np.r_[0, np.searchsorted(-neg, -thr, side="right") / neg.size]
    pro = np.r_[0, np.mean([np.searchsorted(-r, -thr, side="right") / r.size for r in regions], 0)]
    keep = fpr <= limit
    return np.trapezoid(np.r_[pro[keep], np.interp(limit, fpr, pro)], np.r_[fpr[keep], limit]) / limit


@pytest.mark.parametrize("scale", [1.0, 0.01, 1e4])
def test_streaming_pixel_metrics_match_exact_values_at_any_score_scale(scale):
    maps, masks = toy()
    maps = maps * np.float32(scale)
    pm = PixelMetrics(1, "cpu")
    for s, m in zip(maps, masks):
        pm.add(torch.from_numpy(s)[None], m)
    got, y = pm.result(0.30), masks.ravel()
    assert got["pixel_auroc"][0] == pytest.approx(roc_auc_score(y, maps.ravel()), abs=2e-4)
    assert got["pixel_ap"][0] == pytest.approx(average_precision_score(y, maps.ravel()), abs=2e-3)
    assert got["au_pro"][0] == pytest.approx(exact_au_pro(maps, masks, 0.30), abs=2e-3)
    assert pm.result(0.05)["au_pro"][0] == pytest.approx(exact_au_pro(maps, masks, 0.05), abs=3e-3)


def test_several_maps_are_independent_and_the_state_can_be_restored():
    maps, masks = toy()
    both = torch.from_numpy(np.stack([maps, 1 / maps], 1))
    whole, half = PixelMetrics(2, "cpu"), PixelMetrics(2, "cpu")
    for i in range(6):
        whole.add(both[i], masks[i])
        half.add(both[i], masks[i])
        half = PixelMetrics.from_state(half.state(), "cpu")
    a, b = whole.result(0.3), half.result(0.3)
    assert a["pixel_auroc"].sum() == pytest.approx(1.0, abs=2e-3)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_many_maps_give_the_same_result_as_one_at_a_time():
    maps, masks = toy()
    scale = torch.linspace(0.5, 2, 35)[:, None, None]  # more maps than one chunk
    many, one = PixelMetrics(35, "cpu"), PixelMetrics(1, "cpu")
    for s, m in zip(torch.from_numpy(maps), masks):
        many.add(s ** scale, m)
        one.add((s ** scale)[20:21], m)
    assert all(many.result(0.3)[k][20] == one.result(0.3)[k][0] for k in ("pixel_auroc", "pixel_ap", "au_pro"))


def test_zero_scores_and_defect_free_data_are_handled():
    pm = PixelMetrics(1, "cpu")
    pm.add(torch.zeros(1, 4, 4), np.zeros((4, 4), bool))
    with pytest.raises(ValueError):
        pm.result(0.3)


def test_scores_above_the_range_are_refused_instead_of_tied():
    with pytest.raises(ValueError, match="range"):
        PixelMetrics(1, "cpu").add(torch.full((1, 4, 4), 1e9), np.ones((4, 4), bool))


def test_conformal_threshold():
    assert conformal_threshold(np.arange(1, 41, dtype=float), 0.95) == 39.0
    assert conformal_threshold(np.arange(1, 11, dtype=float), 0.95) == 10.0


def test_image_metrics_at_a_threshold():
    y, s = np.array([0, 0, 0, 1, 1, 1, 1]), np.array([0.1, 0.2, 0.9, 0.3, 0.8, 0.95, 0.99])
    m = image_metrics(y, s, 0.5)
    assert (m["fp"], m["fn"]) == (1, 1) and m["accuracy"] == pytest.approx(5 / 7)
    assert m["precision"] == m["recall"] == m["f1"] == pytest.approx(3 / 4)
    assert m["image_auroc"] == pytest.approx(roc_auc_score(y, s))
    assert m["image_ap"] == pytest.approx(average_precision_score(y, s))
    none = image_metrics(y, s, 5.0)
    assert none["precision"] == none["recall"] == none["f1"] == 0
