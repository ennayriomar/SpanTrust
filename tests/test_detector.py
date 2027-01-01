"""The two subspaces and the normalised sum."""
import numpy as np
import pytest
import torch
from sklearn.decomposition import PCA

from spantrust.core.detector import fit, upsample2
from spantrust.core.subspace import Moments, fit_subspace


def tokens(n, dim=12, rank=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    basis = torch.randn(rank, dim, generator=torch.Generator().manual_seed(99))
    return torch.randn(n, rank, generator=g) @ basis * 3 + 0.1 * torch.randn(n, dim, generator=g) + 2


def views(count=3, seed=0):
    return [(tokens(16, seed=seed + 2 * i).view(1, 4, 4, -1), tokens(64, seed=seed + 2 * i + 1).view(1, 8, 8, -1))
            for i in range(count)]


@pytest.mark.parametrize("ev", [0.5, 0.99, 0.9999])
def test_the_subspace_matches_scikit_learn(ev):
    x, q = tokens(500), tokens(50, seed=1)
    sub = fit_subspace(Moments.of(x), ev)
    pca = PCA(sub.rank).fit(x.double().numpy())
    assert pca.explained_variance_ratio_.sum() >= ev > pca.explained_variance_ratio_[:-1].sum()
    want = ((q.double().numpy() - pca.inverse_transform(pca.transform(q.double().numpy()))) ** 2).sum(1)
    np.testing.assert_allclose(sub.residual(q.double()).numpy(), want, rtol=1e-6)


def test_the_normaliser_is_the_mean_residual_of_the_support_tokens():
    x = tokens(500).double()
    sub = fit_subspace(Moments.of(x), 0.9)
    assert float(sub.residual(x).mean()) == pytest.approx(float(sub.energy), rel=1e-9)
    assert float(sub.normalised(x).mean()) == pytest.approx(1.0, rel=1e-9)


def test_moments_of_parts_add_up():
    x = tokens(100)
    whole, parts = Moments.of(x), Moments.of(x[:30]) + Moments.of(x[30:])
    assert whole.n == parts.n
    torch.testing.assert_close(whole.second, parts.second)


def test_the_map_is_the_sum_of_both_normalised_residuals():
    model = fit(views())
    (c, d), = views(1, seed=50)
    want = upsample2(model.score(c, d, "context")) + model.score(c, d, "detail")
    assert model.score(c, d).shape == (1, 8, 8)
    torch.testing.assert_close(model.score(c, d), want)


def test_the_scale_of_the_features_does_not_matter():
    support, (query,) = views(), views(1, seed=50)
    scaled = fit([(c, 7 * d) for c, d in support])
    torch.testing.assert_close(scaled.score(query[0], 7 * query[1]), fit(support).score(*query), rtol=1e-3, atol=1e-4)


def test_an_unusual_token_gets_the_highest_score_at_its_place():
    model, (query,) = fit(views()), views(1, seed=50)
    query[1][0, 5, 2] += 10 * torch.randn(12)
    assert int(model.score(*query).argmax()) == 5 * 8 + 2


def test_the_cache_of_nested_supports_changes_nothing():
    cache, v, (q,) = {}, views(4), views(1, seed=50)
    fit(v[:2], cache=cache)
    assert torch.equal(fit(v, cache=cache).score(*q), fit(v).score(*q))


def test_wrong_shapes_and_views_are_refused():
    model, (q,) = fit(views()), views(1)
    with pytest.raises(ValueError):
        model.score(q[0], q[1][:, :4])
    with pytest.raises(ValueError):
        model.score(*q, view="neither")
