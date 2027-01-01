"""The image score over several tail sizes."""
import numpy as np
import pytest
import torch

from spantrust.core.image_score import tail_means, tail_score, tail_sizes


def test_sizes_are_powers_of_four_up_to_a_quarter_of_the_grid_side():
    assert tail_sizes(96, 96) == [1, 4, 16, 64, 256]
    assert tail_sizes(8, 40) == [1, 4] and tail_sizes(2, 2) == [1]


def test_the_score_equals_a_direct_computation():
    g = np.random.default_rng(0).gamma(2.0, size=(3, 16, 20))
    want = np.array([[np.sort(x.ravel())[-n:].mean() for n in (1, 4, 16)] for x in g])
    np.testing.assert_allclose(tail_means(torch.from_numpy(g)).numpy(), want, rtol=1e-12)
    np.testing.assert_allclose(tail_score(torch.from_numpy(g)).numpy(), np.log(want).mean(1), rtol=1e-12)


def test_the_place_of_the_largest_tokens_does_not_matter():
    g = torch.ones(2, 64, 64)
    g[0, 20:24, 20:24] = 5
    g[1, ::16, ::16] = 5
    s = tail_score(g)
    assert torch.allclose(s[0], s[1])


@pytest.mark.parametrize("bad", [torch.ones(4, 4), torch.full((1, 8, 8), float("nan")), -torch.ones(1, 8, 8)])
def test_invalid_grids_are_refused(bad):
    with pytest.raises(ValueError):
        tail_score(bad)
