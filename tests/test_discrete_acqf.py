"""Acquisitions over a set of candidates: direction, and batches of distinct candidates."""

import pytest
import torch

from laplacekit_bayesopt import LaplaceDiscreteSurrogate, Prediction
from laplacekit_bayesopt.discrete_acqf import (
    expected_improvement,
    thompson_batch,
    thompson_sampling,
    upper_confidence_bound,
)

from .conftest import FAST, Nets

PRED = Prediction(mean=torch.tensor([0.0, 1.0, 2.0]), std=torch.tensor([1.0, 0.5, 0.1]))
FLIPPED = Prediction(mean=-PRED.mean, std=PRED.std)


def test_minimizing_is_maximizing_the_negation():
    torch.testing.assert_close(
        expected_improvement(PRED, best=1.0, maximize=False),
        expected_improvement(FLIPPED, best=-1.0),
    )
    torch.testing.assert_close(
        upper_confidence_bound(PRED, maximize=False), upper_confidence_bound(FLIPPED)
    )


def test_expected_improvement_favors_the_better_mean():
    assert expected_improvement(PRED, best=1.0).argmax() == 2
    assert expected_improvement(PRED, best=1.0, maximize=False).argmax() == 0


@pytest.fixture
def model(data1):
    X, Y = data1

    return LaplaceDiscreteSurrogate(Nets(3, 1)(), X, Y, trainer=FAST), torch.rand(30, 3)


def test_thompson_batch_gives_distinct_seeded_picks(model):
    surrogate, candidates = model
    a = thompson_batch(surrogate, candidates, 6, generator=torch.Generator().manual_seed(0))
    b = thompson_batch(surrogate, candidates, 6, generator=torch.Generator().manual_seed(0))

    assert a.shape == (6,)
    assert len(set(a.tolist())) == 6
    assert torch.equal(a, b)


def test_a_batch_of_one_is_thompson_sampling(model):
    surrogate, candidates = model
    batch = thompson_batch(surrogate, candidates, 1, generator=torch.Generator().manual_seed(1))
    scores = thompson_sampling(surrogate, candidates, generator=torch.Generator().manual_seed(1))

    assert batch.item() == scores.argmax().item()


def test_a_batch_can_take_the_whole_pool(model):
    surrogate, candidates = model

    assert sorted(thompson_batch(surrogate, candidates[:4], 4).tolist()) == [0, 1, 2, 3]

    with pytest.raises(ValueError, match="q must be between 1"):
        thompson_batch(surrogate, candidates[:4], 5)


def test_thompson_batch_needs_one_outcome(data3):
    X, Y = data3
    surrogate = LaplaceDiscreteSurrogate(Nets(3, 3)(), X, Y, trainer=FAST)

    with pytest.raises(ValueError, match="needs one outcome"):
        thompson_batch(surrogate, X, 2)
