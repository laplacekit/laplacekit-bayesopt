"""`LaplaceDiscreteSurrogate` on tensor features: units, shapes, determinism and joint draws."""

import pytest
import torch

from laplacekit_bayesopt import LaplaceDiscreteSurrogate

from .conftest import FAST, Nets
from .test_collapse import constant


@pytest.fixture
def fitted(data1):
    X, Y = data1
    y = 100.0 + 10.0 * Y[:, 0]  # outcomes far from standardized units

    return LaplaceDiscreteSurrogate(Nets(3, 1)(), X, y, trainer=FAST), X, y


def test_predict_is_in_the_outcomes_units(fitted):
    model, X, y = fitted
    pred = model.predict(X)

    assert pred.mean.shape == pred.std.shape == (12,)
    assert (pred.mean - y).abs().mean() < y.std()
    assert (pred.std > 0).all()


def test_predict_is_the_same_twice(fitted):
    model, X, _ = fitted
    a, b = model.predict(X), model.predict(X)

    assert torch.equal(a.mean, b.mean) and torch.equal(a.std, b.std)


def test_two_outcomes_keep_their_axis(data3):
    X, Y = data3
    model = LaplaceDiscreteSurrogate(Nets(3, 3)(), X, Y, trainer=FAST)

    assert model.predict(X[:5]).mean.shape == (5, 3)
    assert model.sample(X[:5], 4).shape == (4, 5, 3)


def test_sample_is_seeded_and_matches_predict(fitted):
    model, X, _ = fitted
    a = model.sample(X, 400, generator=torch.Generator().manual_seed(0))
    b = model.sample(X, 400, generator=torch.Generator().manual_seed(0))
    pred = model.predict(X)

    assert a.shape == (400, 12)
    assert torch.equal(a, b)
    torch.testing.assert_close(a.mean(0), pred.mean, atol=3 * pred.std.max() / 20, rtol=0)
    torch.testing.assert_close(a.std(0), pred.std, rtol=0.25, atol=0)


def test_small_batches_give_the_same_prediction(fitted):
    model, X, y = fitted
    whole = model.predict(X)
    model.batch_size = 5

    torch.testing.assert_close(model.predict(X).mean, whole.mean)


def test_one_outcome_is_too_few(data1):
    X, Y = data1

    with pytest.raises(ValueError, match="at least 2"):
        LaplaceDiscreteSurrogate(Nets(3, 1)(), X[:1], Y[:1], trainer=FAST)


def test_a_constant_network_warns(data1):
    X, Y = data1

    with pytest.warns(UserWarning, match="LaplaceDiscreteSurrogate: the trained network's mean"):
        LaplaceDiscreteSurrogate(Nets(3, 1)(), X, Y, trainer=constant)


def test_known_noise_needs_outcomes_of_equal_spread(data3):
    X, Y = data3
    Y = (Y - Y.mean(0)) / Y.std(0)

    with pytest.raises(ValueError, match="one noise variance"):
        LaplaceDiscreteSurrogate(
            Nets(3, 3)(), X, Y * torch.tensor([1.0, 10.0, 1.0]), noise=1.0, trainer=FAST
        )

    model = LaplaceDiscreteSurrogate(Nets(3, 3)(), X, 4.0 * Y, noise=1.0, trainer=FAST)
    sigma = model.posterior.likelihood.sigma.reshape(())

    assert (sigma**2 * 16.0).item() == pytest.approx(1.0, rel=1e-5)


def test_inputs_are_prepared_one_chunk_at_a_time(data1):
    X, Y = data1
    calls = []

    class Counting(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = Nets(3, 1)()

        def prepare(self, rows):
            calls.append(len(rows))
            return torch.as_tensor(rows)

        def forward(self, x):
            return self.net(x)

    model = LaplaceDiscreteSurrogate(Counting(), X, Y[:, 0], trainer=FAST, batch_size=4)

    # All 12 at once for the trainer, then in chunks for the constant-network check.
    assert calls == [12, 4, 4, 4]

    calls.clear()
    chunks = model._chunks(X)
    next(chunks)

    assert calls == [4]


def test_known_noise_check_holds_at_small_scales(data3):
    X, Y = data3
    Y = (Y - Y.mean(0)) / Y.std(0) * 1e-9

    with pytest.raises(ValueError, match="one noise variance"):
        LaplaceDiscreteSurrogate(
            Nets(3, 3)().double(),
            X.double(),
            (Y * torch.tensor([1.0, 2.0, 1.0])).double(),
            noise=1e-20,
            trainer=FAST,
        )
