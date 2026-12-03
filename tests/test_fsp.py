import pytest
import torch
from gpytorch.kernels import (
    LinearKernel,
    MaternKernel,
    PeriodicKernel,
    RBFKernel,
    ScaleKernel,
)

import laplacekit as lk
from laplacekit_bayesopt import FSPLaplace, LaplaceBoTorchSurrogate
from laplacekit_bayesopt.fsp import to_lk_kernel

from .conftest import Nets


def _set(kernel, **values):
    for name, value in values.items():
        setattr(kernel, name, value)
    return kernel


def _kernels():
    return {
        "rbf": _set(RBFKernel(), lengthscale=0.3),
        "rbf-ard": _set(RBFKernel(ard_num_dims=2), lengthscale=torch.tensor([[0.2, 0.7]])),
        "matern12": _set(MaternKernel(nu=0.5), lengthscale=0.4),
        "matern32-ard": _set(
            MaternKernel(nu=1.5, ard_num_dims=2), lengthscale=torch.tensor([[0.3, 0.5]])
        ),
        "matern52": _set(MaternKernel(nu=2.5), lengthscale=0.6),
        "periodic": _set(PeriodicKernel(), period_length=0.3, lengthscale=0.7),
        "scale": _set(ScaleKernel(_set(RBFKernel(), lengthscale=0.3)), outputscale=2.5),
        "sum": _set(ScaleKernel(_set(PeriodicKernel(), period_length=0.2)), outputscale=0.4)
        + _set(ScaleKernel(_set(RBFKernel(), lengthscale=0.5)), outputscale=1.7),
        "product": _set(ScaleKernel(_set(RBFKernel(), lengthscale=0.5)), outputscale=1.3)
        * _set(PeriodicKernel(), period_length=0.25, lengthscale=0.9),
        "scaled-sum": _set(ScaleKernel(RBFKernel() + MaternKernel(nu=0.5)), outputscale=3.0),
    }


@pytest.mark.parametrize("name", list(_kernels()))
def test_converted_kernel_has_the_same_gram_matrix(name):
    kernel = _kernels()[name].double()
    X = torch.rand(7, 2, dtype=torch.float64)
    Z = torch.rand(5, 2, dtype=torch.float64)

    with torch.no_grad():
        want = kernel(X, Z).to_dense()

    torch.testing.assert_close(to_lk_kernel(kernel)(X, Z), want)


@pytest.mark.parametrize(
    "kernel",
    [
        LinearKernel(),
        RBFKernel(active_dims=torch.tensor([0])),
        RBFKernel(batch_shape=torch.Size([2])),
        PeriodicKernel(ard_num_dims=2),
    ],
)
def test_unsupported_kernels_raise(kernel):
    with pytest.raises(ValueError, match="FSPLaplace"):
        to_lk_kernel(kernel)


@pytest.mark.parametrize(
    "options",
    [
        {"epochs": 0},
        {"lr": -1.0},
        {"train_context": 0},
        {"posterior_context": 0},
        {"rank": 0},
        {"rank": 11, "posterior_context": 10},
        {"jitter": 0.0},
        {"restarts": 0},
        {"noise": None},
        {"noise": -1.0},
        {"context_bounds": (1.0, 0.0)},
    ],
)
def test_bad_options_raise(options):
    with pytest.raises(ValueError, match="FSPLaplace"):
        FSPLaplace(**{"kernel": RBFKernel(), **options})


FAST = {"epochs": 20, "train_context": 16, "posterior_context": 64, "rank": 16, "restarts": 2}


@pytest.fixture
def data():
    torch.manual_seed(0)
    X = torch.rand(12, 1, dtype=torch.float64)
    Y = torch.sin(6 * X)
    return X, Y


def _net():
    return torch.nn.Sequential(
        torch.nn.Linear(1, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)
    ).double()


def test_the_trainer_tunes_the_kernel_and_fixes_the_noise(data):
    X, Y = data
    kernel = ScaleKernel(RBFKernel()).double()
    grid = torch.linspace(0, 1, 5, dtype=torch.float64).unsqueeze(-1)
    before = to_lk_kernel(kernel)(grid, grid)
    model = LaplaceBoTorchSurrogate(_net(), X, Y, trainer=FSPLaplace(kernel=kernel, **FAST))
    post = model.laplace_posterior

    assert isinstance(post, lk.gp.FSPPosterior)
    assert model.noise_variance.item() == pytest.approx(1e-3 * Y.var().item(), rel=1e-6)
    # The given kernel is copied, not tuned in place.
    torch.testing.assert_close(to_lk_kernel(kernel)(grid, grid), before)

    with torch.no_grad():
        out = model.posterior(torch.rand(9, 1, 1, dtype=torch.float64))

    assert torch.isfinite(out.mean).all() and (out.variance > 0).all()


def test_given_noise_is_kept(data):
    X, Y = data
    trainer = FSPLaplace(kernel=RBFKernel().double(), **FAST)
    model = LaplaceBoTorchSurrogate(_net(), X, Y, train_Yvar=0.04, trainer=trainer)

    assert model.noise_variance.item() == pytest.approx(0.04)


def test_manual_seed_makes_a_fit_repeatable(data):
    X, Y = data
    trainer = FSPLaplace(kernel=ScaleKernel(PeriodicKernel()).double(), **FAST)
    means = []

    for _ in range(2):
        torch.manual_seed(3)
        post = LaplaceBoTorchSurrogate(_net(), X, Y, trainer=trainer).laplace_posterior
        means.append(torch.cat([v.reshape(-1) for v in post.mean.values()]))

    torch.testing.assert_close(means[0], means[1])


def test_more_than_one_outcome_raises():
    X = torch.rand(6, 2, dtype=torch.float64)
    Y = torch.rand(6, 2, dtype=torch.float64)

    with pytest.raises(ValueError, match="one outcome"):
        LaplaceBoTorchSurrogate(
            Nets(2, 2)().double(), X, Y, trainer=FSPLaplace(kernel=RBFKernel(), **FAST)
        )


def test_restarts_keep_the_best_marginal_likelihood(data):
    X, Y = data
    Y = (Y - Y.mean()) / Y.std()
    kernel = ScaleKernel(PeriodicKernel()).double()
    one = FSPLaplace(kernel=kernel, restarts=1)._tune(X, Y, 1e-3)
    many = FSPLaplace(kernel=kernel, restarts=6)._tune(X, Y, 1e-3)

    def mll(k):
        K = k(X, X).to_dense() + 1e-3 * torch.eye(len(X), dtype=X.dtype)
        y = Y.squeeze(-1)
        return -0.5 * y @ torch.linalg.solve(K, y) - 0.5 * torch.logdet(K)

    with torch.no_grad():
        assert mll(many) >= mll(one) - 1e-6


def test_the_default_kernel_is_an_ard_matern52(data):
    X, Y = data
    X = torch.cat([X, torch.rand_like(X)], dim=-1)
    trainer = FSPLaplace(restarts=1)
    kernel = trainer._tune(X, Y, 1e-3)

    assert isinstance(kernel, ScaleKernel) and isinstance(kernel.base_kernel, MaternKernel)
    assert kernel.base_kernel.nu == 2.5 and kernel.base_kernel.lengthscale.shape[-1] == 2


def test_the_kernel_is_tuned_in_the_units_of_the_outcomes(data):
    X, Y = data
    trainer = FSPLaplace(kernel=ScaleKernel(RBFKernel()).double(), restarts=1)
    torch.manual_seed(0)
    small = trainer._tune(X, Y, 1e-3 * Y.var().item()).outputscale.item()
    torch.manual_seed(0)
    large = trainer._tune(X, 10 * Y, 1e-1 * Y.var().item()).outputscale.item()

    assert large / small == pytest.approx(100, rel=0.05)
