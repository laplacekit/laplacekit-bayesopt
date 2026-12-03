r"""FSP-Laplace: a Laplace approximation under a Gaussian-process prior over functions.

A weight-space prior says little about the functions the network draws: an isotropic
Gaussian over the weights of a Tanh network gives smooth functions, whatever the problem.
FSP-Laplace (Cinquin et al. 2024) puts the prior on the function instead, as a GP with a
kernel of our choosing, so the surrogate can know that the objective is periodic, rough or
smooth. `FSPLaplace` is the trainer, built on `lk.gp.fsp_laplace` (laplacekit-gp).

The kernel is a GPyTorch kernel, as in `SingleTaskGP(covar_module=...)`. In each round, an
exact GP with that kernel and the same fixed noise tunes its hyperparameters on the
marginal likelihood, as BoTorch tunes its GPs, and the network is then trained and
approximated under the tuned prior.
"""

import copy
import dataclasses
import math
import warnings
from functools import reduce
from typing import Any, cast

import gpytorch
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch import Tensor, nn

import laplacekit as lk
from laplacekit_bayesopt.training import _check_noise, _check_positive, _likelihood

__all__ = ["FSPLaplace"]


_MATERN = {0.5: "1/2", 1.5: "3/2", 2.5: "5/2"}


def _leaf(t: Tensor) -> Tensor:
    """A detached hyperparameter: 0-dim if it has one entry, else 1-dim."""

    t = t.detach()
    return t.reshape(()) if t.numel() == 1 else t.reshape(-1)


def _scaled(k: Any, s: Tensor) -> Any:
    """The kernel `k` times the variance `s`."""

    if isinstance(k, lk.gp.Sum):
        return lk.gp.Sum(_scaled(k.a, s), _scaled(k.b, s))

    if isinstance(k, lk.gp.Product):
        return lk.gp.Product(_scaled(k.a, s), k.b)

    return dataclasses.replace(k, variance=k.variance * s)


def to_lk_kernel(kernel: gpytorch.kernels.Kernel) -> Any:
    """The laplacekit-gp kernel equal to a GPyTorch kernel at its current hyperparameters.

    Args:
        kernel: An `RBFKernel`, `MaternKernel` or `PeriodicKernel`, or a `ScaleKernel`,
            sum or product of them, without `active_dims` or a batch shape.

    Returns:
        The `lk.gp` kernel, with the hyperparameters detached.

    Raises:
        ValueError: The kernel, or a part of it, is of another kind, has `active_dims` or
            a batch shape, or is a `PeriodicKernel` with more than one period or
            lengthscale.
    """

    name = type(kernel).__name__

    if kernel.active_dims is not None or len(kernel.batch_shape) > 0:
        raise ValueError(
            f"FSPLaplace needs kernels without active_dims or a batch shape, got {name}"
        )

    if isinstance(kernel, gpytorch.kernels.ScaleKernel):
        return _scaled(to_lk_kernel(kernel.base_kernel), _leaf(kernel.outputscale))

    if isinstance(kernel, gpytorch.kernels.AdditiveKernel):
        return reduce(lk.gp.Sum, [to_lk_kernel(k) for k in kernel.kernels])

    if isinstance(kernel, gpytorch.kernels.ProductKernel):
        return reduce(lk.gp.Product, [to_lk_kernel(k) for k in kernel.kernels])

    if isinstance(kernel, gpytorch.kernels.RBFKernel):
        return lk.gp.RBF(_leaf(kernel.lengthscale))

    if isinstance(kernel, gpytorch.kernels.MaternKernel):
        return lk.gp.Matern(cast(Any, _MATERN[kernel.nu]), _leaf(kernel.lengthscale))

    if isinstance(kernel, gpytorch.kernels.PeriodicKernel):
        period, ell = _leaf(kernel.period_length), _leaf(kernel.lengthscale)

        if period.ndim or ell.ndim:
            raise ValueError(
                "FSPLaplace needs a PeriodicKernel with one period and one lengthscale"
            )

        # GPyTorch divides the squared sine by the lengthscale, laplacekit-gp by its square.
        return lk.gp.Periodic(period, ell.sqrt())

    raise ValueError(
        "FSPLaplace supports RBFKernel, MaternKernel, PeriodicKernel, and ScaleKernel, sums "
        f"and products of them, got {name}"
    )


@dataclasses.dataclass(frozen=True)
class FSPLaplace:
    r"""Train under a GP prior over functions, then fit FSP-Laplace (Cinquin et al. 2024).

    Each call works in three steps:

    1. An exact GP with `kernel`, a zero mean and the fixed noise tunes the kernel's
       hyperparameters on the marginal likelihood, from `restarts` starting points.
    2. The network trains with Adam on the negative log-likelihood plus half the RKHS norm
       of its function under the tuned kernel, estimated at `train_context` points
       drawn uniformly anew in each step (`lk.gp.rkhs_norm`).
    3. `lk.gp.fsp_laplace` fits the posterior over all weights, constrained at
       `posterior_context` scrambled Sobol points.

    The defaults follow the BO setup of the paper (its Appendix B.2): a Matérn-5/2 kernel,
    a few hundred training context points, and many low-discrepancy posterior context
    points. The posterior's variance stays below the prior's at the posterior context
    points only, so they must cover the search box densely; with too few, it can exceed
    the prior between them. Both sets of context points are drawn from the box
    `context_bounds` of every input, the unit box by default, as
    `Normalize(d=d, bounds=bounds)` makes it.

    ```python
    from gpytorch.kernels import PeriodicKernel, ScaleKernel

    trainer = FSPLaplace(kernel=ScaleKernel(PeriodicKernel()))
    model = LaplaceBoTorchSurrogate(
        make_net(),
        train_X,
        train_Y,
        trainer=trainer,
        input_transform=Normalize(d=1, bounds=bounds),
        outcome_transform=Standardize(m=1),
    )
    ```

    Args:
        kernel: The GPyTorch kernel of the prior, as `to_lk_kernel` takes it. It is copied
            in each call, and the copy is tuned. Its hyperpriors and constraints apply.
            `None` takes `ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=d))`.
        epochs: Training steps, each on all the data.
        lr: Adam's learning rate at the start of the cosine schedule.
        train_context: Context points per training step.
        posterior_context: Context points of the posterior.
        rank: The rank of the posterior, at most `posterior_context`.
        jitter: The relative jitter of the prior covariance (`lk.gp.FunctionPrior`). A
            periodic kernel's covariance is close to singular, and a smaller jitter can
            pin the network to a constant.
        restarts: Starting points of the tune. The first is the kernel as given, the
            others draw its raw hyperparameters from a standard normal.
        context_bounds: The box `(low, high)` the context points are drawn from, in the
            space the network is trained in.
        noise: The fixed noise variance, as a fraction of the outcomes' variance, as in
            `PosthocMarglik`. A `train_Yvar` given to the surrogate takes its place. FSP
            needs a fixed noise, so `None` is refused.

    Raises:
        ValueError: An option is not positive, `rank` is above `posterior_context`, or
            `context_bounds` is empty.
    """

    kernel: gpytorch.kernels.Kernel | None = None
    epochs: int = 1000
    lr: float = 0.01
    train_context: int = 400
    posterior_context: int = 10_000
    rank: int = 256
    jitter: float = 1e-3
    restarts: int = 10
    context_bounds: tuple[float, float] = (0.0, 1.0)
    noise: float = 1e-3

    def __post_init__(self) -> None:
        _check_positive(
            "FSPLaplace",
            epochs=self.epochs,
            lr=self.lr,
            train_context=self.train_context,
            posterior_context=self.posterior_context,
            rank=self.rank,
            jitter=self.jitter,
            restarts=self.restarts,
        )
        _check_noise("FSPLaplace", self.noise)

        if self.rank > self.posterior_context:
            raise ValueError(
                f"FSPLaplace needs rank <= posterior_context, got {self.rank} and "
                f"{self.posterior_context}"
            )

        if self.noise is None:
            raise ValueError("FSPLaplace needs a fixed noise, got None")

        low, high = self.context_bounds

        if not low < high:
            raise ValueError(
                f"FSPLaplace needs context_bounds low < high, got {self.context_bounds}"
            )

    def __call__(
        self, net: nn.Module, train_X: Tensor, train_Y: Tensor, *, train_Yvar: float | None
    ) -> Any:
        """Tune the prior, train `net` under it, and fit FSP-Laplace.

        Args:
            net: The network. It is trained in place and left in eval mode.
            train_X: The inputs, `[n, d]`.
            train_Y: The outcomes, `[n, 1]`.
            train_Yvar: The noise variance to keep fixed, or `None` for `noise`.

        Returns:
            The `lk.gp.FSPPosterior`.

        Raises:
            ValueError: `train_Y` has more than one outcome.
        """

        X, Y = train_X, train_Y

        if Y.shape[-1] != 1:
            raise ValueError(f"FSPLaplace supports one outcome, got {Y.shape[-1]}")

        likelihood = _likelihood(train_Yvar, self.noise, Y)
        var = float(likelihood.sigma.reshape(()) ** 2)
        prior = lk.gp.FunctionPrior(to_lk_kernel(self._tune(X, Y, var)), jitter=self.jitter)
        d = X.shape[-1]
        low = torch.full((d,), self.context_bounds[0], dtype=X.dtype, device=X.device)
        high = torch.full_like(low, self.context_bounds[1])
        context = lk.gp.uniform(low, high, self.train_context)

        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, self.epochs)
        net.train()

        for _ in range(self.epochs):
            optimizer.zero_grad()
            c = context.draw()
            nll = -likelihood.log_prob(net(X), Y).sum()
            loss = nll + 0.5 * lk.gp.rkhs_norm(prior, c, net(c))
            loss.backward()
            optimizer.step()
            scheduler.step()

        net.eval()
        seed = int(torch.randint(2**31 - 1, ()).item())  # follows torch.manual_seed
        sobol = torch.quasirandom.SobolEngine(d, scramble=True, seed=seed)
        points = low + (high - low) * sobol.draw(self.posterior_context).to(X)

        return lk.gp.fsp_laplace(
            net,
            [(X, Y)],
            likelihood,
            prior=prior,
            context=lk.gp.fixed(points),
            rank=self.rank,
            subset=lk.subsets.all,
        )

    def _tune(self, X: Tensor, Y: Tensor, var: float) -> gpytorch.kernels.Kernel:
        """The kernel with the best marginal likelihood over the restarts."""

        X, Y = X.detach(), Y.detach()
        seed = int(torch.randint(2**31 - 1, ()).item())  # follows torch.manual_seed
        generator = torch.Generator().manual_seed(seed)
        best: tuple[float, gpytorch.kernels.Kernel] | None = None

        d = X.shape[-1]
        given = self.kernel or ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=d))

        for r in range(self.restarts):
            kernel = copy.deepcopy(given).to(X)

            if r > 0:
                with torch.no_grad():
                    for p in kernel.parameters():
                        p.copy_(torch.randn(p.shape, generator=generator).to(p))

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # BoTorch's data and fit warnings
                gp = SingleTaskGP(
                    X,
                    Y,
                    train_Yvar=torch.full_like(Y, var),
                    covar_module=kernel,
                    mean_module=gpytorch.means.ZeroMean(),
                    # The kernel must be in the units the network trains in, so no
                    # second standardization (SingleTaskGP's default).
                    outcome_transform=None,
                )
                mll = ExactMarginalLogLikelihood(gp.likelihood, gp)

                try:
                    fit_gpytorch_mll(mll)
                except Exception:  # noqa: BLE001  # a failed start is skipped
                    continue

            gp.train()

            with torch.no_grad():
                value = float(cast(Tensor, mll(cast(Any, gp(X)), Y.squeeze(-1))))

            if math.isfinite(value) and (best is None or value > best[0]):
                best = (value, kernel)

        if best is None:
            raise RuntimeError("FSPLaplace could not tune the kernel from any starting point")

        return best[1]
