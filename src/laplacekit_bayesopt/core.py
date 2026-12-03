r"""A Laplace surrogate without BoTorch: train on the data, then predict or draw functions.

`LaplaceDiscreteSurrogate` takes the inputs as they are (a tensor of features, or a list of SMILES
for a language model), and the outcomes in their own units. It standardizes the outcomes,
trains the network, fits the Laplace approximation, and answers in the original units:

```python
model = LaplaceDiscreteSurrogate(LoRARegressor(), smiles, y)
pred = model.predict(candidates)  # pred.mean, pred.std
```

The functions in `laplacekit_bayesopt.discrete_acqf` turn a prediction into an acquisition value per
candidate.
"""

import dataclasses
import warnings
from collections.abc import Iterable, Iterator
from typing import Any, Protocol, cast, runtime_checkable

import torch
from torch import Tensor, nn
from torch.func import jvp

import laplacekit as lk
from laplacekit.core import Inputs, WeightPosterior
from laplacekit_bayesopt.training import PosthocMarglik, Trainer

__all__ = ["LaplaceDiscreteSurrogate", "Prediction"]


_DEFAULT_TRAINER = PosthocMarglik(epochs=500, lr=0.01)
"""The trainer of a network without its own `default_trainer`. A smaller learning rate than
`PosthocMarglik`'s default keeps the units of a network on wide inputs (embeddings of a
language model, say) out of saturation."""


@runtime_checkable
class Prepares(Protocol):
    """A network that turns raw inputs (texts, say) into the inputs its forward takes."""

    def prepare(self, X: Any, /) -> Inputs:
        """The network's inputs for the raw inputs `X`."""
        ...


@dataclasses.dataclass(frozen=True)
class Prediction:
    """The posterior over the outcomes at some inputs, in the outcomes' own units.

    Args:
        mean: The posterior mean, `[N]` (or `[N, m]` for `m` outcomes).
        std: The posterior standard deviation of the function, without the noise, shaped
            like `mean`.
    """

    mean: Tensor
    std: Tensor


class LaplaceDiscreteSurrogate:
    """A Laplace-approximated network, trained on the data, as a surrogate.

    Args:
        net: The network. A `LoRARegressor`, or any `nn.Module`; one with a `prepare`
            method gets the raw inputs through it.
        X: The inputs: what `net.prepare` takes (a list of SMILES for a `LoRARegressor`),
            or a tensor `[n, d]` of features.
        y: The outcomes, `[n]` or `[n, m]`, as a tensor, a NumPy array or a list.
        trainer: Trains the network and fits the Laplace approximation. `None` takes the
            network's `default_trainer`, or `PosthocMarglik(epochs=500, lr=0.01)`.
        noise: The noise variance of `y`, in its units, if known: one value for every
            outcome, so the outcomes must have the same spread. `None` leaves it to the
            trainer, which fixes it at `1e-3` times the variance of `y` by default.
        batch_size: Inputs per chunk in `predict` and `sample`.

    Raises:
        ValueError: There are fewer than 2 outcomes, or `noise` is given for outcomes
            whose standard deviations differ.
    """

    def __init__(
        self,
        net: nn.Module,
        X: Any,
        y: Any,
        *,
        trainer: Trainer | None = None,
        noise: float | None = None,
        batch_size: int = 64,
    ) -> None:
        param = next(net.parameters())
        dtype = param.dtype
        Y = torch.as_tensor(y, dtype=dtype, device=param.device)
        self._squeeze = Y.ndim == 1
        Y = Y.reshape(Y.shape[0], -1)

        if Y.shape[0] < 2:
            raise ValueError(
                f"LaplaceDiscreteSurrogate needs at least 2 outcomes, got {Y.shape[0]}"
            )

        self.net = net
        self.batch_size = batch_size
        self._loc = Y.mean(0)
        self._scale = Y.std(0).clamp_min(torch.finfo(dtype).eps)

        if trainer is None:
            trainer = cast(Trainer, getattr(net, "default_trainer", None) or _DEFAULT_TRAINER)

        if noise is not None and not torch.allclose(self._scale, self._scale[0], rtol=1e-6, atol=0):
            raise ValueError(
                "LaplaceDiscreteSurrogate supports one noise variance for every outcome, "
                "but the outcomes are standardized one by one, so a known noise would differ "
                "between them; pass noise=None for the trainer's, or give outcomes of equal "
                f"spread; got standard deviations {self._scale.tolist()}"
            )

        Yvar = None if noise is None else float(noise / self._scale[0] ** 2)
        inputs, Y = self._prepare(X), (Y - self._loc) / self._scale
        self.posterior: WeightPosterior = trainer(net, inputs, Y, train_Yvar=Yvar)
        _warn_if_constant(self.posterior, self._chunks(X), Y, "LaplaceDiscreteSurrogate")

    def predict(self, X: Any) -> Prediction:
        """The posterior mean and standard deviation at `X`.

        The same `X` gives the same prediction every time. For a network that the exact
        computation does not support, the standard deviation is estimated from samples
        drawn with a fixed seed.

        Args:
            X: Inputs of the same kind as the training inputs.

        Returns:
            The prediction, in the units of `y`.
        """

        means, variances = [], []
        generator = torch.Generator().manual_seed(0)

        for part in self._chunks(X):
            out = lk.predict_outputs(self.posterior, part, generator=generator)
            means.append(torch.as_tensor(out.mean).detach())
            variances.append(out.variance.detach())

        mean = torch.cat(means) * self._scale + self._loc
        std = torch.cat(variances).sqrt() * self._scale

        return Prediction(self._out(mean), self._out(std))

    def sample(
        self, X: Any, n_samples: int = 1, *, generator: torch.Generator | None = None
    ) -> Tensor:
        r"""Functions drawn from the posterior, evaluated at `X`.

        Each draw is one function, $f(x; \mu) + J(x) \varepsilon$, with one weight draw
        $\varepsilon$ for all of `X`, so the values are jointly distributed, as Thompson
        sampling needs.

        Args:
            X: Inputs of the same kind as the training inputs.
            n_samples: The number of functions.
            generator: Seeds the draws; `None` uses torch's global RNG.

        Returns:
            The values, `[n_samples, N]` (or `[n_samples, N, m]`), in the units of `y`.
        """

        post = self.posterior
        eps = post.sample_centered(n_samples, generator=generator)
        mean = dict(post.mean)
        draws = []

        for part in self._chunks(X):

            def f(params: dict[str, Tensor], part: Inputs = part) -> Tensor:
                return torch.as_tensor(post.model(params, part))

            rows = []

            for s in range(n_samples):
                tangent = {k: v[s].to(mean[k]) for k, v in eps.items()}
                f0, df = cast(tuple[Tensor, Tensor], jvp(f, (mean,), (tangent,)))
                rows.append((f0 + df).detach())

            draws.append(torch.stack(rows))

        values = torch.cat(draws, dim=1) * self._scale + self._loc

        return values.squeeze(-1) if self._squeeze else values

    def _prepare(self, X: Any) -> Inputs:
        if isinstance(self.net, Prepares):
            return self.net.prepare(X)

        param = next(self.net.parameters())

        return torch.as_tensor(X, dtype=param.dtype, device=param.device)

    def _chunks(self, X: Any) -> Iterator[Inputs]:
        """The inputs, prepared one chunk at a time."""

        for i in range(0, len(X), self.batch_size):
            yield self._prepare(X[i : i + self.batch_size])

    def _out(self, t: Tensor) -> Tensor:
        return t.squeeze(-1) if self._squeeze else t


_CONSTANT = 1e-6
"""Below this spread of the fitted mean, relative to the outcomes', the network is constant."""


def _warn_if_constant(
    post: WeightPosterior,
    parts: Iterable[Inputs],
    Y: Tensor,
    who: str = "LaplaceBoTorchSurrogate",
) -> None:
    """Warn when the trained network predicts one value although the outcomes vary.

    `parts` are the training inputs in chunks, in order, so a large network sees them
    one chunk at a time.
    """

    if Y.shape[0] < 2:
        return

    spread = Y.detach().std(0)

    if not bool((spread > 0).any()):
        return

    with torch.no_grad():
        mean = torch.cat([torch.as_tensor(post.model(post.mean, X)) for X in parts])

    if bool((mean.std(0) <= _CONSTANT * spread).all()):
        warnings.warn(
            f"{who}: the trained network's mean is the same at every training "
            "input, so the surrogate treats the outcomes as noise (noise variance "
            f"{float(cast(lk.Gaussian, post.likelihood).sigma.reshape(()) ** 2):.3g} in the "
            "space the network "
            "was trained in), and acquisition functions get no signal from its mean. A "
            "learning rate too large for the network's inputs often does this (its units "
            "saturate or die), as does a tuned noise (noise=None) at small n. A smaller lr, "
            "such as "
            "PosthocMarglik(lr=0.01), usually avoids it.",
            UserWarning,
            stacklevel=3,
        )
