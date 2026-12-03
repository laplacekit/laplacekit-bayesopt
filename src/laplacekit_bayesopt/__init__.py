r"""Bayesian optimization with Laplace-approximated neural networks, as BoTorch models.

`LaplaceBoTorchSurrogate` is a BoTorch `Model`. Build it from the data, as `SingleTaskGP`, and use
it with BoTorch's acquisition functions and optimizers:

```python
from botorch.acquisition import LogExpectedImprovement
from botorch.optim import optimize_acqf
from laplacekit_bayesopt import LaplaceBoTorchSurrogate

for _ in range(rounds):
    model = LaplaceBoTorchSurrogate(make_net(), train_X, train_Y)
    acq = LogExpectedImprovement(model, best_f=train_Y.max())
    x, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=10, raw_samples=512)
    train_X, train_Y = torch.cat([train_X, x]), torch.cat([train_Y, objective(x)])
```

The posterior is the linearized Laplace approximation (Kristiadi et al. 2023, "Promises
and Pitfalls of the Linearized Laplace in Bayesian Optimization"). It is a Gaussian
process, so `LaplaceBoTorchSurrogate.posterior` is joint over the points of a batch, and
`LaplaceBoTorchSurrogate.condition_on_observations` conditions it on new points without training,
which BoTorch's fantasies (`qKnowledgeGradient`, say) rely on.

Importing the package registers the model with BoTorch's `draw_matheron_paths`, so
`PathwiseThompsonSampling` draws functions from the linearized posterior.

A `Trainer` trains the network and fits the approximation: `PosthocMarglik` (the default)
tunes the prior precision on the marginal likelihood after training, `OnlineMarglik`
during training. Both keep the noise fixed unless told otherwise. A reused network starts
from its trained weights (a warm start); pass a fresh one for a fresh start.

For a fixed set of candidates, which need not be vectors, `LaplaceDiscreteSurrogate` does the
same without BoTorch: it predicts in the outcomes' units, and `laplacekit_bayesopt.discrete_acqf`
scores the candidates. `laplacekit_bayesopt.llm` makes a language model the network, for
texts; it needs the `llm` extra and loads on first use.

This is the successor of `laplace-bayesopt`, built on **laplacekit** instead of
`laplace-torch`.
"""

import importlib
import warnings
from importlib import metadata
from typing import Any

# linear_operator (through BoTorch) calls torch.jit.script on import, which torch warns
# about on Python 3.14. The warning is about torch's future, not about anything here.
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message=r"`torch\.jit\.script`", category=FutureWarning)

    import laplacekit as lk
    from laplacekit_bayesopt import discrete_acqf
    from laplacekit_bayesopt import paths as _paths  # noqa: F401  # registers the paths
    from laplacekit_bayesopt.core import LaplaceDiscreteSurrogate, Prediction
    from laplacekit_bayesopt.fsp import FSPLaplace
    from laplacekit_bayesopt.surrogate import LaplaceBoTorchSurrogate
    from laplacekit_bayesopt.training import OnlineMarglik, PosthocMarglik, Trainer

__all__ = [
    "FSPLaplace",
    "LaplaceBoTorchSurrogate",
    "LaplaceDiscreteSurrogate",
    "LoRAFinetune",
    "LoRARegressor",
    "OnlineMarglik",
    "PosthocMarglik",
    "Prediction",
    "TextEncoder",
    "Trainer",
    "discrete_acqf",
    "llm",
]

_LLM = ("LoRAFinetune", "LoRARegressor", "TextEncoder")


def __getattr__(name: str) -> Any:
    """Load `llm` (and its classes) on first use: it needs the `llm` extra."""

    if name == "llm" or name in _LLM:
        llm = importlib.import_module("laplacekit_bayesopt.llm")
        return llm if name == "llm" else getattr(llm, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


try:
    __version__ = metadata.version("laplacekit-bayesopt")
    """The installed version."""
except metadata.PackageNotFoundError:  # imported from source, without package metadata
    __version__ = "0+unknown"


def health() -> tuple[lk.HealthCheck, ...]:
    """Check for `lk.health()` that BoTorch and GPyTorch are installed, with their versions.

    Returns:
        One check per library.
    """

    return tuple(_installed(dist) for dist in ("botorch", "gpytorch"))


def _installed(dist: str) -> lk.HealthCheck:
    try:
        return lk.HealthCheck(dist, "ok", metadata.version(dist))
    except metadata.PackageNotFoundError:
        return lk.HealthCheck(dist, "error", "not installed (required)")


plugin = lk.Plugin(supports=">=1.0,<2", health=health)
"""The record behind the `laplacekit.plugins` entry point."""
