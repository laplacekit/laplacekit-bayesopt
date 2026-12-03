r"""Acquisition functions for `LaplaceDiscreteSurrogate`: they score a finite set of candidates.

Each function scores every candidate, and the candidate with the highest score is the one
to evaluate next:

```python
pred = model.predict(candidates)
next_one = candidates[expected_improvement(pred, best=y.max()).argmax()]
```

They maximize the outcome by default. With `maximize=False` they minimize it, and the
highest score is still the best candidate. To evaluate several candidates at once, take
them from `thompson_batch`.
"""

from typing import Any

import torch
from torch import Tensor

from laplacekit_bayesopt.core import LaplaceDiscreteSurrogate, Prediction

__all__ = ["expected_improvement", "thompson_batch", "thompson_sampling", "upper_confidence_bound"]


def expected_improvement(
    pred: Prediction, best: float | Tensor, *, maximize: bool = True
) -> Tensor:
    r"""How much each candidate is expected to improve on `best`.

    $\mathbb{E}[\max(f(x) - y^*, 0)]$ under the Gaussian of `pred`, or
    $\mathbb{E}[\max(y^* - f(x), 0)]$ with `maximize=False`.

    Args:
        pred: The prediction at the candidates.
        best: The best outcome so far, $y^*$: the largest, or the smallest with
            `maximize=False`.
        maximize: Whether larger outcomes are better.

    Returns:
        One score per candidate, shaped like `pred.mean`.
    """

    std = pred.std.clamp_min(1e-12)
    gap = pred.mean - torch.as_tensor(best, dtype=std.dtype)
    z = (gap if maximize else -gap) / std
    normal = torch.distributions.Normal(0.0, 1.0)

    return std * (z * normal.cdf(z) + normal.log_prob(z).exp())


def upper_confidence_bound(pred: Prediction, beta: float = 2.0, *, maximize: bool = True) -> Tensor:
    r"""An optimistic guess: the mean plus `beta` standard deviations.

    With `maximize=False`, the score is minus the mean minus `beta` standard deviations,
    the negated lower confidence bound.

    Args:
        pred: The prediction at the candidates.
        beta: The number of standard deviations, $\beta$. Larger explores more.
        maximize: Whether larger outcomes are better.

    Returns:
        One score per candidate, shaped like `pred.mean`.
    """

    mean = pred.mean if maximize else -pred.mean

    return mean + beta * pred.std


def thompson_sampling(
    model: LaplaceDiscreteSurrogate,
    candidates: Any,
    *,
    maximize: bool = True,
    generator: torch.Generator | None = None,
) -> Tensor:
    """The values of one function drawn from the posterior.

    The best candidate under the draw is the one to evaluate. All candidates share the
    draw, so this is Thompson sampling proper, not a draw per candidate.

    Args:
        model: The surrogate.
        candidates: The candidates, as `model.predict` takes them.
        maximize: Whether larger outcomes are better. If not, the values are negated.
        generator: Seeds the draw.

    Returns:
        One score per candidate.
    """

    values = model.sample(candidates, 1, generator=generator)[0]

    return values if maximize else -values


def thompson_batch(
    model: LaplaceDiscreteSurrogate,
    candidates: Any,
    q: int,
    *,
    maximize: bool = True,
    generator: torch.Generator | None = None,
) -> Tensor:
    """The indices of `q` different candidates to evaluate together.

    Each candidate is the best under its own function drawn from the posterior. Where the
    posterior is unsure, the draws disagree and the batch spreads out. If two draws favor
    the same candidate, the later one takes its best candidate not yet in the batch.

    Args:
        model: The surrogate.
        candidates: The candidates, as `model.predict` takes them. Needs at least `q`.
        q: The batch size.
        maximize: Whether larger outcomes are better.
        generator: Seeds the draws.

    Returns:
        `q` indices into `candidates`, in the order of the draws.
    """

    if not 1 <= q <= len(candidates):
        raise ValueError(f"q must be between 1 and the {len(candidates)} candidates, got {q}")

    draws = model.sample(candidates, q, generator=generator)

    if draws.ndim == 3 and draws.shape[-1] == 1:
        draws = draws[..., 0]

    if draws.ndim != 2:
        raise ValueError(f"thompson_batch needs one outcome, got {draws.shape[-1]}")

    draws = draws if maximize else -draws
    picked: list[int] = []

    for values in draws:
        values = values.clone()
        values[picked] = -torch.inf
        picked.append(int(values.argmax()))

    return torch.tensor(picked)
