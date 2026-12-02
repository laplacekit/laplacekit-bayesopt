# laplacekit-bayesopt

A <code><b>laplacekit</b></code>-based library for Bayesian optimization (BO) with [BoTorch](https://botorch.org).
Essentially, a drop-in alternative for Gaussian process (GP) surrogates.
Here, the surrogate is a [Laplace-approximated Bayesian neural network (BNN)](https://openreview.net/forum?id=gDcaUj4Myhn).

## Install

```bash
pip install laplacekit-bayesopt
```

## Usage

`LaplaceBoTorchSurrogate` is a BoTorch `Model`.
Use it in a BoTorch loop in place of standard BoTorch models such as `SingleTaskGP`, etc.

```python
import torch
from botorch.acquisition import LogExpectedImprovement
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize
from botorch.optim import optimize_acqf
from torch import nn

from laplacekit_bayesopt import LaplaceBoTorchSurrogate


def make_net():
    return nn.Sequential(
        nn.Linear(2, 50),
        nn.ReLU(),
        nn.Linear(50, 50),
        nn.ReLU(),
        nn.Linear(50, 1),
    )


for _ in range(rounds):
    # The only difference!
    model = LaplaceBoTorchSurrogate(
        make_net(),
        train_X,
        train_Y,
        input_transform=Normalize(d=2),
        outcome_transform=Standardize(m=1),
    )

    # Everything below stays the same!
    acq = LogExpectedImprovement(model, best_f=train_Y.max())
    x, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=10, raw_samples=20)
    train_X, train_Y = torch.cat([train_X, x]), torch.cat([train_Y, objective(x)])
```

As with standard BoTorch models, we build a new model in each iteration.
The posterior by default is the linearized Laplace approximation (which is theoretically a Gaussian process!) with KFAC.

### Training

Since the surrogate is a neural network, it needs to be trained.
A `Trainer` object does this for us, and there are two options (see the [paper](https://openreview.net/forum?id=gDcaUj4Myhn))

| Trainer                      | What it does                                                                                                                                               |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `PosthocMarglik()` (default) | Adam on the mean squared error, then tunes the prior precision and the noise on the marginal likelihood. Cheaper, but theoretically less correct.          |
| `OnlineMarglik()`            | Tunes the prior precision and the noise during training ([Immer et al. 2021](https://arxiv.org/abs/2104.04975)). More expensive, but theoretically better. At small n, it often ends with a network that predicts a constant. |

Various options are available---see docstrings.
For the Laplace approximation itself, refer to <https://laplacekit.org>.

Example:

```python
from laplacekit_bayesopt import PosthocMarglik

trainer = PosthocMarglik(epochs=500, lr=0.01)

model = LaplaceBoTorchSurrogate(make_net(), train_X, train_Y, trainer=trainer)
```

> [!NOTE]
> On a small noise-free problem, the marginal likelihood tends to explain part of the outcomes as noise, so the default surrogate is wide rather than overconfident.
> Two settings can leave far too little uncertainty for the acquisition: a small fixed `train_Yvar`, which takes that noise away, and `subset=lk.subsets.last_layer`, with which the tuned noise came out hundreds of times smaller.
> On Hartmann6 with 15 points, both gave posterior standard deviations 15 to 40 times smaller than the test error.

## Without BoTorch

BoTorch optimizes the acquisition function over a continuous space.
Sometimes, though, we have a fixed pool of candidates instead, and they might not even be vectors (e.g. strings).
Here, use `LaplaceSurrogate` and the acquisition functions in `laplacekit_bayesopt.pool`:

```python
from laplacekit_bayesopt import LaplaceSurrogate
from laplacekit_bayesopt.pool import expected_improvement

model = LaplaceSurrogate(make_net(), train_X, train_y)

pred = model.predict(candidates)  # pred.mean and pred.std, in the units of train_y
ei = expected_improvement(pred, best=train_y.max())
next_x = candidates[ei.argmax()]
```

`pool` also has UCB and Thompson sampling, and `thompson_batch` picks several candidates at once.

### Language models

If the inputs are texts, the network can be a pretrained language model, finetuned with LoRA, as in [Kristiadi et al. 2024](https://arxiv.org/abs/2402.05015):

```bash
pip install "laplacekit-bayesopt[llm]"
```

```python
from laplacekit_bayesopt.llm import LoRARegressor

model = LaplaceSurrogate(
    LoRARegressor("facebook/esm2_t6_8M_UR50D"),  # Any model on the Hugging Face Hub
    train_texts,
    train_y,
)
```

The default model is T5Chem.
For an encoder-decoder model such as T5, only the encoder is used.
Alternatively, the language model can stay fixed:

| Network                                                    | Trade-off                                                    |
| ---------------------------------------------------------- | ------------------------------------------------------------ |
| `LoRARegressor()`                                          | Better, but takes about a minute per round on a CPU.         |
| A small MLP on the features `TextEncoder().embed(texts)`   | Much cheaper (the texts are embedded once), but less accurate. |

See [`examples/molecules.py`](https://github.com/laplacekit/laplacekit-bayesopt/tree/main/examples/molecules.py) for the full loop.

## Example Usages

See the [`examples/` directory](https://github.com/laplacekit/laplacekit-bayesopt/tree/main/examples).

## Development

```bash
make sync    # uv sync
make check   # ruff, ty, pytest
make examples
```

## Citation

```bibtex
@inproceedings{kristiadi2023promises,
  title={Promises and Pitfalls of the Linearized {L}aplace in {B}ayesian Optimization},
  author={Kristiadi, Agustinus and Immer, Alexander and Eschenhagen, Runa and Fortuin, Vincent},
  booktitle={AABI},
  year={2023}
}

@inproceedings{kristiadi2024sober,
  title={A Sober Look at {LLMs} for Material Discovery: Are They Actually Good for {B}ayesian Optimization Over Molecules?},
  author={Kristiadi, Agustinus and Strieth-Kalthoff, Felix and Skreta, Marta and Poupart, Pascal and Aspuru-Guzik, Al{\'a}n and Pleiss, Geoff},
  booktitle={ICML},
  year={2024}
}
```
