"""The surrogate as a BoTorch model: output order, module plumbing, joint posteriors."""

import copy
import subprocess
import sys

import pytest
import torch
from botorch.models.transforms.input import Normalize
from botorch.models.transforms.outcome import Standardize

from laplacekit_bayesopt import LaplaceBoTorchSurrogate

from .conftest import FAST, Nets

# --- output order (issue #3) --------------------------------------------------------------


@pytest.mark.parametrize("transform", [False, True])
def test_output_indices_keep_their_order(data3, transform):
    X, Y = data3
    tf = {"outcome_transform": Standardize(m=3)} if transform else {}
    model = LaplaceBoTorchSurrogate(Nets(3, 3)(), X, Y, trainer=FAST, **tf)
    Xq = torch.rand(5, 2, 3)
    order = [2, 0, 1]

    full = model.posterior(Xq)
    picked = model.posterior(Xq, output_indices=order)
    cov = full.distribution.covariance_matrix.reshape(5, 2, 3, 2, 3)

    torch.testing.assert_close(picked.mean, full.mean[..., order])
    torch.testing.assert_close(
        picked.distribution.covariance_matrix,
        cov[:, :, order][:, :, :, :, order].reshape(5, 6, 6),
    )


# --- the network is part of the model (issue #4) ------------------------------------------


def test_the_network_is_a_submodule(data1):
    X, Y = data1
    net = Nets(3, 1)()
    model = LaplaceBoTorchSurrogate(net, X, Y, trainer=FAST)

    own = {id(p) for p in net.parameters()}

    assert own <= {id(p) for p in model.parameters()}
    assert any(k.startswith("net.") for k in model.state_dict())


def test_to_converts_the_network_and_the_posterior(data1):
    X, Y = data1
    model = LaplaceBoTorchSurrogate(
        Nets(3, 1)(), X, Y, trainer=FAST, input_transform=Normalize(d=3)
    )
    Xq = torch.rand(4, 3)
    want = model.posterior(Xq).mean

    model.to(torch.float32)
    got = model.posterior(Xq.float()).mean

    assert got.dtype == torch.float32
    torch.testing.assert_close(got.double(), want, rtol=1e-4, atol=1e-5)

    model.to(torch.float64)

    torch.testing.assert_close(model.posterior(Xq).mean, want, rtol=1e-4, atol=1e-5)


def test_load_state_dict_restores_the_network(data1):
    X, Y = data1
    model = LaplaceBoTorchSurrogate(Nets(3, 1)(), X, Y, trainer=FAST)
    saved = copy.deepcopy(model.state_dict())
    Xq = torch.rand(4, 3)
    want = model.posterior(Xq).mean

    with torch.no_grad():
        for p in model.net.parameters():
            p.add_(1.0)

    model.load_state_dict(saved)

    for k, v in saved.items():
        torch.testing.assert_close(model.state_dict()[k], v)

    torch.testing.assert_close(model.posterior(Xq).mean, want)


# --- joint posteriors over many points (issue #6) -----------------------------------------


def test_joint_posterior_matches_the_batched_marginals(data1):
    X, Y = data1
    model = LaplaceBoTorchSurrogate(Nets(3, 1)(), X, Y, trainer=FAST)
    Xq = torch.rand(7, 3)

    joint = model.posterior(Xq)
    marginal = model.posterior(Xq.unsqueeze(-2))

    torch.testing.assert_close(joint.mean, marginal.mean.squeeze(-2))
    torch.testing.assert_close(joint.variance, marginal.variance.squeeze(-2))


_PEAK = """
import resource, sys
import torch
from torch import nn
from laplacekit_bayesopt import LaplaceBoTorchSurrogate, PosthocMarglik

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
X = torch.rand(20, 6)
Y = X.sin().sum(-1, keepdim=True)
net = nn.Sequential(nn.Linear(6, 50), nn.ReLU(), nn.Linear(50, 50), nn.ReLU(), nn.Linear(50, 1))
model = LaplaceBoTorchSurrogate(net, X, Y, trainer=PosthocMarglik(epochs=5))
n = int(sys.argv[1])
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
model.posterior(torch.rand(n, 6))
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="ru_maxrss is in KiB on Linux only")
def test_joint_posterior_memory_is_on_the_order_of_its_covariance():
    n = 3000
    out = subprocess.run(
        [sys.executable, "-c", _PEAK, str(n)], capture_output=True, text=True, check=True
    )
    peak_kib = int(out.stdout.split()[-1])
    covariance_kib = n * n * 8 / 1024

    assert peak_kib < 8 * covariance_kib, (peak_kib, covariance_kib)
