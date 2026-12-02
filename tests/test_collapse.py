"""A trainer whose network ends up constant is not silent (issue #5)."""

import warnings

import pytest
import torch
from torch import nn

import laplacekit as lk
from laplacekit_bayesopt import LaplaceBoTorchSurrogate

from .conftest import FAST, Nets


def constant(net, train_X, train_Y, *, train_Yvar):
    """A trainer that leaves the network predicting one value."""

    with torch.no_grad():
        for p in net.parameters():
            p.zero_()

    return lk.laplace(net, [(train_X, train_Y)], lk.Gaussian(), subset=lk.subsets.all)


def test_a_constant_network_warns(data1):
    X, Y = data1

    with pytest.warns(
        UserWarning, match=r"mean is the same at every training input.*no signal from its mean"
    ):
        LaplaceBoTorchSurrogate(Nets(3, 1)(), X, Y, trainer=constant)


def test_a_trained_network_does_not_warn(data1):
    X, Y = data1

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        LaplaceBoTorchSurrogate(Nets(3, 1)(), X, Y, trainer=FAST)


def test_constant_outcomes_do_not_warn():
    X = torch.rand(10, 3)
    Y = torch.ones(10, 1)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        LaplaceBoTorchSurrogate(nn.Sequential(nn.Linear(3, 1)), X, Y, trainer=constant)


def test_one_point_does_not_warn():
    X, Y = torch.rand(1, 3), torch.rand(1, 1)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        LaplaceBoTorchSurrogate(nn.Sequential(nn.Linear(3, 1)), X, Y, trainer=constant)
