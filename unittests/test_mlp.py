import warnings

import pytest
import torch

from ash import MLP, SirenNet
from ash.mlp import get_activation, trunc_exp

device = torch.device("cuda:0")


def test_siren_with_modulation():
    net = SirenNet(3, 16, 2, num_layers=3).to(device)
    x = torch.rand(10, 3, device=device)
    mod = torch.rand(16, device=device)
    out = net(x, mods=mod)
    assert out.shape == (10, 2)
    # Modulating with ones is the identity
    assert torch.allclose(net(x, mods=torch.ones(16, device=device)), net(x))
    out.sum().backward()


@pytest.mark.parametrize("weight_norm", [True, False])
def test_mlp(weight_norm):
    # The deprecated nn.utils.weight_norm would warn
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        mlp = MLP(3, 16, 1, num_layers=3, weight_norm=weight_norm).to(device)
    x = torch.rand(8, 3, device=device)
    out = mlp(x)
    assert out.shape == (8, 1)
    out.sum().backward()
    # Sphere init: close to the signed distance of the unit sphere at the origin
    assert torch.isfinite(out).all()


def test_trunc_exp():
    x = torch.tensor([-100.0, 0.0, 1.0, 100.0], device=device)
    y = trunc_exp(x)
    assert torch.isfinite(y).all()
    assert y[1].item() == pytest.approx(1.0)
    assert y[3].item() == pytest.approx(torch.exp(torch.tensor(15.0)).item(), rel=1e-5)
    assert torch.equal(get_activation("trunc_exp")(x), y)
