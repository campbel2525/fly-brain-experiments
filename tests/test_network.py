"""信号の流し方が、ふつうの行列の計算と同じ結果になるかを確かめる。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from flybrain.network import Network, Wiring, edge_matmul
from helpers import dense_matrix, random_edges

N, E, B = 12, 70, 5
METHODS = ["csr", "index_add"]
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", METHODS)
def test_matmul_matches_dense(method, device):
    pre, post = random_edges(N, E)
    wiring = Wiring(pre, post, N, device=device, method=method, chunk=2)
    generator = torch.Generator().manual_seed(0)
    weights = torch.randn(E, dtype=torch.float64, generator=generator).to(device)
    x = torch.randn(N, B, dtype=torch.float64, generator=generator).to(device)
    matrix = dense_matrix(pre, post, weights, N)
    assert torch.allclose(wiring.matmul(weights, x), matrix @ x)
    assert torch.allclose(wiring.matmul_transpose(weights, x), matrix.T @ x)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", METHODS)
def test_gradients_match_dense(method, device):
    """重みの傾きと、活動の傾きが、ふつうの行列で計算したものと同じ。"""
    pre, post = random_edges(N, E, seed=1)
    wiring = Wiring(pre, post, N, device=device, method=method, chunk=2)
    generator = torch.Generator().manual_seed(1)
    weights = torch.randn(E, dtype=torch.float64, generator=generator).to(device).requires_grad_()
    x = torch.randn(N, B, dtype=torch.float64, generator=generator).to(device).requires_grad_()
    target = torch.randn(N, B, dtype=torch.float64, generator=generator).to(device)

    ours = (torch.tanh(edge_matmul(weights, x, wiring)) * target).sum()
    grad_w, grad_x = torch.autograd.grad(ours, [weights, x])
    reference = (torch.tanh(dense_matrix(pre, post, weights, N) @ x) * target).sum()
    ref_w, ref_x = torch.autograd.grad(reference, [weights, x])
    assert torch.allclose(grad_w, ref_w)
    assert torch.allclose(grad_x, ref_x)


@pytest.mark.parametrize("method", METHODS)
def test_gradcheck(method):
    pre, post = random_edges(8, 30, seed=2)
    wiring = Wiring(pre, post, 8, method=method, chunk=2)
    generator = torch.Generator().manual_seed(2)
    weights = torch.randn(30, dtype=torch.float64, generator=generator, requires_grad=True)
    x = torch.randn(8, 3, dtype=torch.float64, generator=generator, requires_grad=True)
    assert torch.autograd.gradcheck(lambda w, v: edge_matmul(w, v, wiring), (weights, x))


@pytest.mark.parametrize("method", METHODS)
def test_network_matches_dense_and_holds_inputs(method):
    """何回か流した結果が、ふつうの行列で1回ずつ計算したものと同じ。発火させたニューロンは1のまま。"""
    pre, post = random_edges(N, E, seed=3)
    wiring = Wiring(pre, post, N, method=method)
    generator = torch.Generator().manual_seed(3)
    initial = torch.randn(E, generator=generator)
    network = Network(wiring, initial.numpy(), sensitivity=0.3, steps=4)
    held = torch.zeros(N, B, dtype=torch.bool)
    held[0, :] = True
    held[3, 1] = True
    held[7, 2:] = True

    states = network(held, return_all=True)
    assert len(states) == 5
    matrix = dense_matrix(pre, post, initial, N)
    expected = held.float()
    for state in states[1:]:
        expected = torch.tanh(0.3 * (matrix @ expected)).masked_fill(held, 1.0)
        assert torch.allclose(state, expected, atol=1e-6)
        assert bool((state[held] == 1).all())
    assert torch.allclose(network(held), states[-1])


def test_network_gradient_matches_dense():
    """流した回数の分だけさかのぼった重みの傾きが、ふつうの行列で計算したものと同じ。"""
    pre, post = random_edges(N, E, seed=4)
    wiring = Wiring(pre, post, N, method="index_add", chunk=2)
    generator = torch.Generator().manual_seed(4)
    initial = torch.randn(E, dtype=torch.float64, generator=generator)
    held = torch.zeros(N, B, dtype=torch.bool)
    held[:3, :] = True
    target = torch.randn(N, B, dtype=torch.float64, generator=generator)

    network = Network(wiring, initial.numpy(), sensitivity=0.3, steps=3)
    network.double()
    (network(held) * target).sum().backward()

    weights = initial.clone().requires_grad_()
    x = held.double()
    for _ in range(3):
        x = torch.tanh(0.3 * (dense_matrix(pre, post, weights, N) @ x)).masked_fill(held, 1.0)
    (reference,) = torch.autograd.grad((x * target).sum(), weights)
    assert torch.allclose(network.weights.grad, reference)


def test_wiring_rejects_bad_input():
    with pytest.raises(ValueError):
        Wiring(np.array([0, 1]), np.array([1, 0]), 2)  # 受け手の番号順でない
    with pytest.raises(ValueError):
        Wiring(np.array([0, 5]), np.array([0, 1]), 2)  # 番号が範囲の外
    with pytest.raises(ValueError):
        Network(Wiring(np.array([0]), np.array([1]), 2), np.zeros(3), sensitivity=1.0, steps=1)
