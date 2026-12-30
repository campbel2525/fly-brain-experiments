"""信号の流し方。配線は固定で、接続ごとの重みだけが変わる。

ニューロンの活動を ``x``（形は [ニューロンの数, 問題の数]）として、1回の受け渡しは

    x ← tanh(感度 × (W x))

``W`` は「受け手 ← 送り手」の重みで、接続のあるところだけに値がある。
外から発火させているニューロンは、受け渡しのたびに活動を1に戻す。
"""

from __future__ import annotations

import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta.*")


def _row_pointers(sorted_rows: torch.Tensor, n: int) -> torch.Tensor:
    """行の番号順に並んだ接続について、各行が何番目から始まるかの表を作る。"""
    counts = torch.bincount(sorted_rows, minlength=n)
    pointers = torch.zeros(n + 1, dtype=torch.int64)
    pointers[1:] = torch.cumsum(counts, dim=0)
    return pointers


def _csr_works(device: torch.device) -> bool:
    """この装置で、疎行列（CSR）の掛け算が使えるかを小さな例で確かめる。"""
    try:
        rows = torch.tensor([0, 1, 2], device=device)
        cols = torch.tensor([1, 0], device=device)
        values = torch.tensor([1.0, 2.0], device=device)
        matrix = torch.sparse_csr_tensor(rows, cols, values, size=(2, 2), check_invariants=False)
        result = torch.sparse.mm(matrix, torch.ones(2, 1, device=device))
        return bool(torch.allclose(result.flatten().cpu(), torch.tensor([1.0, 2.0])))
    except Exception:  # 使えない装置では、別の計算方法に切り替える
        return False


class Wiring:
    """配線（固定）。計算に使う番号の表を、CPUかGPUに置く。

    ``pre`` と ``post`` は、受け手（post）の番号順に並んでいること。
    ``method`` は掛け算の方法。"csr" は疎行列の掛け算、"index_add" は足し込み。
    "auto" は、使えるなら "csr" を選ぶ。結果はどちらも同じ。
    """

    def __init__(self, pre, post, n_neurons: int, device="cpu", method: str = "auto", chunk: int = 8):
        pre = torch.as_tensor(np.asarray(pre), dtype=torch.int64)
        post = torch.as_tensor(np.asarray(post), dtype=torch.int64)
        if pre.dim() != 1 or pre.shape != post.shape:
            raise ValueError("pre と post は、同じ長さの1次元の並びにする")
        if pre.numel() > 0:
            if int(min(pre.min(), post.min())) < 0 or int(max(pre.max(), post.max())) >= n_neurons:
                raise ValueError("ニューロンの番号が範囲の外にある")
            if bool(torch.any(post[1:] < post[:-1])):
                raise ValueError("接続が、受け手の番号順に並んでいない")
        if method not in ("auto", "csr", "index_add"):
            raise ValueError(f"知らない方法: {method}")

        self.n_neurons = int(n_neurons)
        self.n_connections = int(pre.numel())
        self.chunk = int(chunk)
        self.device = torch.device(device)

        # 逆向き（送り手 ← 受け手）の計算のために、送り手の番号順に並べ直す表。
        transpose_order = torch.argsort(pre * self.n_neurons + post, stable=True)

        self.pre = pre.to(self.device)
        self.post = post.to(self.device)
        self.forward_rows = _row_pointers(post, self.n_neurons).to(self.device)
        self.transpose_order = transpose_order.to(self.device)
        self.transpose_rows = _row_pointers(pre[transpose_order], self.n_neurons).to(self.device)
        self.transpose_cols = post[transpose_order].to(self.device)

        if method == "auto":
            method = "csr" if _csr_works(self.device) else "index_add"
        self.method = method

    def _size(self) -> tuple[int, int]:
        return (self.n_neurons, self.n_neurons)

    def _index_add(self, rows: torch.Tensor, cols: torch.Tensor, weights: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        out = x.new_zeros(x.shape)
        for start in range(0, x.shape[1], self.chunk):
            stop = start + self.chunk
            out[:, start:stop].index_add_(0, rows, weights[:, None] * x[:, start:stop].index_select(0, cols))
        return out

    def matmul(self, weights: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """W x。受け手ごとに「送り手の活動 × 重み」を足し合わせる。"""
        if self.method == "csr":
            matrix = torch.sparse_csr_tensor(
                self.forward_rows, self.pre, weights, size=self._size(), check_invariants=False
            )
            return torch.sparse.mm(matrix, x)
        return self._index_add(self.post, self.pre, weights, x)

    def matmul_transpose(self, weights: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """W^T g。誤差を、受け手から送り手へ逆向きに運ぶ。"""
        if self.method == "csr":
            matrix = torch.sparse_csr_tensor(
                self.transpose_rows,
                self.transpose_cols,
                weights[self.transpose_order],
                size=self._size(),
                check_invariants=False,
            )
            return torch.sparse.mm(matrix, g)
        return self._index_add(self.pre, self.post, weights, g)

    def edge_gradient(self, grad_y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """接続ごとの重みの傾き。受け手の誤差 × 送り手の活動を、問題について足す。"""
        out = torch.zeros(self.n_connections, dtype=grad_y.dtype, device=grad_y.device)
        for start in range(0, x.shape[1], self.chunk):
            stop = start + self.chunk
            out += (
                grad_y[:, start:stop].index_select(0, self.post) * x[:, start:stop].index_select(0, self.pre)
            ).sum(dim=1)
        return out


class _EdgeMatmul(torch.autograd.Function):
    """y = W x と、その逆向きの計算。大きな途中結果を持たないように、自分で書いてある。"""

    @staticmethod
    def forward(ctx, weights: torch.Tensor, x: torch.Tensor, wiring: Wiring) -> torch.Tensor:
        ctx.wiring = wiring
        ctx.save_for_backward(weights, x)
        return wiring.matmul(weights, x)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_y: torch.Tensor):
        weights, x = ctx.saved_tensors
        wiring: Wiring = ctx.wiring
        grad_weights = wiring.edge_gradient(grad_y, x) if ctx.needs_input_grad[0] else None
        grad_x = wiring.matmul_transpose(weights, grad_y) if ctx.needs_input_grad[1] else None
        return grad_weights, grad_x, None


def edge_matmul(weights: torch.Tensor, x: torch.Tensor, wiring: Wiring) -> torch.Tensor:
    """W x を計算する。重みと活動の両方について、傾きを求められる。"""
    return _EdgeMatmul.apply(weights, x, wiring)


class Network(torch.nn.Module):
    """配線を固定し、接続ごとの重みを学習するネットワーク。"""

    def __init__(self, wiring: Wiring, initial_weights, sensitivity: float, steps: int):
        super().__init__()
        initial = torch.as_tensor(np.asarray(initial_weights), dtype=torch.float32)
        if initial.shape != (wiring.n_connections,):
            raise ValueError("重みの数が、接続の数と合わない")
        self.wiring = wiring
        self.sensitivity = float(sensitivity)
        self.steps = int(steps)
        self.weights = torch.nn.Parameter(initial.to(wiring.device))

    def step(self, x: torch.Tensor, held: torch.Tensor) -> torch.Tensor:
        """1回の受け渡し。``held`` が真のニューロンは、活動を1に保つ。"""
        x = torch.tanh(self.sensitivity * edge_matmul(self.weights, x, self.wiring))
        return x.masked_fill(held, 1.0)

    def forward(self, held: torch.Tensor, return_all: bool = False):
        """信号を ``steps`` 回流す。

        ``held`` は [ニューロンの数, 問題の数] の真偽。外から発火させるニューロンが真。
        最後の活動を返す。``return_all`` が真なら、毎回の活動を並べて返す。
        """
        x = held.to(self.weights.dtype)
        states = [x]
        for _ in range(self.steps):
            x = self.step(x, held)
            if return_all:
                states.append(x)
        return states if return_all else x
