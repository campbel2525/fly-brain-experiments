"""テストで使う、小さな配線を作る部品。"""

from __future__ import annotations

import numpy as np
import torch

from flybrain.data import Connectome


def random_edges(n: int, e: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """乱数で作った接続。同じ組が2本あることや、自分自身への接続も含む。受け手の番号順。"""
    rng = np.random.default_rng(seed)
    pre = rng.integers(0, n, e)
    post = rng.integers(0, n, e)
    order = np.lexsort((pre, post))
    return pre[order].astype(np.int32), post[order].astype(np.int32)


def dense_matrix(pre, post, weights: torch.Tensor, n: int) -> torch.Tensor:
    """接続ごとの重みを、ふつうの行列（受け手 × 送り手）に直す。同じ組は足し合わせる。"""
    matrix = torch.zeros(n, n, dtype=weights.dtype, device=weights.device)
    index = (
        torch.as_tensor(np.asarray(post), dtype=torch.int64, device=weights.device),
        torch.as_tensor(np.asarray(pre), dtype=torch.int64, device=weights.device),
    )
    return matrix.index_put(index, weights, accumulate=True)


def small_connectome(n: int = 120, e: int = 1500, seed: int = 0) -> Connectome:
    """小さな、でたらめな脳。前の30個を「匂い」、後ろの30個を「運動」とする。"""
    rng = np.random.default_rng(seed)
    pairs = rng.choice(n * n, size=e, replace=False)
    pre, post = (pairs % n).astype(np.int32), (pairs // n).astype(np.int32)
    order = np.lexsort((pre, post))
    superclass = np.array(["cb_intrinsic"] * n, dtype="<U16")
    cell_class = np.array([""] * n, dtype="<U16")  # 幅を決めておかないと、後から入れる文字が切れる
    superclass[:30] = "cb_sensory"
    cell_class[:30] = "olfactory"
    superclass[-30:] = "vnc_motor"
    return Connectome(
        body_ids=np.arange(1000, 1000 + n, dtype=np.int64),
        superclass=superclass,
        cell_class=cell_class,
        cell_type=np.array([""] * n, dtype="<U16"),
        sign=rng.choice(np.array([-1, 1], dtype=np.int8), size=n),
        pre=pre[order],
        post=post[order],
        count=rng.integers(1, 6, size=e).astype(np.int32)[order],
    )
