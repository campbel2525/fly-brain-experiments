"""シャッフルした配線。本物の配線と比べるための、でたらめな配線を作る。"""

from __future__ import annotations

import numpy as np

from flybrain.data import Connectome


def shuffle_receivers(connectome: Connectome, seed: int) -> Connectome:
    """接続の受け手だけを、乱数で入れ替える。

    送り手と重み（シナプスの数、符号）は、接続ごとにそのまま残る。
    受け手の並びを入れ替えるだけなので、ニューロンごとの「出ていく接続の数」と
    「入ってくる接続の数」は、本物の配線と変わらない。
    同じ送り手と受け手の組が2本以上できることや、自分自身への接続ができることはある。
    """
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 2]))
    return connectome.with_post(rng.permutation(connectome.post))
