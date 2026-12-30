"""データの扱いと、配線のシャッフルを確かめる。"""

from __future__ import annotations

import numpy as np

from flybrain.data import sign_from_transmitter
from flybrain.shuffle import shuffle_receivers
from helpers import small_connectome


def test_sign_from_transmitter():
    assert sign_from_transmitter("gaba") == -1
    assert sign_from_transmitter("Glutamate") == -1
    assert sign_from_transmitter("histamine") == -1
    assert sign_from_transmitter("acetylcholine") == 1
    assert sign_from_transmitter("dopamine") == 1
    assert sign_from_transmitter("unclear") == 1
    assert sign_from_transmitter(None) == 1


def test_initial_weights_are_sign_times_synapses():
    c = small_connectome()
    weights = c.initial_weights()
    assert weights.dtype == np.float32
    assert np.array_equal(np.abs(weights), c.count.astype(np.float32))
    assert np.array_equal(np.sign(weights), c.sign[c.pre].astype(np.float32))


def test_neuron_selection():
    c = small_connectome()
    assert np.array_equal(c.olfactory_sensory_neurons(), np.arange(30))
    assert np.array_equal(c.motor_neurons(), np.arange(90, 120))


def test_shuffle_keeps_senders_weights_and_degrees():
    c = small_connectome()
    s = shuffle_receivers(c, seed=1)
    n = c.n_neurons
    assert s.n_connections == c.n_connections
    assert not np.array_equal(s.post, c.post) or not np.array_equal(s.pre, c.pre)
    # 受け手の番号順に並んでいる。
    assert np.all(np.diff(s.post) >= 0)
    # ニューロンごとの、入ってくる接続の数と、出ていく接続の数は変わらない。
    assert np.array_equal(np.bincount(s.post, minlength=n), np.bincount(c.post, minlength=n))
    assert np.array_equal(np.bincount(s.pre, minlength=n), np.bincount(c.pre, minlength=n))
    # 送り手と重みの組は、接続ごとにそのまま残る。
    original = sorted(zip(c.pre.tolist(), c.initial_weights().tolist()))
    shuffled = sorted(zip(s.pre.tolist(), s.initial_weights().tolist()))
    assert original == shuffled
    # つながる相手は変わっている。
    same_pairs = set(zip(c.pre.tolist(), c.post.tolist())) & set(zip(s.pre.tolist(), s.post.tolist()))
    assert len(same_pairs) < 0.5 * c.n_connections
    # 同じseedなら同じ結果。
    again = shuffle_receivers(c, seed=1)
    assert np.array_equal(again.post, s.post) and np.array_equal(again.pre, s.pre)
