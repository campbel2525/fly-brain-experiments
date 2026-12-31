"""足し算の問題、数字の入れ方、答えの読み方を確かめる。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from flybrain.addition import TaskTensors, build_task, digits, group_sizes, n_places

N_NEURONS = 4000


def make_task(seed: int = 1, encoding: str = "one_hot"):
    return build_task(
        np.arange(0, 2639),
        np.arange(3000, 3815),
        min_number=0,
        max_number=99,
        neurons_per_switch=65,
        neurons_per_group=37,
        n_train=7000,
        n_valid=1500,
        n_test=1500,
        seed=seed,
        encoding=encoding,
    )


def test_digits_and_group_sizes():
    assert digits(np.array([24, 7, 198]), 3).tolist() == [[0, 2, 4], [0, 0, 7], [1, 9, 8]]
    assert n_places(99) == 2 and n_places(198) == 3
    assert group_sizes(99) == [2, 10, 10]
    assert group_sizes(9) == [2, 10]


def test_problems_and_split():
    task = make_task()
    assert task.n_problems == 10_000
    assert len(set(zip(task.a.tolist(), task.b.tolist()))) == 10_000
    assert task.a.min() == 0 and task.b.max() == 99
    assert (len(task.train), len(task.valid), len(task.test)) == (7000, 1500, 1500)
    together = np.concatenate([task.train, task.valid, task.test])
    assert np.array_equal(np.sort(together), np.arange(10_000))


def test_assignment_has_no_overlap():
    task = make_task()
    assert task.input_neurons.shape == (40, 65)
    assert task.output_neurons.shape == (22, 37)
    assert np.unique(task.input_neurons).size == 2600
    assert np.unique(task.output_neurons).size == 814
    assert task.input_neurons.max() < 2639
    assert task.output_neurons.min() >= 3000
    # 同じseedなら同じ担当、違うseedなら違う担当。
    assert np.array_equal(task.input_neurons, make_task().input_neurons)
    assert not np.array_equal(task.input_neurons, make_task(seed=2).input_neurons)


def test_switches_for_24_plus_7():
    task = make_task()
    problem = np.flatnonzero((task.a == 24) & (task.b == 7))
    # 1つ目の数：十の位「2」= 2番、一の位「4」= 14番。2つ目の数：十の位「0」= 20番、一の位「7」= 37番。
    assert task.switches(problem).tolist() == [[2, 14, 20, 37]]
    assert task.labels(problem).tolist() == [[0, 3, 1]]
    assert task.labels(np.flatnonzero((task.a == 99) & (task.b == 99))).tolist() == [[1, 9, 8]]


def test_held_mask_fires_only_the_assigned_neurons():
    task = make_task()
    tensors = TaskTensors(task, N_NEURONS, readout_scale=10.0)
    problems = torch.tensor([int(np.flatnonzero((task.a == 24) & (task.b == 7))[0]), 0, 9999])
    held = tensors.held(problems)
    assert held.shape == (N_NEURONS, 3)
    assert held.sum(dim=0).tolist() == [260, 260, 260]  # スイッチ4個 × 65個
    expected = np.sort(task.input_neurons[[2, 14, 20, 37]].reshape(-1))
    assert np.array_equal(np.flatnonzero(held[:, 0].numpy()), expected)
    # 0 + 0 は、「0」のスイッチ4個が入る。
    zero = np.sort(task.input_neurons[[0, 10, 20, 30]].reshape(-1))
    assert np.array_equal(np.flatnonzero(held[:, 1].numpy()), zero)


def test_score_reads_the_largest_group():
    task = make_task()
    tensors = TaskTensors(task, N_NEURONS, readout_scale=10.0)
    problems = torch.tensor([int(np.flatnonzero((task.a == 24) & (task.b == 7))[0])])  # 答えは 031
    x = torch.zeros(N_NEURONS, 1)

    def light(group: int) -> None:
        x[torch.as_tensor(task.output_neurons[group]), 0] = 1.0

    # グループの番号：百の位 0〜1、十の位 2〜11、一の位 12〜21。
    light(0), light(2 + 3), light(12 + 1)
    loss, correct = tensors.score(x, problems)
    assert correct.tolist() == [[True, True, True]]
    assert float(loss) < 0.01

    x.zero_()
    light(0), light(2 + 3), light(12 + 2)  # 一の位だけ間違い
    loss_wrong, correct = tensors.score(x, problems)
    assert correct.tolist() == [[True, True, False]]
    assert float(loss_wrong) > float(loss)


def test_build_task_checks_sizes():
    with pytest.raises(ValueError):
        build_task(
            np.arange(100), np.arange(3000, 3815), min_number=0, max_number=99, neurons_per_switch=65,
            neurons_per_group=37, n_train=7000, n_valid=1500, n_test=1500, seed=1,
        )
    with pytest.raises(ValueError):
        build_task(
            np.arange(2639), np.arange(3000, 3815), min_number=0, max_number=99, neurons_per_switch=65,
            neurons_per_group=37, n_train=7000, n_valid=1500, n_test=1000, seed=1,
        )


def test_one_hot_mask_is_the_same_as_before():
    """入れ方を足す前の作り方（その数字のスイッチの担当を発火させる）と、同じ結果になる。"""
    task = make_task()
    tensors = TaskTensors(task, N_NEURONS, readout_scale=10.0)
    everything = np.arange(task.n_problems)
    mask = task.switch_mask(everything)
    assert mask.shape == (10_000, 40) and (mask.sum(axis=1) == 4).all()
    rows = np.repeat(everything, 4)
    assert mask[rows, task.switches(everything).reshape(-1)].all()

    problems = torch.as_tensor(np.random.default_rng(0).choice(task.n_problems, size=50, replace=False))
    old = torch.zeros(N_NEURONS, 50, dtype=torch.bool)
    neurons = torch.as_tensor(task.input_neurons)[torch.as_tensor(task.switches(problems.numpy()))]
    old[neurons.reshape(50, -1).T, torch.arange(50)] = True
    assert torch.equal(tensors.held(problems), old)


def test_thermometer_lights_as_many_switches_as_the_digit():
    task = make_task(encoding="thermometer")
    assert np.array_equal(task.input_neurons, make_task().input_neurons)  # 担当は、入れ方によらず同じ

    def lit(a: int, b: int) -> list[int]:
        return np.flatnonzero(task.switch_mask(np.flatnonzero((task.a == a) & (task.b == b)))[0]).tolist()

    # 15 + 7：十の位「1」は0番の1個、一の位「5」は10〜14番の5個、2つ目の十の位「0」はなし、一の位「7」は30〜36番。
    assert lit(15, 7) == [0] + [10, 11, 12, 13, 14] + [30, 31, 32, 33, 34, 35, 36]
    assert lit(0, 0) == []
    assert lit(99, 99) == [s for s in range(40) if s % 10 != 9]

    everything = np.arange(task.n_problems)
    mask = task.switch_mask(everything)
    digit_sum = task.a // 10 + task.a % 10 + task.b // 10 + task.b % 10
    assert np.array_equal(mask.sum(axis=1), digit_sum)  # オンの数 ＝ 数字の合計
    assert not mask[:, [9, 19, 29, 39]].any()  # 10個目のスイッチは使わない
    # 近い数ほど重なる：5と6は5個が共通、5と9も5個が共通で、9のほうが4個多い。
    five, six, nine = (task.switch_mask(np.flatnonzero((task.a == n) & (task.b == 0)))[0] for n in (5, 6, 9))
    assert (five & six).sum() == 5 and six.sum() == 6 and (five & nine).sum() == 5 and nine.sum() == 9


def test_thermometer_held_mask():
    task = make_task(encoding="thermometer")
    tensors = TaskTensors(task, N_NEURONS, readout_scale=10.0)
    pick = [int(np.flatnonzero((task.a == a) & (task.b == b))[0]) for a, b in [(15, 7), (0, 0), (99, 99)]]
    held = tensors.held(torch.tensor(pick))
    assert held.sum(dim=0).tolist() == [13 * 65, 0, 36 * 65]
    expected = np.sort(task.input_neurons[[0, 10, 11, 12, 13, 14, 30, 31, 32, 33, 34, 35, 36]].reshape(-1))
    assert np.array_equal(np.flatnonzero(held[:, 0].numpy()), expected)
    # 答えの読み方は、入れ方によらず同じ。
    assert task.labels(np.array(pick)).tolist() == [[0, 2, 2], [0, 0, 0], [1, 9, 8]]


def test_unknown_encoding_is_rejected():
    with pytest.raises(ValueError):
        make_task(encoding="binary")
