"""小さな、でたらめな脳で、学習と記録が動くかを確かめる（CPUで動く）。"""

from __future__ import annotations

import csv
import json

import numpy as np
import torch

from flybrain.addition import TaskTensors, build_task
from flybrain.network import Network, Wiring
from flybrain.train import TrainSettings, log_columns, train, weight_change
from helpers import small_connectome


def make(seed: int = 1):
    c = small_connectome()
    task = build_task(
        c.olfactory_sensory_neurons(),
        c.motor_neurons(),
        min_number=0,
        max_number=9,  # 1桁 + 1桁。スイッチ20個、グループ12個。
        neurons_per_switch=1,
        neurons_per_group=2,
        n_train=70,
        n_valid=15,
        n_test=15,
        seed=seed,
    )
    wiring = Wiring(c.pre, c.post, c.n_neurons)
    network = Network(wiring, c.initial_weights(), sensitivity=1 / 10, steps=4)
    return network, TaskTensors(task, c.n_neurons, readout_scale=10.0)


def settings(max_loops: int) -> TrainSettings:
    return TrainSettings(
        learning_rate=0.02, batch_size=8, max_loops=max_loops, patience=100, seed=1,
        eval_batch_size=16, save_every=2, progress_every=0,
    )


def read_log(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_training_writes_records_and_reduces_loss(tmp_path):
    network, tensors = make()
    summary = train(network, tensors, settings(6), tmp_path, log=lambda _: None)

    rows = read_log(tmp_path / "log.csv")
    assert list(rows[0].keys()) == log_columns(2)
    assert [int(r["loop"]) for r in rows] == [0, 1, 2, 3, 4, 5, 6]
    assert rows[0]["train_loss"] == ""  # ループ0は学習の前
    assert int(rows[-1]["updates"]) == 6 * 9  # 70問 ÷ 8問 = 9回
    assert float(rows[-1]["train_loss"]) < float(rows[1]["train_loss"])

    saved = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert saved["loops_run"] == 6 and saved["stopped_early"] is False
    assert saved["test"]["problems"] == 15
    assert saved["test"]["place_names"] == ["tens", "ones"]
    assert 0.0 <= saved["test"]["accuracy"] <= 1.0
    assert saved["weight_change_at_best"]["rms_change"] >= 0
    assert summary["updates"] == saved["updates"]
    for name in ["last.pt", "best.pt", "loop_002.pt", "loop_004.pt", "loop_006.pt"]:
        assert (tmp_path / "weights" / name).exists()


def test_resume_gives_the_same_result(tmp_path):
    network, tensors = make()
    train(network, tensors, settings(4), tmp_path / "straight", log=lambda _: None)

    network, tensors = make()
    train(network, tensors, settings(2), tmp_path / "split", log=lambda _: None)
    network, tensors = make()
    train(network, tensors, settings(4), tmp_path / "split", resume=True, log=lambda _: None)

    straight = read_log(tmp_path / "straight" / "log.csv")
    split = read_log(tmp_path / "split" / "log.csv")
    assert len(straight) == len(split) == 5
    for a, b in zip(straight, split):
        for key in ["loop", "updates", "valid_accuracy", "train_accuracy"]:
            assert a[key] == b[key]
        for key in ["valid_loss", "train_loss"]:
            if a[key] != "":
                assert abs(float(a[key]) - float(b[key])) < 1e-4


def test_early_stop(tmp_path):
    network, tensors = make()
    stop = TrainSettings(
        learning_rate=0.0, batch_size=8, max_loops=10, patience=2, seed=1, eval_batch_size=16,
        save_every=0, progress_every=0,
    )
    summary = train(network, tensors, stop, tmp_path, log=lambda _: None)
    # 学習の量が0なので成績は変わらず、2ループで止まる。
    assert summary["loops_run"] == 2 and summary["stopped_early"] is True
    assert summary["best_loop"] == 0
    assert summary["weight_change_at_best"]["max_abs_change"] == 0.0


def test_weight_change():
    initial = torch.tensor([1.0, -2.0, 3.0, 4.0])
    final = torch.tensor([1.0, 2.0, 3.0, 6.0])
    change = weight_change(initial, final)
    assert change["fraction_sign_flipped"] == 0.25
    assert change["max_abs_change"] == 4.0
    assert np.isclose(change["mean_abs_change"], 1.5)
    assert change["fraction_changed_by_more_than_1"] == 0.5
