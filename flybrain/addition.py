"""足し算の問題。数字の入れ方（スイッチ）と、答えの読み方（グループ）。

入れ方: 数字を位ごとに分け、位ごとに10個のスイッチを用意する。
        オンにしたスイッチの、担当の入力ニューロンを発火させる。オンにする決まりは2通り。
        - one_hot（1個だけ光らせる）: その位の数字のスイッチ1個だけをオンにする。
        - thermometer（個数分光らせる）: 数字がNなら、端からN個をオンにする。0なら1個もオンにしない。
          数字は9までなので、10個目は使わない。近い数ほど、発火するニューロンが重なる。
読み方: 答えを位ごとに分け、位ごとに数字のグループを用意する。
        活動の平均が一番大きいグループの数字を、その位の答えとする。
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
import torch.nn.functional as F

ENCODINGS = ("one_hot", "thermometer")


def n_places(number: int) -> int:
    """その数を書くのに要る桁の数。"""
    return len(str(int(number)))


def digits(numbers: np.ndarray, places: int) -> np.ndarray:
    """数を位ごとの数字に分ける。上の位が先。形は [数の個数, 桁の数]。"""
    numbers = np.asarray(numbers, dtype=np.int64)
    return np.stack([(numbers // 10**k) % 10 for k in range(places - 1, -1, -1)], axis=1)


def group_sizes(max_number: int) -> list[int]:
    """答えの位ごとの、グループの数。上の位が先。

    一番上の位は、出てくる数字の分だけ。0〜99 どうしの足し算なら、答えは最大198なので [2, 10, 10]。
    """
    largest = 2 * int(max_number)
    places = n_places(largest)
    return [largest // 10 ** (places - 1) + 1] + [10] * (places - 1)


@dataclasses.dataclass(frozen=True)
class AdditionTask:
    """足し算の問題と、入力・出力の担当ニューロン。"""

    min_number: int
    max_number: int
    a: np.ndarray  # [問題の数] 1つ目の数
    b: np.ndarray  # [問題の数] 2つ目の数
    train: np.ndarray  # 学習用の問題の番号
    valid: np.ndarray  # 検証用の問題の番号
    test: np.ndarray  # テスト用の問題の番号
    input_neurons: np.ndarray  # [スイッチの数, 1スイッチあたりの数] ニューロンの番号
    output_neurons: np.ndarray  # [グループの数, 1グループあたりの数] ニューロンの番号
    encoding: str = "one_hot"  # 数字の入れ方。one_hot（1個だけ光らせる）か thermometer（個数分光らせる）

    @property
    def input_places(self) -> int:
        return n_places(self.max_number)

    @property
    def group_sizes(self) -> list[int]:
        return group_sizes(self.max_number)

    @property
    def n_problems(self) -> int:
        return int(self.a.shape[0])

    def switches(self, problems: np.ndarray) -> np.ndarray:
        """問題ごとに、その数字のスイッチの番号。形は [問題の数, 2 × 桁の数]。

        スイッチの番号 = 何番目の数か × (桁の数 × 10) + 何番目の位か × 10 + 数字
        one_hot では、これがそのままオンになるスイッチ。
        """
        places = self.input_places
        per_number = places * 10
        offsets = np.arange(places) * 10
        first = digits(self.a[problems], places) + offsets
        second = digits(self.b[problems], places) + offsets + per_number
        return np.concatenate([first, second], axis=1)

    def switch_mask(self, problems: np.ndarray) -> np.ndarray:
        """問題ごとに、どのスイッチがオンか。形は [問題の数, スイッチの数] の真偽。"""
        problems = np.atleast_1d(np.asarray(problems))
        places = self.input_places
        # [問題の数, 2 × 桁の数] の数字。並びは、1つ目の数の上の位から、2つ目の数の下の位まで。
        both = np.concatenate([digits(self.a[problems], places), digits(self.b[problems], places)], axis=1)
        position = np.arange(10)  # 位の中での、スイッチの番号
        if self.encoding == "one_hot":
            on = position == both[:, :, None]
        elif self.encoding == "thermometer":
            on = position < both[:, :, None]
        else:
            raise ValueError(f"知らない入れ方: {self.encoding}")
        return on.reshape(problems.shape[0], -1)

    def labels(self, problems: np.ndarray) -> np.ndarray:
        """問題ごとの、答えの位ごとの数字。上の位が先。"""
        return digits(self.a[problems] + self.b[problems], len(self.group_sizes))


def build_task(
    input_candidates: np.ndarray,
    output_candidates: np.ndarray,
    *,
    min_number: int,
    max_number: int,
    neurons_per_switch: int,
    neurons_per_group: int,
    n_train: int,
    n_valid: int,
    n_test: int,
    seed: int,
    encoding: str = "one_hot",
) -> AdditionTask:
    """問題を作って3つに分け、入力・出力の担当ニューロンを乱数で決める。

    担当は、候補を乱数で混ぜて、前から同じ数ずつ配る。1個のニューロンが入るのは1か所だけ。
    """
    if min_number != 0:
        raise ValueError("今は、0から始まる範囲だけを扱う")
    if encoding not in ENCODINGS:
        raise ValueError(f"知らない入れ方: {encoding}（使えるのは {', '.join(ENCODINGS)}）")
    input_seq, output_seq, split_seq = np.random.SeedSequence([int(seed), 1]).spawn(3)

    n_switches = 2 * n_places(max_number) * 10
    n_groups = sum(group_sizes(max_number))
    need_in, need_out = n_switches * neurons_per_switch, n_groups * neurons_per_group
    if need_in > len(input_candidates):
        raise ValueError(f"入力の候補が足りない: {need_in} 個要るが、{len(input_candidates)} 個しかない")
    if need_out > len(output_candidates):
        raise ValueError(f"出力の候補が足りない: {need_out} 個要るが、{len(output_candidates)} 個しかない")
    if np.intersect1d(input_candidates, output_candidates).size:
        raise ValueError("入力の候補と出力の候補が重なっている")

    mixed_in = np.random.default_rng(input_seq).permutation(np.sort(input_candidates))
    mixed_out = np.random.default_rng(output_seq).permutation(np.sort(output_candidates))
    input_neurons = mixed_in[:need_in].reshape(n_switches, neurons_per_switch)
    output_neurons = mixed_out[:need_out].reshape(n_groups, neurons_per_group)

    numbers = np.arange(min_number, max_number + 1)
    a = np.repeat(numbers, numbers.shape[0])
    b = np.tile(numbers, numbers.shape[0])
    if n_train + n_valid + n_test != a.shape[0]:
        raise ValueError(f"問題の分け方の合計が、問題の数 {a.shape[0]} と合わない")
    order = np.random.default_rng(split_seq).permutation(a.shape[0])
    return AdditionTask(
        min_number=int(min_number),
        max_number=int(max_number),
        a=a,
        b=b,
        train=np.sort(order[:n_train]),
        valid=np.sort(order[n_train : n_train + n_valid]),
        test=np.sort(order[n_train + n_valid :]),
        input_neurons=input_neurons,
        output_neurons=output_neurons,
        encoding=encoding,
    )


class TaskTensors:
    """問題をネットワークに入れて、答えを読むための部品。CPUかGPUに置く。"""

    def __init__(self, task: AdditionTask, n_neurons: int, readout_scale: float, device="cpu"):
        self.task = task
        self.n_neurons = int(n_neurons)
        self.readout_scale = float(readout_scale)
        self.device = torch.device(device)
        everything = np.arange(task.n_problems)
        self.switch_mask = torch.as_tensor(task.switch_mask(everything), device=self.device)  # [P, スイッチの数] 真偽
        self.labels = torch.as_tensor(task.labels(everything), device=self.device)  # [P, 位の数]
        self.input_neurons = torch.as_tensor(task.input_neurons, dtype=torch.int64, device=self.device)
        self.output_neurons = torch.as_tensor(task.output_neurons, dtype=torch.int64, device=self.device)
        self.group_sizes = task.group_sizes

    def held(self, problems: torch.Tensor) -> torch.Tensor:
        """外から発火させるニューロン。形は [ニューロンの数, 問題の数] の真偽。"""
        problems = problems.to(self.device)
        on = self.switch_mask[problems]  # [B, スイッチの数]
        per_switch = self.input_neurons.shape[1]
        mask = torch.zeros(self.n_neurons, problems.shape[0], dtype=torch.bool, device=self.device)
        # スイッチごとのオン・オフを、担当のニューロンに広げる。1個のニューロンが入るスイッチは1つだけ。
        mask[self.input_neurons.reshape(-1)] = on.T.repeat_interleave(per_switch, dim=0)
        return mask

    def group_means(self, x: torch.Tensor) -> torch.Tensor:
        """グループごとの、出力ニューロンの活動の平均。形は [問題の数, グループの数]。"""
        groups, per_group = self.output_neurons.shape
        return x[self.output_neurons.reshape(-1)].reshape(groups, per_group, -1).mean(dim=1).T

    def score(self, x: torch.Tensor, problems: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """最後の活動から、誤差と正解・不正解を出す。

        誤差は、位ごとの交差エントロピーの合計（問題についての平均）。
        正解・不正解は [問題の数, 位の数] の真偽。全部の位が真なら、その問題は正解。
        """
        means = self.group_means(x) * self.readout_scale
        labels = self.labels[problems.to(self.device)]
        loss = means.new_zeros(())
        correct = []
        start = 0
        for place, size in enumerate(self.group_sizes):
            logits = means[:, start : start + size]
            loss = loss + F.cross_entropy(logits, labels[:, place])
            correct.append(logits.argmax(dim=1) == labels[:, place])
            start += size
        return loss, torch.stack(correct, dim=1)
