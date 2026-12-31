"""学習と記録。

ループ（学習用の問題を1周すること）ごとに、時間・正解率・誤差を ``log.csv`` に1行ずつ書く。
終わったら、テスト用の問題での成績と、重みの変わり方を ``summary.json`` に書く。
"""

from __future__ import annotations

import csv
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from flybrain.addition import TaskTensors
from flybrain.network import Network


@dataclasses.dataclass(frozen=True)
class TrainSettings:
    learning_rate: float  # 1回に動かす量
    batch_size: int  # 1回に入れる問題の数
    max_loops: int  # ループの数の上限
    patience: int  # 検証用の誤差が、この回数続けて下がらなければ止める
    seed: int
    eval_batch_size: int = 64
    save_every: int = 5  # このループ数ごとに、重みを別の名前でも残す
    progress_every: int = 50  # この回数の直しごとに、途中経過を表示する（0なら表示しない）


def _place_names(n_places: int) -> list[str]:
    names = ["ones", "tens", "hundreds", "thousands", "ten_thousands"]
    return names[:n_places][::-1]  # 上の位が先


def log_columns(n_places: int) -> list[str]:
    places = _place_names(n_places)
    return (
        ["loop", "train_seconds", "eval_seconds", "total_seconds", "updates"]
        + ["train_loss", "train_accuracy"]
        + [f"train_accuracy_{p}" for p in places]
        + ["valid_loss", "valid_accuracy"]
        + [f"valid_accuracy_{p}" for p in places]
        + ["gpu_max_memory_mb"]
    )


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _gpu_max_memory_mb(device: torch.device) -> float | str:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
    return ""


class _Tally:
    """誤差と正解の数を足していく。"""

    def __init__(self, n_places: int):
        self.problems = 0
        self.loss_sum = 0.0
        self.all_correct = 0
        self.place_correct = np.zeros(n_places, dtype=np.int64)

    def add(self, loss: torch.Tensor, correct: torch.Tensor) -> None:
        count = int(correct.shape[0])
        self.problems += count
        self.loss_sum += float(loss) * count
        self.all_correct += int(correct.all(dim=1).sum())
        self.place_correct += correct.sum(dim=0).cpu().numpy()

    def result(self) -> dict:
        total = max(self.problems, 1)
        return {
            "problems": self.problems,
            "loss": self.loss_sum / total,
            "accuracy": self.all_correct / total,
            "place_accuracy": [float(v) / total for v in self.place_correct],
        }


@torch.no_grad()
def evaluate(network: Network, tensors: TaskTensors, problems: np.ndarray, batch_size: int) -> dict:
    """重みを直さずに、問題を解かせて成績を出す。"""
    device = network.weights.device
    tally = _Tally(len(tensors.group_sizes))
    for start in range(0, len(problems), batch_size):
        batch = torch.as_tensor(problems[start : start + batch_size], device=device)
        loss, correct = tensors.score(network(tensors.held(batch)), batch)
        tally.add(loss, correct)
    return tally.result()


def weight_change(initial: torch.Tensor, final: torch.Tensor) -> dict:
    """重みが、最初の値からどれだけ変わったか。"""
    initial = initial.detach().double().cpu()
    final = final.detach().double().cpu()
    delta = final - initial
    initial_rms = float(initial.pow(2).mean().sqrt())
    stacked = torch.stack([initial, final])
    correlation = float(torch.corrcoef(stacked)[0, 1]) if initial.numel() > 1 else float("nan")
    return {
        "mean_abs_change": float(delta.abs().mean()),
        "rms_change": float(delta.pow(2).mean().sqrt()),
        "max_abs_change": float(delta.abs().max()),
        "initial_rms": initial_rms,
        "rms_change_over_initial_rms": float(delta.pow(2).mean().sqrt()) / initial_rms if initial_rms else float("nan"),
        "fraction_changed_by_more_than_1": float((delta.abs() > 1).double().mean()),
        "fraction_sign_flipped": float((torch.sign(final) != torch.sign(initial)).double().mean()),
        "correlation_with_initial": correlation,
    }


def _save(obj, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def _is_better(loss: float, best_loss: float) -> bool:
    """検証用の誤差が下がったら「良くなった」とする。

    正解率では判定しない。正解率が低いうちは、たまたまの上下で判定が決まってしまうため。
    """
    return loss < best_loss


def best_from_log(rows: list[dict]) -> dict:
    """記録（log.csv の行）から、どのループが一番良かったかを数え直す。"""
    best = {"best_loop": 0, "best_accuracy": -1.0, "best_loss": float("inf"), "loops_without_improvement": 0}
    for row in rows:
        loop, loss = int(row["loop"]), float(row["valid_loss"])
        if loop == 0 or _is_better(loss, best["best_loss"]):
            best = {
                "best_loop": loop,
                "best_accuracy": float(row["valid_accuracy"]),
                "best_loss": loss,
                "loops_without_improvement": 0,
            }
        else:
            best["loops_without_improvement"] += 1
    return best


def train(
    network: Network,
    tensors: TaskTensors,
    settings: TrainSettings,
    out_dir: Path,
    *,
    train_problems: np.ndarray | None = None,
    valid_problems: np.ndarray | None = None,
    test_problems: np.ndarray | None = None,
    resume: bool = False,
    log=print,
) -> dict:
    """学習して、記録を ``out_dir`` に書く。最後の成績をまとめた辞書を返す。"""
    task = tensors.task
    train_problems = task.train if train_problems is None else train_problems
    valid_problems = task.valid if valid_problems is None else valid_problems
    test_problems = task.test if test_problems is None else test_problems

    device = network.weights.device
    n_places = len(tensors.group_sizes)
    columns = log_columns(n_places)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = out_dir / "weights"
    weights_dir.mkdir(exist_ok=True)
    log_path = out_dir / "log.csv"
    last_path = weights_dir / "last.pt"
    best_path = weights_dir / "best.pt"

    initial = network.weights.detach().cpu().clone()
    optimizer = torch.optim.Adam([network.weights], lr=settings.learning_rate)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    state = {
        "loop": 0,
        "updates": 0,
        "total_seconds": 0.0,
        "best_loop": 0,
        "best_accuracy": -1.0,
        "best_loss": float("inf"),
        "loops_without_improvement": 0,
    }

    def write_row(row: dict) -> None:
        with open(log_path, "a", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=columns).writerow(row)

    def row_for(loop: int, train_seconds, eval_seconds, train_result, valid_result) -> dict:
        row = {
            "loop": loop,
            "train_seconds": "" if train_seconds is None else round(train_seconds, 2),
            "eval_seconds": round(eval_seconds, 2),
            "total_seconds": round(state["total_seconds"], 2),
            "updates": state["updates"],
            "train_loss": "" if train_result is None else round(train_result["loss"], 6),
            "train_accuracy": "" if train_result is None else round(train_result["accuracy"], 6),
            "valid_loss": round(valid_result["loss"], 6),
            "valid_accuracy": round(valid_result["accuracy"], 6),
            "gpu_max_memory_mb": _gpu_max_memory_mb(device),
        }
        for i, place in enumerate(_place_names(n_places)):
            row[f"train_accuracy_{place}"] = "" if train_result is None else round(train_result["place_accuracy"][i], 6)
            row[f"valid_accuracy_{place}"] = round(valid_result["place_accuracy"][i], 6)
        return row

    def checkpoint() -> dict:
        return {
            "state": dict(state),
            "weights": network.weights.detach().cpu(),
            "optimizer": optimizer.state_dict(),
        }

    if resume and last_path.exists():
        saved = torch.load(last_path, map_location=device, weights_only=True)
        with torch.no_grad():
            network.weights.copy_(saved["weights"].to(device))
        optimizer.load_state_dict(saved["optimizer"])
        state.update(saved["state"])
        # 一番良かったループを、記録から数え直す（止める条件を変えたあとに再開しても、食い違わないように）。
        with open(log_path, newline="", encoding="utf-8") as handle:
            rows = [row for row in csv.DictReader(handle) if int(row["loop"]) <= state["loop"]]
        state.update(best_from_log(rows))
        if torch.load(best_path, map_location="cpu", weights_only=True)["loop"] != state["best_loop"]:
            numbered = weights_dir / f"loop_{state['best_loop']:03d}.pt"
            if state["best_loop"] == state["loop"]:
                _save({"loop": state["loop"], "weights": network.weights.detach().cpu()}, best_path)
            elif numbered.exists():
                _save(torch.load(numbered, map_location="cpu", weights_only=True), best_path)
            else:
                raise RuntimeError(f"一番良かったループ {state['best_loop']} の重みが残っていない")
        log(f"再開：ループ {state['loop']} の続きから（これまでの最良はループ {state['best_loop']}）")
    else:
        with open(log_path, "w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=columns).writeheader()
        # ループ0：学習の前の成績。
        started = time.perf_counter()
        valid_result = evaluate(network, tensors, valid_problems, settings.eval_batch_size)
        _sync(device)
        eval_seconds = time.perf_counter() - started
        state["total_seconds"] += eval_seconds
        state["best_accuracy"], state["best_loss"] = valid_result["accuracy"], valid_result["loss"]
        write_row(row_for(0, None, eval_seconds, None, valid_result))
        _save({"loop": 0, "weights": network.weights.detach().cpu()}, best_path)
        _save(checkpoint(), last_path)
        log(
            f"ループ 0（学習の前）  検証用 正解率 {valid_result['accuracy']:.4f}  誤差 {valid_result['loss']:.4f}"
            f"  （{eval_seconds:.1f} 秒）"
        )

    for loop in range(state["loop"] + 1, settings.max_loops + 1):
        if state["loops_without_improvement"] >= settings.patience:
            break
        order_rng = np.random.default_rng(np.random.SeedSequence([int(settings.seed), 3, loop]))
        order = order_rng.permutation(train_problems)
        tally = _Tally(n_places)
        started = time.perf_counter()
        n_batches = (len(order) + settings.batch_size - 1) // settings.batch_size
        for batch_number, start in enumerate(range(0, len(order), settings.batch_size), 1):
            batch = torch.as_tensor(order[start : start + settings.batch_size], device=device)
            loss, correct = tensors.score(network(tensors.held(batch)), batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            state["updates"] += 1
            tally.add(loss.detach(), correct)
            if settings.progress_every and batch_number % settings.progress_every == 0:
                _sync(device)
                elapsed = time.perf_counter() - started
                log(
                    f"  ループ {loop}  {batch_number}/{n_batches} 回  誤差 {tally.loss_sum / tally.problems:.4f}"
                    f"  {elapsed:.0f} 秒"
                )
        _sync(device)
        train_seconds = time.perf_counter() - started
        train_result = tally.result()

        started = time.perf_counter()
        valid_result = evaluate(network, tensors, valid_problems, settings.eval_batch_size)
        _sync(device)
        eval_seconds = time.perf_counter() - started

        state["loop"] = loop
        state["total_seconds"] += train_seconds + eval_seconds
        improved = _is_better(valid_result["loss"], state["best_loss"])
        if improved:
            state["best_loop"] = loop
            state["best_accuracy"], state["best_loss"] = valid_result["accuracy"], valid_result["loss"]
            state["loops_without_improvement"] = 0
            _save({"loop": loop, "weights": network.weights.detach().cpu()}, best_path)
        else:
            state["loops_without_improvement"] += 1
        write_row(row_for(loop, train_seconds, eval_seconds, train_result, valid_result))
        _save(checkpoint(), last_path)
        if settings.save_every and loop % settings.save_every == 0:
            _save({"loop": loop, "weights": network.weights.detach().cpu()}, weights_dir / f"loop_{loop:03d}.pt")
        log(
            f"ループ {loop}  学習用 正解率 {train_result['accuracy']:.4f} 誤差 {train_result['loss']:.4f}"
            f"  検証用 正解率 {valid_result['accuracy']:.4f} 誤差 {valid_result['loss']:.4f}"
            f"  （学習 {train_seconds:.0f} 秒、検証 {eval_seconds:.0f} 秒）" + ("  ← 最良" if improved else "")
        )
    stopped_early = state["loop"] < settings.max_loops

    # 最後に、検証用の誤差が一番小さかったときの重みで、テスト用の問題を解かせる。
    best = torch.load(best_path, map_location=device, weights_only=True)
    with torch.no_grad():
        network.weights.copy_(best["weights"].to(device))
    started = time.perf_counter()
    test_result = evaluate(network, tensors, test_problems, settings.eval_batch_size)
    _sync(device)
    test_seconds = time.perf_counter() - started

    summary = {
        "loops_run": state["loop"],
        "updates": state["updates"],
        "stopped_early": bool(stopped_early),
        "best_loop": state["best_loop"],
        "valid_accuracy_at_best": state["best_accuracy"],
        "valid_loss_at_best": state["best_loss"],
        "test": {**test_result, "place_names": _place_names(n_places)},
        "test_seconds": round(test_seconds, 2),
        "total_seconds": round(state["total_seconds"], 2),
        "gpu_max_memory_mb": _gpu_max_memory_mb(device),
        "device": str(device),
        "problems": {"train": int(len(train_problems)), "valid": int(len(valid_problems)), "test": int(len(test_problems))},
        "weight_change_at_best": weight_change(initial, network.weights),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    log(
        f"テスト用 正解率 {test_result['accuracy']:.4f}  誤差 {test_result['loss']:.4f}"
        f"  （一番良かったのはループ {state['best_loop']}、全体 {state['total_seconds']:.0f} 秒）"
    )
    return summary
