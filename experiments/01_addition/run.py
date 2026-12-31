"""検証1. ハエの重みと入出力を使った足し算の学習。

使い方（リポジトリの一番上のフォルダで）:

    # 学習なしで信号を流して、出力まで届くかを見る（CPUで動く）
    uv run python -I experiments/01_addition/run.py check

    # 重みは直さずに、1回分の計算の時間とメモリを測る
    uv run python -I experiments/01_addition/run.py bench

    # 学習する（GPUを使う）。本物の配線と、でたらめにつなぎ直した配線（shuffled）
    uv run python -I experiments/01_addition/run.py train --wiring real
    uv run python -I experiments/01_addition/run.py train --wiring shuffled

    # 数字の入れ方を「個数分光らせる」に変えて動かす（どのコマンドにも付けられる）
    uv run python -I experiments/01_addition/run.py train --wiring real --encoding thermometer

条件は、同じフォルダの config.toml に書いてある。記録は results/ の下にできる。
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import torch

from flybrain import data as fly_data
from flybrain.addition import ENCODINGS, TaskTensors, build_task, group_sizes, n_places
from flybrain.network import Network, Wiring
from flybrain.shuffle import shuffle_receivers
from flybrain.train import TrainSettings, evaluate, train

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "config.toml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "rb") as handle:
        return tomllib.load(handle)


def check_config(config: dict, connectome: fly_data.Connectome) -> None:
    """条件のファイルに書いた数が、データや計算と合っているかを確かめる。"""
    problems = []
    task, inp, out = config["task"], config["input"], config["output"]
    if connectome.n_neurons != config["data"]["neurons"]:
        problems.append(f"ニューロンの数: データは {connectome.n_neurons}")
    if connectome.n_connections != config["data"]["connections"]:
        problems.append(f"接続の数: データは {connectome.n_connections}")
    if 2 * n_places(task["max_number"]) * 10 != inp["switches"]:
        problems.append("スイッチの数が、足し算の範囲と合わない")
    if sum(group_sizes(task["max_number"])) != out["groups"]:
        problems.append("グループの数が、足し算の範囲と合わない")
    if (task["max_number"] - task["min_number"] + 1) ** 2 != task["problems"]:
        problems.append("問題の数が、足し算の範囲と合わない")
    if task["train"] + task["valid"] + task["test"] != task["problems"]:
        problems.append("問題の分け方の合計が、問題の数と合わない")
    if inp["neurons"] != "olfactory_sensory" or out["neurons"] != "motor":
        problems.append("入力は olfactory_sensory、出力は motor だけを扱える")
    if problems:
        raise SystemExit("config.toml を確かめてください:\n  " + "\n  ".join(problems))


def pick_encoding(args: argparse.Namespace, config: dict) -> str:
    """数字の入れ方。コマンドで指定がなければ、config.toml の値（なければ one_hot）。"""
    return args.encoding or config["input"].get("encoding", "one_hot")


def build(config: dict, wiring_kind: str, device: str, encoding: str = "one_hot"):
    """データを読んで、配線・ネットワーク・問題を組み立てる。"""
    started = time.perf_counter()
    connectome = fly_data.load()
    check_config(config, connectome)
    seed = int(config["training"]["seed"])

    # 入力・出力に使うニューロンは、本物の配線でもシャッフルした配線でも同じにする。
    task = build_task(
        connectome.olfactory_sensory_neurons(),
        connectome.motor_neurons(),
        min_number=config["task"]["min_number"],
        max_number=config["task"]["max_number"],
        neurons_per_switch=config["input"]["neurons_per_switch"],
        neurons_per_group=config["output"]["neurons_per_group"],
        n_train=config["task"]["train"],
        n_valid=config["task"]["valid"],
        n_test=config["task"]["test"],
        seed=seed,
        encoding=encoding,
    )
    if wiring_kind == "shuffled":
        connectome = shuffle_receivers(connectome, seed)
    elif wiring_kind != "real":
        raise SystemExit(f"知らない配線: {wiring_kind}")

    runtime = config.get("runtime", {})
    wiring = Wiring(
        connectome.pre,
        connectome.post,
        connectome.n_neurons,
        device=device,
        method=runtime.get("matmul", "auto"),
        chunk=runtime.get("chunk", 8),
    )
    network = Network(
        wiring,
        connectome.initial_weights(),
        sensitivity=1.0 / config["model"]["sensitivity_denominator"],
        steps=config["model"]["steps"],
    )
    tensors = TaskTensors(task, connectome.n_neurons, config["output"]["readout_scale"], device=device)
    print(
        f"準備：配線 {wiring_kind}、ニューロン {connectome.n_neurons:,} 個、接続 {connectome.n_connections:,} 本、"
        f"装置 {device}、掛け算 {wiring.method}、入れ方 {encoding}（{time.perf_counter() - started:.0f} 秒）",
        flush=True,
    )
    return connectome, task, network, tensors


def shown(path: Path) -> Path:
    """表示や記録に書くときの場所。リポジトリの中なら、一番上のフォルダからの位置にする。"""
    return path.relative_to(fly_data.REPO_ROOT) if path.is_relative_to(fly_data.REPO_ROOT) else path


def pick_device(requested: str) -> str:
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("GPUが使えません。--device cpu を付けるか、環境を確かめてください。")
    return requested


def command_check(args: argparse.Namespace) -> int:
    """学習なしで信号を流して、活動の広がり方と、出力ニューロンへの届き方を表示する。"""
    config = load_config()
    device = pick_device(args.device)
    connectome, task, network, tensors = build(config, args.wiring, device, pick_encoding(args, config))
    rng = np.random.default_rng(np.random.SeedSequence([int(config["training"]["seed"]), 4]))
    problems = np.sort(rng.choice(task.train, size=min(args.problems, len(task.train)), replace=False))
    batch = torch.as_tensor(problems, device=device)
    held = tensors.held(batch)
    out_idx = tensors.output_neurons.reshape(-1)

    started = time.perf_counter()
    with torch.no_grad():
        states = network(held, return_all=True)
    seconds = time.perf_counter() - started

    fired = held.sum(dim=0).float()
    print(f"\n問題 {len(problems)} 問を、学習なしで {network.steps} 回流した（{seconds:.1f} 秒）")
    print(f"外から発火させた入力ニューロンの数：最小 {int(fired.min())}、平均 {float(fired.mean()):.0f}、最大 {int(fired.max())}")
    print("回  活動の大きさの平均  少しでも活動(>0.01)  張り付き(>0.99)  出力ニューロンの大きさの平均  出力の張り付き")
    for step, x in enumerate(states):
        size = x.abs()
        out_size = size[out_idx]
        print(
            f"{step:>2}  {float(size.mean()):>18.4f}  {float((size > 0.01).float().mean()):>18.1%}"
            f"  {float((size > 0.99).float().mean()):>13.1%}  {float(out_size.mean()):>26.4f}"
            f"  {float((out_size > 0.99).float().mean()):>13.1%}"
        )

    final = states[-1]
    means = tensors.group_means(final)  # [問題, グループ]
    with torch.no_grad():
        loss, correct = tensors.score(final, batch)
    chance = float(np.prod([1.0 / s for s in tensors.group_sizes]))
    print("\n出力のグループ（最後の回）")
    print(f"  グループの平均の大きさ: {float(means.abs().mean()):.4f}")
    print(f"  問題による違い（グループごとの、問題のあいだの標準偏差の平均）: {float(means.std(dim=0).mean()):.4f}")
    print(f"  学習の前の誤差: {float(loss):.4f}")
    print(f"  学習の前の正解率: {float(correct.all(dim=1).float().mean()):.4f}（当てずっぽうの目安 {chance:.4f}）")
    return 0


def command_bench(args: argparse.Namespace) -> int:
    """重みは直さずに、1回分の計算（流す → 誤差 → 重みの傾き）の時間とメモリを測る。"""
    config = load_config()
    device = pick_device(args.device)
    _, task, network, tensors = build(config, args.wiring, device, pick_encoding(args, config))
    dev = torch.device(device)
    batch_size = config["training"]["batch_size"]

    def sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    forward_times, backward_times = [], []
    for repeat in range(args.repeats):
        batch = torch.as_tensor(task.train[repeat * batch_size : (repeat + 1) * batch_size], device=device)
        sync()
        started = time.perf_counter()
        loss, _ = tensors.score(network(tensors.held(batch)), batch)
        sync()
        forward_times.append(time.perf_counter() - started)
        network.weights.grad = None
        started = time.perf_counter()
        loss.backward()
        sync()
        backward_times.append(time.perf_counter() - started)
        gradient = network.weights.grad
        print(
            f"{repeat + 1} 回目  流す {forward_times[-1]:.2f} 秒  傾き {backward_times[-1]:.2f} 秒  誤差 {loss.item():.4f}"
            f"  傾きの大きさの平均 {float(gradient.abs().mean()):.3e}  0でない傾き {float((gradient != 0).float().mean()):.1%}"
            f"  数でない値 {int((~torch.isfinite(gradient)).sum())}",
            flush=True,
        )

    # 1回目は準備の時間が入るので、2回目からの平均を使う。
    forward = float(np.mean(forward_times[1:] or forward_times))
    backward = float(np.mean(backward_times[1:] or backward_times))
    updates = -(-len(task.train) // batch_size)
    eval_batches = -(-len(task.valid) // batch_size)
    per_loop = updates * (forward + backward) + eval_batches * forward
    print(f"\n1回分（{batch_size} 問）：流す {forward:.2f} 秒 + 傾き {backward:.2f} 秒")
    print(f"1ループの見込み：{per_loop / 60:.1f} 分（直し {updates} 回 + 検証用 {len(task.valid):,} 問）")
    print(f"{config['training']['max_loops']} ループの見込み：{per_loop * config['training']['max_loops'] / 3600:.1f} 時間")
    if dev.type == "cuda":
        print(f"GPUのメモリの最大：{torch.cuda.max_memory_allocated(dev) / 2**30:.2f} GB")
    return 0


def command_train(args: argparse.Namespace) -> int:
    config = load_config()
    device = pick_device(args.device)
    training, runtime = config["training"], config.get("runtime", {})
    settings = TrainSettings(
        learning_rate=training["learning_rate"],
        batch_size=training["batch_size"],
        max_loops=training["max_loops"] if args.max_loops is None else args.max_loops,
        patience=training["patience"],
        seed=training["seed"],
        eval_batch_size=runtime.get("eval_batch_size", 64),
        save_every=runtime.get("save_every", 5),
        progress_every=runtime.get("progress_every", 50),
    )
    limited = args.limit_train is not None or args.limit_eval is not None or args.max_loops is not None
    encoding = pick_encoding(args, config)
    # 記録のフォルダ：1個だけ光らせる入れ方は real / shuffled。ほかの入れ方は、名前の後ろに入れ方を付ける。
    default_name = args.wiring + ("" if encoding == "one_hot" else f"_{encoding}") + ("_trial" if limited else "")
    out_dir = (HERE / "results" / (args.name or default_name)).resolve()
    if (out_dir / "log.csv").exists() and not (args.resume or args.overwrite):
        raise SystemExit(f"{shown(out_dir)} に、前の記録があります。続きなら --resume、やり直すなら --overwrite を付けてください。")

    if args.resume and (out_dir / "assignment.npz").exists():
        # 前の記録と、入れ方が食い違ったまま続きを動かさない。入れ方の記録がない古い記録は one_hot。
        with np.load(out_dir / "assignment.npz") as previous:
            before = str(previous["encoding"]) if "encoding" in previous.files else "one_hot"
        if before != encoding:
            raise SystemExit(f"{shown(out_dir)} の記録は入れ方 {before} で作られています。いまの指定は {encoding} です。")

    connectome, task, network, tensors = build(config, args.wiring, device, encoding)
    train_problems = task.train if args.limit_train is None else task.train[: args.limit_train]
    valid_problems = task.valid if args.limit_eval is None else task.valid[: args.limit_eval]
    test_problems = task.test if args.limit_eval is None else task.test[: args.limit_eval]

    out_dir.mkdir(parents=True, exist_ok=True)
    shown_dir = shown(out_dir)
    shutil.copyfile(CONFIG_PATH, out_dir / "config_used.toml")
    with open(out_dir / "config_used.toml", "a", encoding="utf-8") as handle:
        handle.write(
            "\n# この実行で実際に使った値。上の [input] encoding と [training] max_loops より、こちらが優先。\n"
            f'[run]\nwiring = "{args.wiring}"\nencoding = "{encoding}"\nmax_loops = {settings.max_loops}\n'
        )
    np.savez(
        out_dir / "assignment.npz",
        input_neurons=task.input_neurons,
        output_neurons=task.output_neurons,
        input_body_ids=connectome.body_ids[task.input_neurons],
        output_body_ids=connectome.body_ids[task.output_neurons],
        train=train_problems,
        valid=valid_problems,
        test=test_problems,
        a=task.a,
        b=task.b,
        encoding=np.array(encoding),
    )
    print(
        f"学習：学習用 {len(train_problems):,} 問、検証用 {len(valid_problems):,} 問、テスト用 {len(test_problems):,} 問、"
        f"最大 {settings.max_loops} ループ。記録は {shown_dir}",
        flush=True,
    )
    train(
        network,
        tensors,
        settings,
        out_dir,
        train_problems=train_problems,
        valid_problems=valid_problems,
        test_problems=test_problems,
        resume=args.resume,
        log=lambda message: print(message, flush=True),
    )
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    """保存してある重みで、テスト用の問題を解かせる。"""
    config = load_config()
    device = pick_device(args.device)
    _, task, network, tensors = build(config, args.wiring, device, pick_encoding(args, config))
    saved = torch.load(args.weights, map_location=device, weights_only=True)
    with torch.no_grad():
        network.weights.copy_(saved["weights"].to(device))
    result = evaluate(network, tensors, task.test, config.get("runtime", {}).get("eval_batch_size", 64))
    print(f"テスト用 {result['problems']:,} 問  正解率 {result['accuracy']:.4f}  誤差 {result['loss']:.4f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="検証1. ハエの重みと入出力を使った足し算の学習")
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="学習なしで信号を流して確かめる")
    check.add_argument("--wiring", choices=["real", "shuffled"], default="real")
    check.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    check.add_argument("--problems", type=int, default=32)
    check.add_argument("--encoding", choices=list(ENCODINGS), help="数字の入れ方。one_hot：1個だけ光らせる。thermometer：個数分光らせる")
    check.set_defaults(run=command_check)

    bench = commands.add_parser("bench", help="重みは直さずに、1回分の計算の時間とメモリを測る")
    bench.add_argument("--wiring", choices=["real", "shuffled"], default="real")
    bench.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--encoding", choices=list(ENCODINGS), help="数字の入れ方。one_hot：1個だけ光らせる。thermometer：個数分光らせる")
    bench.set_defaults(run=command_bench)

    training = commands.add_parser("train", help="学習する")
    training.add_argument("--wiring", choices=["real", "shuffled"], required=True)
    training.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    training.add_argument("--encoding", choices=list(ENCODINGS), help="数字の入れ方。one_hot：1個だけ光らせる。thermometer：個数分光らせる")
    training.add_argument("--name", help="記録を置くフォルダの名前（results/ の下）")
    training.add_argument("--resume", action="store_true", help="前の記録の続きから始める")
    training.add_argument("--overwrite", action="store_true", help="前の記録を消して、やり直す")
    training.add_argument("--max-loops", type=int, help="試しに動かすとき用。ループの数の上限を変える")
    training.add_argument("--limit-train", type=int, help="試しに動かすとき用。学習用の問題を減らす")
    training.add_argument("--limit-eval", type=int, help="試しに動かすとき用。検証用とテスト用の問題を減らす")
    training.set_defaults(run=command_train)

    evaluation = commands.add_parser("evaluate", help="保存した重みで、テスト用の問題を解かせる")
    evaluation.add_argument("--wiring", choices=["real", "shuffled"], required=True)
    evaluation.add_argument("--weights", type=Path, required=True)
    evaluation.add_argument("--encoding", choices=list(ENCODINGS), help="数字の入れ方。one_hot：1個だけ光らせる。thermometer：個数分光らせる")
    evaluation.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    evaluation.set_defaults(run=command_evaluate)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
