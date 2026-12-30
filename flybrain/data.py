"""ハエの脳のデータ（MaleCNS v1.0）の取得と準備。

使い方（リポジトリの一番上のフォルダで）:

    uv run python -I -m flybrain.data download   # 公開元から3ファイルを取る
    uv run python -I -m flybrain.data prepare    # 読み込みやすい形に直す

取ってきたファイルは外から来たデータなので、読むときは ``-I`` を付けて動かす。
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/"

WEIGHTS_FILE = "connectome-weights-male-cns-v1.0-minconf-0.5.feather"
ANNOTATIONS_FILE = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
TRANSMITTERS_FILE = "body-neurotransmitters-male-cns-v1.0.feather"

# ファイル名と、大きさ（バイト）。取ったあとに、大きさが合っているかを確かめる。
RAW_FILES = {
    WEIGHTS_FILE: 1_051_241_946,
    ANNOTATIONS_FILE: 14_483_314,
    TRANSMITTERS_FILE: 43_282_834,
}

# 相手を抑制する（重みをマイナスにする）神経伝達物質。
INHIBITORY_TRANSMITTERS = ("gaba", "glutamate", "histamine")

# 準備したデータが、この数と合わなければ止める。以前に同じデータで数えた値。
EXPECTED = {
    "neurons": 166_700,
    "connections": 25_582_938,
    "synapses": 124_177_617,
    "inhibitory_neurons": 59_262,
    "olfactory_sensory_neurons": 2_639,
    "motor_neurons": 815,
}

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_PREPARED = REPO_ROOT / "data" / "prepared" / "malecns-v1.0.npz"


@dataclasses.dataclass(frozen=True)
class Connectome:
    """使うニューロンと、そのニューロンどうしの接続。

    接続は、受け手（post）の番号順、同じ受け手の中では送り手（pre）の番号順に並んでいる。
    """

    body_ids: np.ndarray  # [N] int64  データでのニューロンの番号
    superclass: np.ndarray  # [N] str    大きな種類（感覚、運動など）
    cell_class: np.ndarray  # [N] str    種類（嗅覚、視覚など）
    cell_type: np.ndarray  # [N] str    細かな種類
    sign: np.ndarray  # [N] int8   +1 = 興奮させる、-1 = 抑制する
    pre: np.ndarray  # [E] int32  送り手（0 から N-1）
    post: np.ndarray  # [E] int32  受け手（0 から N-1）
    count: np.ndarray  # [E] int32  シナプスの数

    @property
    def n_neurons(self) -> int:
        return int(self.body_ids.shape[0])

    @property
    def n_connections(self) -> int:
        return int(self.pre.shape[0])

    def initial_weights(self) -> np.ndarray:
        """重みの初期値。重み = 符号 × シナプス数。"""
        return (self.sign[self.pre].astype(np.float32)) * self.count.astype(np.float32)

    def olfactory_sensory_neurons(self) -> np.ndarray:
        """匂い（嗅覚）の感覚ニューロンの番号。小さい順。"""
        is_sensory = np.char.find(self.superclass, "sensory") >= 0
        return np.flatnonzero(is_sensory & (self.cell_class == "olfactory"))

    def motor_neurons(self) -> np.ndarray:
        """運動ニューロンの番号。小さい順。"""
        return np.flatnonzero(np.char.endswith(self.superclass, "_motor"))

    def with_post(self, new_post: np.ndarray) -> "Connectome":
        """受け手だけを入れ替えた配線を返す。並び順も直す。"""
        new_post = np.asarray(new_post, dtype=np.int32)
        order = np.lexsort((self.pre, new_post))
        return dataclasses.replace(
            self, pre=self.pre[order], post=new_post[order], count=self.count[order]
        )


def sign_from_transmitter(transmitter: str | None) -> int:
    """神経伝達物質の名前から、符号を決める。"""
    if transmitter is not None and transmitter.strip().lower() in INHIBITORY_TRANSMITTERS:
        return -1
    return 1


def summarize(c: Connectome) -> dict[str, int]:
    """確かめるための数を数える。"""
    negative_neuron = c.sign < 0
    return {
        "neurons": c.n_neurons,
        "connections": c.n_connections,
        "synapses": int(c.count.astype(np.int64).sum()),
        "inhibitory_neurons": int(negative_neuron.sum()),
        "inhibitory_connections": int(negative_neuron[c.pre].sum()),
        "olfactory_sensory_neurons": int(c.olfactory_sensory_neurons().shape[0]),
        "motor_neurons": int(c.motor_neurons().shape[0]),
    }


def download(raw_dir: Path = DEFAULT_RAW_DIR) -> None:
    """公開元から3ファイルを取る。大きさが合っているファイルは、取り直さない。"""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, expected_size in RAW_FILES.items():
        target = raw_dir / name
        if target.exists() and target.stat().st_size == expected_size:
            print(f"済み  {name}（{expected_size:,} バイト）", flush=True)
            continue
        partial = raw_dir / (name + ".part")
        started = time.perf_counter()
        print(f"取得  {name} ...", flush=True)
        with urllib.request.urlopen(BASE_URL + name, timeout=60) as response, open(partial, "wb") as out:
            while True:
                chunk = response.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        size = partial.stat().st_size
        if size != expected_size:
            raise RuntimeError(f"{name} の大きさが合わない: {size:,} バイト（期待は {expected_size:,}）")
        partial.replace(target)
        print(f"完了  {name}（{size:,} バイト、{time.perf_counter() - started:.0f} 秒）", flush=True)


def _strings(column) -> np.ndarray:
    """pyarrowの列を、文字列の配列にする。空は "" にする。"""
    return np.array([value or "" for value in column.to_pylist()], dtype=np.str_)


def prepare(raw_dir: Path = DEFAULT_RAW_DIR, out_path: Path = DEFAULT_PREPARED) -> Connectome:
    """生のデータから、使うニューロンと接続を取り出して保存する。

    - ニューロン: 種類（superclass）が付いているもの。
    - 接続: 両端が、そのニューロンの中にあるもの。
    - 符号: 送り手の神経伝達物質が GABA・グルタミン酸・ヒスタミンならマイナス。
    """
    import pyarrow.feather as feather  # 準備のときだけ使う

    started = time.perf_counter()

    ann = feather.read_table(raw_dir / ANNOTATIONS_FILE, columns=["bodyId", "superclass", "class", "type"])
    body = ann["bodyId"].to_numpy().astype(np.int64)
    superclass = _strings(ann["superclass"])
    keep = superclass != ""
    order = np.argsort(body[keep], kind="stable")
    body_ids = body[keep][order]
    if np.unique(body_ids).shape[0] != body_ids.shape[0]:
        raise RuntimeError("ニューロンの番号が重複している")
    superclass = superclass[keep][order]
    cell_class = _strings(ann["class"])[keep][order]
    cell_type = _strings(ann["type"])[keep][order]
    n = body_ids.shape[0]
    print(f"ニューロン {n:,} 個（{time.perf_counter() - started:.0f} 秒）", flush=True)

    nt = feather.read_table(raw_dir / TRANSMITTERS_FILE, columns=["body", "consensus_nt"])
    nt_body = nt["body"].to_numpy().astype(np.int64)
    nt_sign = np.array([sign_from_transmitter(v) for v in nt["consensus_nt"].to_pylist()], dtype=np.int8)
    nt_order = np.argsort(nt_body, kind="stable")
    nt_body, nt_sign = nt_body[nt_order], nt_sign[nt_order]
    position = np.minimum(np.searchsorted(nt_body, body_ids), nt_body.shape[0] - 1)
    found = nt_body[position] == body_ids
    sign = np.where(found, nt_sign[position], 1).astype(np.int8)  # 予測が無いものはプラス

    edges = feather.read_table(raw_dir / WEIGHTS_FILE, columns=["body_pre", "body_post", "weight"])
    raw_pre = edges["body_pre"].to_numpy()
    raw_post = edges["body_post"].to_numpy()
    raw_count = edges["weight"].to_numpy()
    print(f"生の接続 {raw_pre.shape[0]:,} 行（{time.perf_counter() - started:.0f} 秒）", flush=True)

    def to_index(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pos = np.minimum(np.searchsorted(body_ids, raw), n - 1)
        return pos, body_ids[pos] == raw

    pre_idx, pre_ok = to_index(raw_pre)
    post_idx, post_ok = to_index(raw_post)
    both = pre_ok & post_ok
    pre = pre_idx[both].astype(np.int32)
    post = post_idx[both].astype(np.int32)
    count = raw_count[both].astype(np.int32)
    del edges, raw_pre, raw_post, raw_count, pre_idx, post_idx, pre_ok, post_ok, both
    if count.min() < 1:
        raise RuntimeError("シナプスの数が1より小さい接続がある")
    edge_order = np.lexsort((pre, post))
    pre, post, count = pre[edge_order], post[edge_order], count[edge_order]

    connectome = Connectome(
        body_ids=body_ids,
        superclass=superclass,
        cell_class=cell_class,
        cell_type=cell_type,
        sign=sign,
        pre=pre,
        post=post,
        count=count,
    )
    counted = summarize(connectome)
    for key, value in counted.items():
        if key in EXPECTED:
            mark = "合う" if value == EXPECTED[key] else "合わない"
            print(f"  {key}: {value:,}（期待 {EXPECTED[key]:,}）{mark}", flush=True)
        else:
            print(f"  {key}: {value:,}", flush=True)
    if any(counted[key] != expected for key, expected in EXPECTED.items()):
        raise RuntimeError("準備したデータの数が、期待と合わない")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_name(out_path.name + ".tmp.npz")
    np.savez(
        temporary,
        body_ids=body_ids,
        superclass=superclass,
        cell_class=cell_class,
        cell_type=cell_type,
        sign=sign,
        pre=pre,
        post=post,
        count=count,
    )
    temporary.replace(out_path)
    print(f"保存 {out_path}（{out_path.stat().st_size:,} バイト、{time.perf_counter() - started:.0f} 秒）", flush=True)
    return connectome


def load(path: Path = DEFAULT_PREPARED) -> Connectome:
    """準備済みのデータを読む。"""
    with np.load(path, allow_pickle=False) as z:
        return Connectome(**{field.name: z[field.name] for field in dataclasses.fields(Connectome)})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ハエの脳のデータの取得と準備")
    parser.add_argument("command", choices=["download", "prepare", "summary"])
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    args = parser.parse_args(argv)
    if args.command == "download":
        download(args.raw_dir)
    elif args.command == "prepare":
        prepare(args.raw_dir, args.prepared)
    else:
        for key, value in summarize(load(args.prepared)).items():
            print(f"{key}: {value:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
