# fly-brain

ハエの脳の配線データ（MaleCNS v1.0）を使ったネットワークで行う検証のプログラムを、まとめる場所。

状態（2026-12-31）：検証1を実行した。テストの正解率（答えがまるごと合った割合）は、100ループで、本物の配線が27.2%、でたらめにつなぎ直した配線が88.5%。本物の配線は、187ループで77.5%になった。数字の入れ方を変える追加の検証（個数分光らせる）は、プログラムと確認までで、学習はまだ。詳しくは `experiments/01_addition/REPORT.md`。

## このリポジトリは公開（public）

GitHubの公開リポジトリ `fly-brain-experiments` に置く。コミットしたものは誰でも読めて、消しても履歴に残る。

次のものは、コミットしない。

- 個人の情報（本名、メールアドレス、住所など）。
- 非公開の場所へのリンク（Notionのページなど）。
- 鍵、トークン、パスワード。
- 作業用のメモ `HANDOVER.md`。`.gitignore` で外してある。
- ハエの脳のデータと、学習後の重み。大きいので外してある。データは公開元から取り直せる。

## 環境

| 項目 | 内容 |
| --- | --- |
| Python | 3.12.16（anyenvの中のpyenv。`.python-version` で指定） |
| ライブラリの管理 | uv 0.14.0 |
| ライブラリ | PyTorch 2.16.0（CUDA 13.2）、NumPy 2.6.0、PyArrow 27.0.0。テスト用に pytest 9.2.0 |
| GPU | NVIDIA GeForce RTX 4070 Ti SUPER（16GB）。PyTorchから見えることを確認済み |

- 環境を作り直すとき：このフォルダで `uv sync` を実行する。`uv.lock` に書かれた版が、`.venv/` に入る。
- プログラムを動かすとき：`uv run python -I ...` の形で実行する。`-I` は、外から取ったデータを読むときの用心（余計な場所からプログラムを読み込まない）。
- ライブラリを足すとき：`uv add 名前` を実行する。`pyproject.toml` と `uv.lock` が書き換わる。

## 使い方

リポジトリの一番上のフォルダで実行する。

```bash
# 1. 環境を作る
uv sync

# 2. ハエの脳のデータを公開元から取る（約1.1GB）。data/raw/ に入る
uv run python -I -m flybrain.data download

# 3. 読み込みやすい形に直す。data/prepared/ に入る。数が合わなければ止まる
uv run python -I -m flybrain.data prepare

# 4. 部品のテスト
uv run python -I -m pytest -q

# 5. 検証1：学習なしで信号を流して、出力まで届くかを見る（CPUで動く）
uv run python -I experiments/01_addition/run.py check

# 6. 検証1：重みは直さずに、1回分の計算の時間とメモリを測る（GPU）
uv run python -I experiments/01_addition/run.py bench

# 7. 検証1：学習する（GPU）。本物の配線と、でたらめにつなぎ直した配線（shuffled）。途中で止まったら、--resume を付けて続きから
uv run python -I experiments/01_addition/run.py train --wiring real
uv run python -I experiments/01_addition/run.py train --wiring shuffled

# 8. 数字の入れ方を「個数分光らせる」（thermometer）に変えて動かす。記録は results/real_thermometer/ のように、別のフォルダになる
uv run python -I experiments/01_addition/run.py train --wiring real --encoding thermometer
```

- 学習の記録は `experiments/01_addition/results/real/` と `results/shuffled/` にできる。
- 途中で止まったときは、同じコマンドに `--resume` を付けると、続きから始まる。
- 試しに短く動かすときは、`--max-loops 1 --limit-train 64 --limit-eval 32` のように付ける。記録は `results/real_trial/` に分かれる。

## フォルダ

| 場所 | 中身 |
| --- | --- |
| `HANDOVER.md` | 作業用の引き継ぎメモ。手元だけに置き、gitには入れない |
| `pyproject.toml`、`uv.lock`、`.python-version` | 環境の設定。使うライブラリと、その版 |
| `.venv/` | ライブラリが入っている場所（約5.6GB）。gitには入れない |
| `data/raw/` | 公開元から取ったハエの脳のデータ（3ファイル）。手を加えない |
| `data/prepared/` | データを、読み込みやすい形に直したもの |
| `flybrain/` | 共通のプログラム。どの検証でも使う部品（下の表） |
| `experiments/` | 検証ごとのフォルダ |
| `tests/` | 部品が正しく動くかの確認 |

### 共通の部品（`flybrain/`）

| ファイル | 中身 |
| --- | --- |
| `data.py` | データの取得と準備。使うニューロンと接続を取り出し、符号を決める |
| `network.py` | 信号の流し方。配線は固定で、接続ごとの重みだけが変わる |
| `addition.py` | 足し算の問題。数字の入れ方（スイッチ）と、答えの読み方（グループ） |
| `shuffle.py` | でたらめにつなぎ直した配線（`shuffled`）の作り方 |
| `train.py` | 学習と記録 |

## 検証

| フォルダ | 検証 | 状態 |
| --- | --- | --- |
| `experiments/01_addition/` | 検証1. ハエの重みと入出力を使った足し算の学習 | 本物の配線を187ループ、つなぎ直した配線を100ループまで実行した（2026-12-31） |

検証1つにつき、フォルダ1つ。中には次の4つを置く。

- `REPORT.md`：検証レポート。概要、検証環境、検証内容、結果、考察。
- `config.toml`：検証条件。
- `run.py`：実行の入口になるプログラム。
- `results/`：記録。ループごとの時間と正解率、最後の成績、重み。

## 決まり

- 共通の部品は `flybrain/` に1つだけ置く。検証ごとに書き写さない。
- 検証条件の値は `config.toml` に書く。プログラムの中に直接書かない。
- データと重みのファイルは大きいので、gitに入れない。
