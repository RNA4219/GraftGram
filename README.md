# GraftGram

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25646522.svg)](https://doi.org/10.5281/zenodo.25646522)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/RNA4219/GraftGram/actions/workflows/ci.yml/badge.svg)](https://github.com/RNA4219/GraftGram/actions/workflows/ci.yml)

GraftGram は、大規模言語モデルの外部記憶（Engram）を SSD に置き、別のモデルの記憶に入れ替えたときの正答率と処理速度を調べる研究用ツールです。約 403.5 GiB のモデルと記憶テーブルを、必要な行だけ読み込むことで 1 台の NVIDIA GB10 で扱います。

**v1.1.0 · 2026年12月26日 · Phase 4 Tier 1 確定版**

[論文 PDF](paper/main.pdf) · [LaTeX 原稿](paper/arxiv_submit.tar.gz) · [日本語の結果報告](reports/phase4/tier1/final_report.md) · [Zenodo](https://zenodo.org/records/25646522) · DOI [10.5281/zenodo.25646522](https://doi.org/10.5281/zenodo.25646522)

## 同じ層で記憶を入れ替えるとどうなるか

前回の実験では、純正の記憶を最大 4 層で、移植した記憶を 1 層で使っていました。今回は Hy4.1-Flash の同じ層、同じタイミングで、純正の記憶と DeepSeek-V4.1-Flash-1214 から移植した記憶を比較しました。移植にはドナーの層 1 と層 14 のテーブルを使い、受け手の層ごとに変換を調整しました。

**4 層の比較では、純正の方が正解文に高い確率を与えました。一方、生成した回答の正答数の差は、採点方法を変えると 14 問から 1 問に縮まりました。** 別モデルの記憶を移植すると正答率が上がる、という結論には至っていません。

| 設定 | 記憶を使う層 | 正解文全体の平均 NLL ↓ | AAII-128 主採点 | AAII-128 厳格採点 |
|---|---|---:|---:|---:|
| A0 記憶なし | なし | 17.5600 | 66/128 | 51/128 |
| A1 純正 | 1 | 17.1272 | 65/128 | 47/128 |
| B1 移植 | 1 | 17.4222 | 65/128 | 46/128 |
| A4 純正 | 1・11・21・31 | **16.4620** | **73/128** | 47/128 |
| F1 移植 | 1・11・21・31 | 17.5222 | 59/128 | 46/128 |
| B2_NATIVE 移植 | 1・14 | 17.6256 | 67/128 | 50/128 |
| B2_ALIGNED 移植 | 1・11 | 17.4245 | 60/128 | 48/128 |

- **正解文の確率**　AA-Omniscience-300 の正解文全体の負の対数尤度（NLL）は、低いほどよい指標です。A4 は A0 より 1.0981 nats、F1 より 1.0603 nats 低く、指標ごとの Holm 補正後の p 値はそれぞれ 0.0072、0.0096 でした。トークン数で割った NLL では、どちらの差も補正後に有意とはいえませんでした。
- **生成した回答の正答数**　AAII-128 で A4 と F1 は主採点で 73 対 59（補正前 p = 0.00434、補正後 p = 0.0695）、同じ回答を厳格に採点すると 47 対 46 でした。1 層から 4 層に増やしたときの変化は純正で +8 問、移植で −6 問です。この交互作用の p = 0.04818 は未補正のため、探索的な結果として扱います。
- **生成速度**　バッチサイズ 16 でキャッシュが温まった状態では、記憶なしで毎秒 103.58、純正 4 層で 101.40、移植 4 層で 93.11 トークンでした。システム計測 44 件すべてでスワップ使用量の純増は 0 MiB でした。

### 評価範囲と再現用データ

事前の動作検証は 16 項目すべてに合格しました。正解文の NLL を 42 条件、100 問の直接生成を 20 条件、AAII-128 を 9 条件で評価しました。上表は主な 7 条件です。AAII-128 のうち 4 条件は照合済みの Phase 3 の出力を再利用しています。

Tier 1 完走後に探索的な Tier 3 を打ち切りました。残る AAII-128 の 26 条件と直接生成の 15 条件は集計に含めていません。予定した 16 比較のうち、NLL では 16、AAII-128 では 8、直接生成では 12 比較が可能でした。二値評価の補正には予定した比較数 16 を使っています。

[実験計画](reports/phase4/preregistration.json) · [全条件の集計](reports/phase4/tier1/benchmark_summary.csv) · [検定結果](reports/phase4/tier1/statistical_tests.csv) · [速度とメモリ](reports/phase4/tier1/system_benchmark.csv) · [再現条件](ARTIFACT_MANIFEST.md)

## 前回の実験（Phase 3）

[旧版 v1.0.0](https://doi.org/10.5281/zenodo.25636501) では、純正と移植の併用や交互切り替えを含む 9 通りを比較しました。ここでの A と B は、Phase 4 の A4 と B1 に対応します。

| 設定名 | 内容 | 確かめたいこと |
|---|---|---|
| A0（記憶なし） | 外部記憶をすべてオフにする | 外部記憶がない素の性能 |
| A（純正のみ） | 本来の外部記憶（4層・約 118 GiB）を SSD から読み込む | 一緒に学習した本来の性能 |
| B（別モデル移植） | 純正をオフにし、別モデルの外部記憶（約 195 GiB）を変換層でつなぐ | 別モデルの記憶だけでどこまで補えるか |
| C（両方同時） | 純正と別モデルの外部記憶を並列に両方つなぐ | 2つの記憶を同時に使ったときの速度と精度 |
| D-2（交互切替） | 1トークンごとに純正と別モデルを交互に使う | 読み込み量を抑えたときの速度と精度の変化 |
| 各 `*_SHUF`（対照） | 別モデル側の参照先だけをわざと入れ替える | 参照先とゲートの開き方が変わると成績はどう変わるか |

2 つの記憶を直列に読み込んで並列実行との一致を確かめる設定（D-1）および B・C・D-2 それぞれの対照設定を含めた全 9 パターンの実測データは、すべて同梱の `reports/` フォルダに収録しています。

## 導入方法

オフラインの自動テストと実測レポートの検証には Python 3.11 以上を用意してください（約 400 GiB のモデル重みファイルは不要です）。

```bash
python -m pip install -e ".[dev]"
```

Linux 環境で C++17 の SSD 読み込みモジュールもビルドする場合は、g++ を使って次のコマンドを実行してください。

```bash
mkdir -p build
g++ -O3 -std=c++17 -shared -fPIC -pthread -Wall -Wextra csrc/hy4_ssd_reader.cpp -o build/libhy4_ssd_reader.so
```

## 使用方法

モデルの重みを用意せずに、公開した採点データから Phase 4 の集計値と主要な検定結果を確認できます。リポジトリのルートで実行してください。

```bash
python -m pytest
python reports/phase4/tier1/check_scores.py
```

`check_scores.py` は正解文の損失 12,600 件と生成結果の採点 3,152 件を照合します。モデルを動かして回答を再生成する処理は含みません。PyTorch を必要とするテストは、未導入の環境ではスキップされます。

従来の語彙変換と Phase 3 の検証も引き続き実行できます。

```bash
graftgram utf8-bridge --pretty
graftgram audit-results --pretty
python scripts/phase3_audited_eval.py --score-only
```

`graftgram utf8-bridge --pretty` を実行すると、文字の区切りを保ったまま別モデルの語彙へ変換する処理と対照実験用の入れ替え動作が JSON 形式で表示されます。
続く `graftgram audit-results --pretty` と `scripts/phase3_audited_eval.py --score-only` は `reports/` 内の実測データを読み込み、集計結果に矛盾がないかを確認します。

## 仕組み

GraftGram が 1 台のマシンで巨大な外部記憶を切り替えることができるのは、次の 3 つの仕組みを組み合わせているためです。

- SSD からの並列読み込み（`csrc/hy4_ssd_reader.cpp`）では、今必要な行だけを SSD から直接読み込み、使い終えたキャッシュを順に解放してメモリ不足を防ぎます。
- 文字化けを防ぐ語彙の橋渡し（`csrc/ds_vocab_bridge.cpp`・`src/graftgram/`）では、文字分割の途中で記憶を混ぜず、完全な UTF-8 文字の区切りだけで別モデルの記憶を参照します。
- 別モデルの記憶を合わせる変換層（`src/hy4_engram_ssd/ds_adapter.py`）では、共通語彙をもとに学習した軽量な変換層を挟み、確信度の高いときだけ選別ゲートを開いて記憶を流し込みます。

実装を読む際は、Python だけで完結する変換と検証のコードを `src/graftgram/` から、実機向けの SSD 読み込みと変換層を `csrc/` および `src/hy4_engram_ssd/` から順に確認することができます。

## ライセンス

本リポジトリのソースコードおよび検証スクリプトは、[MIT License](LICENSE) の下で公開しています。 論文は [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) で公開しています。
