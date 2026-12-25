# GraftGram

**SSD-Backed Native and Cross-Model Engram Mounting — A Nine-Mode Ablation on `Hy4.1-Flash`**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/RNA4219/GraftGram/actions/workflows/ci.yml/badge.svg)](https://github.com/RNA4219/GraftGram/actions/workflows/ci.yml)

**GraftGram** is a research runtime and controlled 9-mode ablation suite evaluating whether hundred-gigabyte pretrained **Conditional Memory (Engram)** tables can be served directly from NVMe SSD `mmap`—without keeping full tables resident in RAM/VRAM—and **disabled (`Plug-Out`), cross-grafted across model families (`Cross-Graft`), or concurrently dual-mounted (`Dual-Mount`)** on a single 128 GB-class unified-memory workstation (`121.69 GiB` usable LPDDR5x UMA) without joint retraining of donor and recipient.

---

## Why GraftGram?

1. **Testing Cross-Model Reusability Without Joint Retraining**: Pretrained `100–200B`-parameter $O(1)$ n-gram Engram tables are ordinarily coupled to a single tokenizer and jointly pretrained backbone. In prior exploratory software experiments (**NemoSand** `v0.2.0`, commit `8daeed4`), mounting a frozen `DeepSeek-V4.1-Flash-1214` Engram (`194.56 GiB` `Q8_0`) onto an Engram-free `95B` hybrid backbone (`tekken` tokenizer) lifted heuristic `AAII-128` accuracy from `60/128 (46.9%)` to `71/128 (55.5%, nominal p = 0.0074)`.
2. **Controlled Native Upper- & Lower-Bound Isolation on One Backbone**: An experiment on an Engram-free recipient cannot measure how a post-hoc single-layer graft compares against *native jointly pretrained multi-layer Engrams* on the same backbone, nor what happens when native Engrams are disabled, replaced by a foreign donor, alternated across UTF-8 steps, or queried concurrently alongside a donor against within-bucket hash-remapped controls.
3. **403.5 GiB Footprint Served on One 121.69 GiB UMA Node**: GraftGram mounts a 42-layer, 512-expert `RadixArk/Hy4.1-flash-NVFP4` backbone (`90.97 GiB`), native 4-layer BF16 Engrams (`118.02 GiB`, `660,006,416 x 192 B` across `Layers 1, 11, 21, 31`), and the foreign `DeepSeek-V4.1-Flash-1214` `Q8_0` donor sidecar (`194.56 GiB`, `768,022,850 x 272 B`) simultaneously (**`403.5 GiB` weight + table payload**, `~403.6 GiB` with metadata/adapter binaries) with **`0.0 MiB` net swap growth** and **`1.97%–5.04%` warm `width=1` throughput reduction**.

---

## System Architecture

- **Swap-Bounded Sequential Shard Loader**: Detaches cloned device tensors from `safetensors` reference-counted `Arc<Mmap>` views and issues per-shard `torch.cuda.synchronize()` + advisory `POSIX_FADV_DONTNEED`, preserving `13–15 GiB` free UMA and `0.0 MiB` net swap growth after loading the `90.97 GiB` backbone.
- **C++17 GIL-Free Dual-Thread Gather & 3-Thread Deep Prefetcher (`csrc/hy4_ssd_reader.cpp`)**:
  - Releases the Python GIL at `Layer 1` so a persistent C++ worker (`PersistentHyWorker`) stages native `Hy4.1 Layer 1` rows (`192 B/row` BF16) while the main C++ thread concurrently stages and LUT-dequantizes `DeepSeek-V4.1 Layer 1` rows (`272 B/row` `Q8_0 -> FP32`) after sorted `MADV_WILLNEED` page coalescing, copying only selected active rows to GPU tensors.
  - Dispatches asynchronous SSD prefetches for `Layers 11, 21, 31` (`88.52 GiB`) at step start behind `Layers 1–10` GPU compute under an advisory ring-tracked `POSIX_FADV_DONTNEED` page-cache quota (`8 GiB` default, configurable to `2 GiB` with `64 MiB` slack).
- **RFC-3629 Causal UTF-8 Windowed Vocabulary Bridge (`csrc/ds_vocab_bridge.cpp`, `src/graftgram/`)**:
  - Scans trailing continuation bytes (`<= 3` bytes for the final code point) across a 24-token ByteLevel-BPE window to extract contiguous valid UTF-8 suffixes before donor re-tokenization, causally withholding donor injection on incomplete multi-byte characters to avoid `U+FFFD` (`ID 4341`) collisions and isolating structural tokens (`ID >= 120000`, e.g., `<think:opensource>`).
- **4-Stream Dynamic `iHC` `M4-Sparse` Adapter (`src/hy4_engram_ssd/ds_adapter.py`)**:
  - Across `67,291` exact-UTF8 shared vocabulary candidates, linear alignment attains **`97.46%` input-embedding Top-1** and **`99.71%` LM-head Top-1** retrieval on `2,048` validation anchors (pure Layer-1 RMS-normalized update uncentered $R^2 = 0.7113$). At runtime, the fitted adapter projects `6144`-d donor states into `5 x 3072` outputs (`4` stream keys + `1` shared value; `94,371,840` FP32 parameters, `360 MiB`, `~188.7M` FLOPs/row) with post-sigmoid stream mask `[0.0914, 0.2562, 0.5138, 0.1386]`, unit-RMS normalization, and sparse threshold $\max(0, g - 0.05)$ ($\alpha = 0.0236$), achieving **`17.6x–35.3x` global (`102x–408x` trunk Stream 2)** validation pass-rate selectivity over fixed-seed within-bucket `SplitMix64` hash-remapped controls.

---

## 9-Mode Controlled Ablation Matrix

| Mode | Native 4-Layer (`118.02 GiB`) | Donor DS1214 (`194.56 GiB`) | Hash Addressing | Role in Ablation |
|---|---|---|---|---|
| **`A0`** (`ZERO_ENGRAM`) | Off (`iHC` preserved) | Off | — | **Lower Reference**: 42-layer backbone with all Engrams disabled |
| **`A`** (`HY_ONLY`) | **On (`L1,11,21,31`)** | Off | Authentic | **Upper Reference**: Native 4-layer jointly pretrained Engram via SSD `mmap` |
| **`B`** (`DS_ONLY`) | Off | **On (`L1`)** | Authentic | **Cross-Model Graft**: Foreign Engram grafted into disabled `A0` (`~6 min` adapter fit) |
| **`B_SHUF`** | Off | On (`L1`) | `SplitMix64` (seed 42) | Fixed-seed within-bucket hash-remapping control for `Mode B` |
| **`C`** (`DUAL_PARALLEL`) | **On (`L1,11,21,31`)** | **On (`L1` parallel)** | Authentic | **Dual-Mount**: Concurrent C++ parallel execution of native 4-layer + foreign donor |
| **`C_SHUF`** | On (`L1,11,21,31`) | On (`L1` parallel) | `SplitMix64` (seed 42) | Fixed-seed within-bucket hash-remapping control for `Mode C` |
| **`D-1`** (`DUAL_SERIAL`) | On (`L1,11,21,31`) | On (`L1` serial) | Authentic | Numerical equivalence & latency baseline against `Mode C` |
| **`D-2`** (`ALT_TOKENS`) | UTF-8-eligible alternating | UTF-8-eligible alternating | Authentic | Saturation-credit UTF-8 token alternation (native fallback on incomplete/control tokens) |
| **`D-2_SHUF`** | UTF-8-eligible alternating | UTF-8-eligible alternating | `SplitMix64` (seed 42) | Fixed-seed within-bucket hash-remapping control for `Mode D-2` |

---

## Key Empirical Results

### 1. Williams `6x6` Cold/Warm NVMe Benchmark (36 Cells x Paired Cold->Warm = 72 Runs)

| Mode | Cold TTFT (p50 ms) | Warm TTFT (p50 ms) | Cold TBT (ms/tok) | Warm TBT (ms/tok) | Warm Decode (`width=1`) | Cold Read (MB/run) | Warm TPS vs `A0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`A0`** (No SSD Engram) | `1262.1` | `1258.5` | `84.115` | `84.115` | **`11.889 tok/s`** | `0.00` | `0.00%` |
| **`A`** (Native 4-Layer `118 GiB`) | `1417.2` | `1307.4` | `86.183` | `85.799` | **`11.655 tok/s`** | `443.77` | **`-1.97%`** |
| **`B`** (Foreign L1 `195 GiB`) | `1574.8` | `1460.7` | `86.666` | `86.050` | **`11.621 tok/s`** | `124.42` | `-2.25%` |
| **`C`** (Dual Parallel `313 GiB`) | `1731.7` | `1498.4` | `89.212` | `88.572` | **`11.290 tok/s`** | `566.09` | **`-5.04%`** |
| **`D-1`** (Dual Serial `313 GiB`) | `1712.2` | `1497.6` | `88.548` | `88.014` | `11.362 tok/s` | `566.09` | `-4.43%` |
| **`D-2`** (Token-Alternating) | `1693.7` | `1405.4` | `87.034` | `86.879` | `11.511 tok/s` | `302.10` (`-46.6%`) | `-3.18%` |

- **Estimated Active-Byte Bandwidth & `batch=16` Scaling**: Shard accounting indicates `13.083 GB/tok` ($10^9$ B; `83.36%` BF16/FP32 across 42 MLA/SWA layers `9.99 GB`, shared/LatentMoE projections `2.10 GB`, `lm_head` `0.74 GB`, Layer-0 dense MLP & norms `0.253 GB`) plus `2.612 GB/tok` (`16.64%` across 16 active NVFP4 experts x 41 layers) corresponds to `186.6 GB/s` estimated active-weight bandwidth at `width=1`. Synchronous `InprocClient` at `batch=16` (`0/16` within-batch repeat token-ID SHA-256 mismatches; `0.000000` logprob diff on `C(alpha=0)==A` and `C==D-1` at fixed chunking) raises pure-step decode throughput to **`71.30–80.36 tok/s`** across all 8 `AAII-128` modes (`76.14 tok/s` / `6.62x` pure-step on the 16-item gate).
- **Live `96,000`-Token SWA Reclamation Probe**: Concurrent `2 x 48,000` (`+4` decode tokens/seq) execution inside a fixed `2.50 GiB` (`1,065`-block) KV pool surpassed the `83,712`-token non-SWA ceiling in `52.79 s` with `0.0 MiB` net swap delta (`min MemAvailable = 5.38 GiB`), verifying 30-layer SWA (`window=512`) block reclamation (full `1M`-token serving remains untested).

### 2. `AA-Omniscience-300` Diagnostic NLL & `AA-Omniscience-100` (`no_think`)

| Mode | Token `mean_nll` ↓ | Answer `sum_nll` (nats) ↓ | Paired `Δsum_nll` (Unadj. `p`) | `Omni-100` Correct / Wrong / Abstain | Selective Precision ↑ | Net Score ↑ | Donor Fires |
|---|---:|---:|---|---:|---:|---:|---:|
| **`Mode C`** (Native 4L ‖ DS1214) | **`3.70045`** | **`16.3665`** | `-0.0954` vs `A` (`p = 0.413`) | `7` / `9` / `84` | `43.75%` | `-2.0%` | `1,060` |
| **`Mode D-1`** (Native 4L → DS1214) | `3.70045` | `16.3665` | `0.0000` vs `C` (exact) | `7` / `9` / `84` | `43.75%` | `-2.0%` | `1,060` |
| **`Mode C_SHUF`** | `3.73158` | `16.3831` | `+0.0166` vs `C` (`p = 0.874`) | `7` / `10` / `83` | `41.18%` | `-3.0%` | `136` |
| **`Mode A`** (Native 4L Only) | **`3.73602`** | **`16.4620`** | **`-1.0981` vs `A0` (`p = 0.00066`)** | `7` / `10` / `83` | `41.18%` | `-3.0%` | `0` |
| **`Mode D-2_SHUF`** | `3.83243` | `16.8044` | `-0.0840` vs `D-2` (`p = 0.476`) | `2` / `4` / `94` | `33.33%` | `-2.0%` | `19` |
| **`Mode D-2`** (Alt-Tokens) | `3.87431` | `16.8884` | `+0.0840` vs `D-2_SHUF` | `2` / `6` / `92` | `25.00%` | `-4.0%` | `758` |
| **`Mode B`** (Donor L1 Graft) | **`3.90952`** | **`17.4222`** | `-0.2112` vs `B_SHUF` (`p = 0.088`) | `3` / `3` / `94` | `50.00%` | `0.0%` | `1,052` |
| **`Mode A0`** (All Disabled) | `3.96218` | `17.5600` | `+0.1378` vs `B` (`p = 0.232`) | `2` / `2` / `96` | `50.00%` | `0.0%` | `0` |
| **`Mode B_SHUF`** | `3.98792` | `17.6334` | `+0.0734` vs `A0` | `2` / `2` / `96` | `50.00%` | `0.0%` | `134` |

### 3. `AAII-128` 4-Pillar Evaluation (`2,048 + 32` Forced-Close Budget, `batch=16`)

| Mode | `AA-Omni` | `HLE-Gold` | `GPQA-Dia` | `MMLU-JA` | **Primary (`128`)** | **Diag. Strict (5-Tier)** | Pure `tok/s` | Donor Fires (Pass Rate) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Mode A`** (Native 4L SSD) | `6/32` | `16/32` | `27/32` | `24/32` | **`73 / 128 (57.0%)`** | `47 / 128 (36.7%)` | `75.47` | `0` |
| **`Mode C_SHUF`** | `5/32` | `17/32` | `23/32` | `25/32` | **`70 / 128 (54.7%)`** | `48 / 128 (37.5%)` | `71.30` | `2,902 / 479,368` (`0.61%`) |
| **`Mode D-2`** (Alt-Tokens) | `6/32` | `12/32` | `28/32` | `23/32` | **`69 / 128 (53.9%)`** | `49 / 128 (38.3%)` | `74.42` | `27,861 / 247,659` (`11.25%`) |
| **`Mode A0`** (Disabled) | `4/32` | `12/32` | `27/32` | `23/32` | **`66 / 128 (51.6%)`** | **`51 / 128 (39.8%)`** | **`80.36`** | `0` |
| **`Mode B_SHUF`** | `6/32` | `12/32` | `28/32` | `20/32` | **`66 / 128 (51.6%)`** | `50 / 128 (39.1%)` | `76.27` | `2,942 / 488,926` (`0.60%`) |
| **`Mode C`** (Native 4L ‖ DS1214) | `4/32` | `14/32` | `25/32` | `22/32` | **`65 / 128 (50.8%)`** | `47 / 128 (36.7%)` | `72.18` | `53,137 / 484,167` (`10.97%`) |
| **`Mode B`** (Donor L1 Graft) | `3/32` | `14/32` | `24/32` | `24/32` | **`65 / 128 (50.8%)`** | `46 / 128 (35.9%)` | `76.24` | `53,498 / 481,531` (`11.11%`) |
| **`Mode D-2_SHUF`** | `3/32` | `10/32` | `26/32` | `23/32` | **`62 / 128 (48.4%)`** | `40 / 128 (31.3%)` | `74.48` | `1,269 / 239,116` (`0.53%`) |

- **Statistical Scope**: All 12 planned binary McNemar contrasts (`H01..H12`) remain inconclusive after Global Holm-Bonferroni correction (`p_holm >= 0.75`), and 5-tier strict diagnostic parsing shifts rankings (`40–51/128`) under the `2,048 + 32` forced-close budget (`94–102/128` forced closes). While native 4-layer memory strongly improves diagnostic `Omniscience-300` answer-sequence likelihood (`-1.0981 nats`, unadjusted `p = 0.00066`) and authentic donor lookups pass the sparse gate at **`18.1x–21.2x` higher rates** than hash-remapped controls, confirmatory binary accuracy transfer from a foreign donor onto `Hy4.1-Flash` is not established, motivating testable portability hypotheses around lexical alignment, causal UTF-8 boundary filtering, multi-stream sparse gating, and long-CoT injection-density control.

---

## Quick Start & Verification

```bash
# 1. Install package and run offline unit, UTF-8 bridge, and statistical contract tests
python -m pip install -e ".[dev]"
python -m pytest

# 2. Compile POSIX C++17 SSD-backed mmap reader (Linux; optional ds_vocab_bridge.cpp links against llama.cpp headers)
mkdir -p build
g++ -O3 -std=c++17 -shared -fPIC -pthread -Wall -Wextra csrc/hy4_ssd_reader.cpp -o build/libhy4_ssd_reader.so

# 3. Run GraftGram CLI to verify RFC-3629 UTF-8 bridge & 9-mode / m=12 audited evaluation bundle
graftgram utf8-bridge --pretty
graftgram audit-results --pretty
python scripts/phase3_audited_eval.py --score-only
```

---

## 日本語概要（GraftGram）

GraftGram は数百 GiB 規模の学習済み条件付き外部記憶（Conditional Memory / Engram）を対象に、単一の 128 GB 級統合メモリ機（有効 121.69 GiB LPDDR5x UMA）上で全テーブル常駐不要の NVMe SSD mmap 直引き（SSD-backed mmap）による抜去（Plug-Out）・異種モデル間移植（Cross-Graft）・二重同時マウント（Dual-Mount）を検証する研究ランタイムおよび9モード制御実験スイートです。
従来 100〜200B パラメータ規模の O(1) n-gram Engram 表は特定のトークナイザおよびバックボーンとの何兆トークンもの共同事前学習（Joint Pretraining）とクラスタ規模メモリへの常駐を前提としており、Engram 無しの 95B バックボーン（tekken トークナイザ）へ凍結 DeepSeek-V4.1 Engram（194.6 GiB Q8_0）を後付け移植して AAII-128 正答率を 60/128（46.9%）から 71/128（55.5%, p = 0.0074）へ引き上げた先行実験 NemoSand 単独でも、同一バックボーンにおける純正多層学習の上限と抜去時の下限までは分離することができませんでした。
本リポジトリは単一の卓上 UMA 機上でバックボーンを再学習することなく純正4層と異種ドナー Engram の対照比較およびオフライン CLI 検証を実行できる環境を提供しています。

### 9モード制御実験の実証結果と移植の前提仮説

GraftGram は 42層・512エキスパートの Hy4.1-Flash NVFP4 本体（90.97 GiB）、純正4層 BF16 Engram（118.02 GiB、Layer 1, 11, 21, 31 の計約6.6億行）、および異系統の DeepSeek-V4.1 Q8_0 Engram（194.6 GiB）の合計 403.6 GiB を単一の NVIDIA GB10 機（121.69 GiB UMA）上に同時マウントします。
その構成上で実施した 72試行の Williams 6x6 バランスラテン方格 NVMe ベンチマークでは、純正4層のみの Mode A と二重並列 Mode C でドナー注入係数 alpha を 0 にした状態の一致（C(alpha=0) == A）および純正＋ドナー直列実行 Mode D-1 対並列 Mode C の等価検査で logprob 差 0.000000・Swap純増分 0.0 MiB・Warm 単発生成（width=1）時の速度低下 1.97%（Mode A: 11.655 tok/s、Engram 全抜去基準 Mode A0: 11.889 tok/s）〜 5.04%（計 313 GiB 二重並列 Mode C: 11.290 tok/s）を記録しました。
全28シャードの読込量解析から、width=1（84.115 ms/tok）時の生成速度を律速する要因は NVMe SSD I/O ではなく毎ステップ読み出される計 15.695 GB/tok（42層 MLA/SWA Attention 9.99 GB・共有および LatentMoE 射影 2.10 GB・lm_head 0.74 GB などの非量子化 BF16 が 13.083 GB/tok = 83.36%、16活性 NVFP4 エキスパート×41層が 2.612 GB/tok = 16.64%、推定活性重み帯域 186.6 GB/s）の統合メモリ帯域にあります。
このため同一プロセス内同期クライアント（InprocClient）の batch=16（バッチ内反復トークン ID の SHA-256 不一致 0/16）で密な BF16 重みを16系列に償却すると、Mode A と Mode A0 の2モード決定論プローブでは 76.14〜81.9 tok/s（16問検証での単発比 6.62倍）へ到達し、長尺推論ベンチマーク AAII-128 の全8モード本計測（直列等価確認用の Mode D-1 を除く8モード、計 1,024試行）でも純ステップ速度 71.30〜80.36 tok/s（Mode A: 75.47 tok/s、Mode A0: 80.36 tok/s）を記録しました。
あわせて 2.50 GiB（1,065ブロック、非 SWA 上限 83,712トークン）の固定 KV プール上で 96,000トークン（48,000 x 2 系列＋各4生成トークン）の同時プローブを 52.79秒・Swap純増分 0.0 MiB で完走し、30層 SWA（window=512）のブロック回収を確認しました（1Mトークン級の実機検証は今後の課題です）。

品質評価では純正4層 Engram を抜去（Mode A → Mode A0）すると、300問 Teacher-Forced 評価 AA-Omniscience-300 の正答文字列総負対数尤度（sum_nll）が +1.0981 nats 悪化（16.4620 → 17.5600 nats、p = 0.00066）し、選択的棄権を伴う100問直答評価 AA-Omniscience-100（no_think）で回答を選択した割合（確信回答率）も 17% から 4% へ縮小しました。
4分野128問の長尺推論評価 AAII-128（reasoning_effort="high"、2,048思考トークン＋32回答回収トークン予算）でも合計スコアは Mode A の 73/128（57.0%）から Mode A0 の 66/128（51.6%）へ変化し、GPQA-Diamond の集計スコアは 27/32 同点（不一致4問：各2勝2敗）であった一方、HLE-Gold は 16/32 から 12/32、AA-Omni-32 は 6/32 から 4/32 へ低下しました。
続いて Engram 抜去状態の Layer 1 へ約6分学習の線型アダプタで DeepSeek-V4.1 を移植した Mode B は、バケット内 SplitMix64 シャッフル帰無対照 Mode B_SHUF（sum_nll 17.6334 nats）および素の Mode A0（17.5600 nats）を下回る 17.4222 nats（トークン平均 NLL 3.90952）へ回復して純正4層効果の約 13%〜23% を再現し、純正4層と異系統ドナーを並列呼び出しする Mode C（直列対照 Mode D-1 とビット完全一致）は全9モード最小の NLL（3.70045 / 16.3665 nats）を示しています。
一方、長尺の <think> 思考を伴う AAII-128 では、異系統ドナー側の参照行のみを固定シードでバケット内 SplitMix64 シャッフルした帰無対照（Mode B_SHUF・Mode C のドナー側を撹拌した Mode C_SHUF・偶数トークン純正4層／奇数トークンドナー交互割り振り Mode D-2 のドナー側を撹拌した Mode D-2_SHUF）に対して、対応する正真ハッシュの3モード（Mode B・Mode C・Mode D-2）が 18.1〜21.2倍のゲート通過率を示し、連続して単層発火した Mode B（53,498回）と Mode C（53,137回）は各 65/128（50.8%）、発火が自動遮断された Mode C_SHUF（2,902回、0.61%）は 70/128（54.7%）、Mode B_SHUF（2,942回、0.60%）は 66/128（51.6%）となりました。
この交互割り振りの Mode D-2 は、奇数トークンで深層 Engram（Layer 11, 21, 31）を休止するため短文直答（AA-Omniscience-100 no_think）では正答数が純正4層 Mode A（および二重並列 Mode C）の 7/100 から 2/100 へ落ち込むのに対し、AAII-128 では偶数トークンの純正アンカーを SWA（window=512）内に残したままドナー発火数を 27,861回（11.25%）へ半減させて 69/128（53.9%、対照 Mode D-2_SHUF は 62/128 = 48.4%・発火 1,269 / 239,116 = 0.53%）を記録しました。
なお固定ヒューリスティック採点下の計画済み m=12 仮説族全体の Global Holm-Bonferroni 補正（有意水準 0.05）では二値 McNemar 対比12項目がいずれも p_holm >= 0.75（統計的保留）となり、5段階厳格診断パーサでは全8モードのスコアが 40〜51/128（Mode A0: 51、Mode A: 47）へ変動するため、本研究では異種ドナーからの確定的な二値正答率転移は主張せず、診断用の AA-Omniscience-300 正答系列尤度とゲート発火テレメトリに基づく観測知見として報告しています。

NemoSand と本研究の観測結果を突き合わせると、学習済み Engram を共同事前学習なしで異種モデル間へ移植する際の4つの工学的前提と検証可能な仮説が整理されます。

1. トークン埋め込み直後の浅層（Layer 1）で厳密一致 UTF-8 共有語彙の入力埋め込み近傍が NemoSand（DeepSeek-V4.1 対 95B バックボーン）と本研究（DeepSeek-V4.1 対 Hy4.1-Flash）の双方で 97% 超の Top-1 一致率を示したように、中層以降の固有ミキサで表現空間が乖離する前に軽量な線型射影を構成できることが第1の工学的前提です。
2. トークナイザの分割単位が異なっていても、マルチバイト文字の途中では注入を保留して RFC-3629 の完全な UTF-8 文字境界でのみドナー側の n-gram を再ハッシュし、置換文字衝突による記憶汚染を防ぐことが第2の工学的前提です。
3. 複数ストリーム残差（Hyper-Connections）を備えるバックボーンでは、低 RMS の枝ストリームへの定数漏れを防ぐ書込マスクとハード閾値スパースゲートにより確信発火時のみ主幹ストリームへ注入し、長尺思考中の無関係発火を抑制（AAII-128 においてバケット内 SplitMix64 シャッフル対照比 18.1〜21.2倍のゲート通過率差）することが第3の工学的前提です。
4. 元々 Engram を持たないモデル（NemoSand）では単層移植のみで正答率が向上したのに対し、多層協調 Engram 前提のモデルで長尺思考を行う場合には深層位相との干渉を抑える発火密度制限または純正アンカー維持が有効になるという点が第4の検証可能な仮説です。

新たな受け手モデルへの Engram 移植を検討する際は、これら4項目に沿って浅層共有語彙の近傍一致率・UTF-8 境界保留・ストリーム分離・長尺思考時の発火密度を順に点検することで、バックボーン再学習の前に移植の成立性を切り分けることができます。

### 導入方法

パッケージ導入およびオフライン検証には Python 3.11 以上を使用し（403.6 GiB のモデル重みシャードは不要です）、POSIX C++17 SSD-backed mmap 共有ライブラリ（build/libhy4_ssd_reader.so）をコンパイルする場合のみ Linux 環境の g++（C++17・pthread 対応）を用意したうえで次のコマンドを実行します。

```bash
# 1. 開発用依存を含むパッケージを導入
python -m pip install -e ".[dev]"

# 2. POSIX C++17 SSD-backed mmap リーダをコンパイル（Linux; 任意の ds_vocab_bridge.cpp は llama.cpp ヘッダとリンク）
mkdir -p build
g++ -O3 -std=c++17 -shared -fPIC -pthread -Wall -Wextra csrc/hy4_ssd_reader.cpp -o build/libhy4_ssd_reader.so
```

### 使用方法

パッケージを導入したあとはまず pytest でオフライン単体テスト・UTF-8 ブリッジ検査・統計契約テストを実行し、続けて graftgram CLI と評価スクリプトで RFC-3629 境界処理および同梱の reports/ 内の監査済み評価結果（9モード／m=12）を検証します。

```bash
python -m pytest
graftgram utf8-bridge --pretty
graftgram audit-results --pretty
python scripts/phase3_audited_eval.py --score-only
```

graftgram utf8-bridge --pretty は最長妥当 UTF-8 サフィックス抽出・未完バイト時の注入保留（donor_withheld）・正真ハッシュ行と SplitMix64 撹拌ハッシュ行を整形 JSON で出力し、graftgram audit-results --pretty と scripts/phase3_audited_eval.py --score-only は同梱の reports/ から AA-Omniscience 全9モード・AAII-128 全8モード（直列等価確認用の Mode D-1 を除く）・m=12 多重検定表・Swap純増分 0.0 MiB・batch=16 反復不一致 0/16 の整合をオフラインで再検証して終了コード 0 を返します。

### 仕組み

GraftGram のランタイムは次の4つのモジュールで構成され、121.69 GiB の単一統合メモリ機上で全テーブルを RAM へ常駐させずに計 403.6 GiB の本体と2系統の Engram を切り替えます。

- UMA Swap-Zero シャードローダは safetensors の共有 Arc<Mmap> ハンドルから複製テンソルを切り離し、シャード完了ごとの torch.cuda.synchronize() と POSIX_FADV_DONTNEED によって 90.97 GiB 本体ロード後も空き UMA 13〜15 GiB と Swap純増分 0.0 MiB を維持します。
- C++17 GIL 解放二重並列リーダおよび3スレッド深層先読みエンジン（csrc/hy4_ssd_reader.cpp）は Layer 1 で Python GIL を解放し、永続ワーカ（PersistentHyWorker）による Hy4.1 Layer 1（192 B/行 BF16）とメインスレッドによる DeepSeek-V4.1 Layer 1（272 B/行 Q8_0 → FP32 LUT 逆量子化、ソート済み MADV_WILLNEED）の活性行を並列にステージングして GPU へ転送するとともに、ステップ開始時に Layer 11, 21, 31（計 88.52 GiB BF16）を Layer 1〜10 の GPU 計算の裏でリング管理の POSIX_FADV_DONTNEED クォータ（既定 8 GiB、環境変数で 2 GiB へ設定可）内に抑えながら非同期先読みします。
- RFC-3629 因果完全 UTF-8 語彙ブリッジ（csrc/ds_vocab_bridge.cpp・src/graftgram/）は ByteLevel-BPE 分割の末尾から最長妥当 UTF-8 サフィックスのみを抽出し、未完末尾バイトではドナー参照を因果的に保留して置換文字 U+FFFD（ID 4341）衝突を回避するとともに、<think:opensource> などの構造追加トークン（ID >= 120000）を文脈境界として隔離します。
- 4ストリーム動的 Hyper-Connections（iHC）対応のスパース線型アダプタ M4-Sparse（src/hy4_engram_ssd/ds_adapter.py）は、67,291語の厳密一致 UTF-8 共有語彙候補（検証2,048語での入力埋め込み Top-1 一致率 97.46%・LM Head Top-1 一致率 99.71%・Layer 1 純粋更新量非中心化 R^2 = 0.7113）に基づき、実行時に 6144次元ドナー状態を Hy4.1-Flash の iHC 用 5 x 3072次元（4ストリーム鍵＋1共有値、94,371,840 FP32 係数）へ射影し、シグモイド後ゲート値 g に対するスパース閾値 max(0, g - 0.05)・ストリーム書込マスク [0.0914, 0.2562, 0.5138, 0.1386]・単位 RMS 正規化・残差注入スケール係数 alpha = 0.0236 により検証位置でバケット内 SplitMix64 シャッフル対照比 17.6〜35.3倍（主幹 Stream 2 単独で 102〜408倍）の発火選択比を達成します。

コードベースを確認する際は、オフライン検証用の純 Python 境界ロジックを src/graftgram/ から、実機 GPU・SSD 実行時の並列読込とアダプタ射影を csrc/hy4_ssd_reader.cpp および src/hy4_engram_ssd/ds_adapter.py から順に参照することができます。

### ライセンス

本リポジトリのソースコードおよび計測スクリプトは [MIT License](LICENSE) の下で公開されています。
