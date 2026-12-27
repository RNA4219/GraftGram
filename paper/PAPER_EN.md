> This document covers Phase 3. See the [revised paper](main.pdf) and [Phase 4 results](../reports/phase4/tier1/benchmark_summary.csv) for v1.1.0.

# GraftGram: SSD-Backed Native and Cross-Model Engram Mounting — A Nine-Mode Ablation on `Hy4.1-Flash`

**Author**: `RNA4219`, Independent Researcher  
**Repository**: `https://github.com/RNA4219/GraftGram`

---

## Abstract

GraftGram evaluates whether pretrained conditional memory (**Engram**) tables can be served from NVMe SSDs and reused across model families without joint retraining of donor and recipient. Prior exploratory **NemoSand** results reported `60/128` to `71/128` on `AAII-128` (nominal `p = 0.0074`). We study nine modes on a 42-layer `Hy4.1-Flash` NVFP4 backbone, combining native four-layer BF16 Engrams with a `DeepSeek-V4.1-Flash-1214` `Q8_0` donor through a fitted single-layer adapter. The combined weight and table footprint is **`403.5 GiB`** on an NVIDIA GB10 system with `121.69 GiB` of usable unified memory. In 72 width-one cold/warm I/O trials, warm decode throughput fell by **`1.97%–5.04%`** relative to memory disabled, with **`0.0 MiB`** observed net swap growth. In the diagnostic `AA-Omniscience-300` experiment (`1,669` target tokens), native memory reduced mean answer-sequence NLL by **`1.0981 nats`** (unadjusted paired sign-flip `p = 0.00066`). Donor-only NLL was `17.4222` versus `17.5600` without memory and `17.6334` with hash-remapped donor rows (`p = 0.232` and `p = 0.088`). Across eight `AAII-128` modes (`1,024` item-mode evaluations; `2,048 + 32` token budget) under a fixed heuristic grader, native memory scored **`73/128`** versus **`66/128`** without memory; alternating native/donor memory scored **`69/128`** versus **`62/128`** with remapped donor rows. All 12 planned binary contrasts were inconclusive after Holm correction (adjusted `p >= 0.75`), and strict-parser diagnostics shifted rankings (`40–51/128`). Authentic donor lookups achieved **`18.1x–21.2x`** higher gate-pass rates than hash-remapped lookups, without isolating content from injection density. These results demonstrate SSD-backed Engram mounting feasibility and motivate testable portability hypotheses without establishing confirmatory binary accuracy transfer.

---

## 1. Introduction

Conditional Memory (**Engram**) (Cheng et al., `arXiv:2601.07372`) augments sparse Mixture-of-Experts (MoE) language models with $O(1)$ n-gram hash-lookup tables, scaling embedding-like factual storage more economically than adding routed MLP experts alone (Liu et al., `arXiv:2601.21204`). Inspecting shard manifests across two prominent open-weight families shows that while the non-Flash flagships we audited (`tencent/Hy4` at `~1.55 TB` / 78 layers and `deepseek-ai/DeepSeek-V4-Pro-0813` at 61 layers) contain zero Engram tensors, compact sparse-active (`~11B–12B` active) `-Flash` releases incorporate hundred-gigabyte Engram tables: **Tencent `Hy4.1-Flash`** (`63.5B` nominal Engram specification; `660,006,416 x 192 B = 118.02 GiB` BF16 table payload across `Layers 1, 11, 21, 31`) and **DeepSeek `V4.1-Flash-1214`** (`768,022,850 x 272 B = 194.56 GiB` `Q8_0` sidecar payload at `Layer 1`).

Deploying or repurposing such tables outside multi-node clusters encounters two obstacles:

1. **Tokenizer & Backbone Coupling**: Because slot hashes are computed over model-specific token IDs and co-adapted with internal residual streams during pretraining, pretrained Engram tables are ordinarily treated as single-model weights.
2. **Single-Node Memory Capacity**: Even when a `100B+` MoE backbone is quantized to 4-bit (`RadixArk/Hy4.1-flash-NVFP4`, `90.97 GiB`), keeping `118–313 GiB` of Engram tables fully resident in RAM/VRAM exceeds `128 GB` unified-memory workstations.

Our preceding exploratory system, **NemoSand** (`v0.2.0`, commit `8daeed4`), mounted `DeepSeek-V4.1-Flash-1214`'s `194.56 GiB` `Q8_0` Engram onto an Engram-free `NemoChonk-Nano-95B` backbone (`tekken` tokenizer) over SSD `mmap`, reporting `60/128 -> 71/128` on `AAII-128` (`b=13, c=2`, nominal two-sided McNemar `p = 0.0074`; authentic vs. hash-remapped `71` vs. `65/128`, nominal `p = 0.0923`). Yet an experiment on an Engram-free recipient cannot answer:
- **RQ1 (Native Reference Comparison)**: On a single fixed backbone, how does a lightweight post-hoc single-layer graft compare against native jointly pretrained multi-layer Engrams?
- **RQ2 (Plug-Out, Cross-Grafting, Dual-Mounting, and Token Alternation)**: How do diagnostic answer likelihoods, selective abstention, and long-horizon Chain-of-Thought (CoT) respond when native Engrams are disabled (`A0`), replaced (`B`), dual-mounted (`C` / `D-1`), or alternated (`D-2`) against fixed-seed within-bucket hash-remapped controls (`B_SHUF`, `C_SHUF`, `D-2_SHUF`)?

---

## 2. SSD-Backed 403.5 GiB `mmap` Runtime and Adapter Architecture

Combining `RadixArk/Hy4.1-flash-NVFP4` (`90.97 GiB`), native 4-layer BF16 Engrams (`118.02 GiB`; deep `Layers 11, 21, 31 = 88.52 GiB`), and the `DeepSeek-V4.1-Flash-1214` `Q8_0` donor sidecar (`194.56 GiB`) totals **`403.5 GiB`** of weights and tables (`~403.6 GiB` with adapter/metadata binaries) on a single `121.69 GiB` GB10 UMA workstation (`4 KiB` page size, `3.6 TB` NVMe SSD). Rather than keeping full tables resident in RAM/VRAM—and distinct from strict zero-copy DMA, since selected active rows are staged in host memory, dequantized, and copied to GPU tensors—GraftGram bounds residency via four mechanisms:

1. **Swap-Bounded Sequential Shard Loading**: Detaches `.clone()` tensors onto device memory from `safetensors` reference-counted `mmap` views and invokes `torch.cuda.synchronize()` followed by advisory `posix_fadvise(..., POSIX_FADV_DONTNEED)` per shard, completing `90.97 GiB` backbone startup with `13–15 GiB` free UMA and `0.0 MiB` observed net swap delta.
2. **GIL-Free C++17 Dual-Thread Gather & 3-Thread Deep Prefetcher**:
   - At `Layer 1`, Python releases the GIL while a persistent C++ worker (`PersistentHyWorker`) gathers native BF16 rows (`192 B/row`) concurrently with the main C++ thread gathering and IEEE-754 LUT-dequantizing donor `Q8_0 -> FP32` rows (`272 B/row`) after sorted `MADV_WILLNEED` page coalescing.
   - At step start, lookups for `Layers 11, 21, 31` (`88.52 GiB`) are dispatched to three background C++ threads behind `Layers 1–10` GPU compute under an advisory ring-tracked `DONTNEED` page-cache quota (`8 GiB` default, configurable to `2 GiB` with `64 MiB` slack).
3. **RFC-3629 Causal UTF-8 Windowed Vocabulary Bridge**:
   Scans trailing continuation bytes (`<= 3` bytes for the final code point) across a 24-token `Hy4.1` ByteLevel-BPE window to extract contiguous valid RFC-3629 UTF-8 suffixes before re-tokenizing into `DeepSeek-V4.1` (`129,280` vocab). Incomplete multi-byte trailing positions causally withhold donor injection to prevent `U+FFFD` (`ID 4341`) collisions, and structural tokens (`ID >= 120000`, e.g., `<think:opensource>`) reset donor context boundaries.
4. **4-Stream Dynamic `iHC` `M4-Sparse` Adapter (`6144 -> 5 x 3072` Runtime Projection)**:
   Across `67,291` exact-match UTF-8 shared vocabulary candidates, linear alignment attains **`97.46%` input-embedding Top-1** and **`99.71%` LM-head Top-1** retrieval on `2,048` validation anchors. At runtime, the fitted `Layer 1` `M4-Sparse` adapter projects flattened `6144`-d donor states into `5 x 3072` outputs (`4` stream keys + `1` shared value; `94,371,840` FP32 parameters, `360 MiB`, `~188.7M` dense projection FLOPs per eligible lookup prior to gating). Value weights are fitted by ridge regression on RMS-normalized pure `Layer 1` updates (uncentered $R^2 = 1 - \text{SSE}/\sum y^2 = 0.7113$; unseen fired value cosine `0.2424` vs. `0.2378` shifted control; `Mode C` vs. native dynamic cosine `-0.0044`). Post-sigmoid excess-RMS stream weights `[0.091404, 0.256247, 0.513766, 0.138582]`, unit-RMS value normalization, and hard sparse gating $\max(0, g - 0.05)$ ($\alpha = 0.0236$) achieve **`17.6x–35.3x` global** and **`102x–408x` trunk Stream 2** pass-rate selectivity over `SplitMix64` remapped controls across seeds `42, 43, 44` (`3,175` validation positions, `2,453` unseen).

---

## 3. Experimental Design & Statistical Governance

| Mode | Native 4L (`118.02 GiB`) | Donor DS1214 (`194.56 GiB`) | Hash Addressing | Role in Ablation |
|---|---|---|---|---|
| **`A0`** | Off | Off | — | Lower reference: 42-layer backbone with all Engrams disabled |
| **`A`** | **On (`L1,11,21,31`)** | Off | Authentic | Upper reference: native jointly pretrained 4-layer Engram via SSD `mmap` |
| **`B`** | Off | **On (`L1`)** | Authentic | Standalone cross-model graft into disabled `A0` backbone |
| **`B_SHUF`** | Off | On (`L1`) | `SplitMix64` (seed 42) | Fixed-seed within-bucket hash-remapping control for `Mode B` |
| **`C`** | **On (`L1,11,21,31`)** | **On (`L1` parallel)** | Authentic | Concurrent dual-mount of native 4-layer + foreign donor Engram |
| **`C_SHUF`** | On (`L1,11,21,31`) | On (`L1` parallel) | `SplitMix64` (seed 42) | Fixed-seed within-bucket hash-remapping control for `Mode C` |
| **`D-1`** | On (`L1,11,21,31`) | On (`L1` serial) | Authentic | Numerical equivalence & latency baseline for `Mode C` |
| **`D-2`** | UTF-8-eligible alternating | UTF-8-eligible alternating | Authentic | Saturation-credit UTF-8 token alternation (native fallback on control/incomplete tokens) |
| **`D-2_SHUF`** | UTF-8-eligible alternating | UTF-8-eligible alternating | `SplitMix64` (seed 42) | Fixed-seed within-bucket hash-remapping control for `Mode D-2` |

**Statistical Governance**: A locally timestamped evaluation policy (locked prior to non-`A` `batch=16` `AAII-128` execution; independent external pre-registration prior to all outcomes was not established) defined an $m=12$ binary hypothesis family (`H01..H12`) tested with two-sided exact binomial McNemar tests, Global Holm-Bonferroni step-down FWER adjustment ($\alpha = 0.05$, initial rank threshold `0.00417`), and descriptive unadjusted Agresti-Min 95% confidence intervals. Teacher-forced likelihoods on `AA-Omniscience-300` (`1,669` target tokens across `300` answers under the fixed recipient tokenizer) were designated `diagnostic_only` and tested with unadjusted 100,000-iteration paired sign-flip permutation tests on per-item token-mean NLL (`mean_nll`) and answer-sequence total NLL (`sum_nll`, nats/answer).

---

## 4. Systems Performance, Estimated Bandwidth, and SWA Reclamation Probe

1. **Williams `6x6` Cold/Warm I/O Benchmark (36 Cells x Paired Cold->Warm = 72 Runs)**:
   Across 6 domain prompts (`~2,050` tokens + `64` decode tokens at `width=1`), warm decode throughput dropped by **`1.97%`** (`11.889 -> 11.655 tok/s`, `+2.00%` TBT) for `118 GiB` native 4-layer mounting (`Mode A`) and **`5.04%`** (`11.290 tok/s`, `+5.30%` TBT) for `313 GiB` dual mounting (`Mode C`, vs. `11.362 tok/s` serial `D-1`), with `0.0 MiB` net swap delta (`MemAvailable >= 11.81 GiB`). Median TTFT increased by `+12.3%–+37.2%` cold and `+3.9%–+19.1%` warm.
2. **Estimated Active-Byte Bandwidth & Batched Throughput**:
   Static shard accounting shows `13.083 GB/tok` ($10^9$ B; `83.36%`: 42 MLA/SWA layers `9.99 GB`, shared/LatentMoE projections `2.10 GB`, `lm_head` `0.74 GB`, Layer-0 dense MLP & norms `0.253 GB`) remains BF16/FP32 while 16 active NVFP4 experts across 41 MoE layers contribute `2.612 GB/tok` (`16.64%`), corresponding to `15.695 GB / 0.084115 s = 186.59 GB/s` estimated active-weight traffic at `width=1`. Synchronous `InprocClient` (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) at `batch=16` recorded **`0 / 16` within-batch repeat token-ID SHA-256 mismatches** and raised pure-step decode throughput across all 8 `AAII-128` modes to **`71.30–80.36 tok/s`** (`6.62x` pure-step / `6.52x` wall-time on the 16-item gate vs. `width=1`, with `14/16` verdict agreement and `0/16` exact trajectory SHA parity due to batch reduction order). Tested numerical equivalence (`0.000000` logprob diff) holds specifically for `C(alpha=0) == A`, `C == D-1`, and 6-mode cyclic restore at fixed chunking, whereas `chunk=256 vs 16` shifts FP8 MLA logprobs by `0.0627` (`A`) and `0.0561` (`D-2`).
3. **Live `96,000`-Token SWA Block Reclamation Probe**:
   A concurrent `2 x 48,000`-token (`+4` decode tokens/seq) probe inside a fixed `2.50 GiB` (`1,065`-block) KV pool surpassed the `83,712`-token non-SWA capacity ceiling in `52.79 s` (`min MemAvailable = 5.38 GiB`, `0.0 MiB` net swap delta), verifying live 30-layer SWA (`window=512`) block reclamation. Full `1M`-token execution remains untested (`~38.47 GiB` estimated KV across the 12 full-attention layers).

---

## 5. Empirical Quality & Ablation Findings

**Upfront Statistical Scope**: All 12 planned binary McNemar contrasts (`H01..H12`) yielded Holm-adjusted `p >= 0.75` (`INCONCLUSIVE`), and binary `AAII-128` rankings vary substantially under stricter answer parsing (Table 3). Accordingly, we claim **no confirmatory binary accuracy transfer** from the foreign `DS1214` donor onto `Hy4.1-Flash`.

### 5.1 `AA-Omniscience-300` Diagnostic NLL & `AA-Omniscience-100` (`no_think`)

| Mode | Token `mean_nll` ↓ | Answer `sum_nll` (nats) ↓ | Paired `Δsum_nll` (Unadj. `p`) | `Omni-100` Corr / Wrong / Abst | Selective Precision ↑ | Net Score ↑ | Donor Fires |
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

### 5.2 `AAII-128` 4-Pillar Evaluation (`2,048 + 32` Token Budget, `batch=16`, 1,024 Item-Mode Runs)

| Mode | `AA-Omni` | `HLE-Gold` | `GPQA-Dia` | `MMLU-JA` | **Primary (`128`)** | **Diag. Strict (5-Tier)** | Pure `tok/s` | Forced | Donor Fires (Pass Rate) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Mode A`** (Native 4L) | `6/32` | `16/32` | `27/32` | `24/32` | **`73 / 128 (57.0%)`** | `47 / 128 (36.7%)` | `75.47` | `94` | `0` |
| **`Mode C_SHUF`** | `5/32` | `17/32` | `23/32` | `25/32` | **`70 / 128 (54.7%)`** | `48 / 128 (37.5%)` | `71.30` | `95` | `2,902 / 479,368` (`0.61%`) |
| **`Mode D-2`** (Alt-Tokens) | `6/32` | `12/32` | `28/32` | `23/32` | **`69 / 128 (53.9%)`** | `49 / 128 (38.3%)` | `74.42` | `101` | `27,861 / 247,659` (`11.25%`) |
| **`Mode A0`** (Disabled) | `4/32` | `12/32` | `27/32` | `23/32` | **`66 / 128 (51.6%)`** | **`51 / 128 (39.8%)`** | **`80.36`** | `98` | `0` |
| **`Mode B_SHUF`** | `6/32` | `12/32` | `28/32` | `20/32` | **`66 / 128 (51.6%)`** | `50 / 128 (39.1%)` | `76.27` | `97` | `2,942 / 488,926` (`0.60%`) |
| **`Mode C`** (Native 4L ‖ DS) | `4/32` | `14/32` | `25/32` | `22/32` | **`65 / 128 (50.8%)`** | `47 / 128 (36.7%)` | `72.18` | `97` | `53,137 / 484,167` (`10.97%`) |
| **`Mode B`** (Donor L1) | `3/32` | `14/32` | `24/32` | `24/32` | **`65 / 128 (50.8%)`** | `46 / 128 (35.9%)` | `76.24` | `96` | `53,498 / 481,531` (`11.11%`) |
| **`Mode D-2_SHUF`** | `3/32` | `10/32` | `26/32` | `23/32` | **`62 / 128 (48.4%)`** | `40 / 128 (31.3%)` | `74.48` | `102` | `1,269 / 239,116` (`0.53%`) |

1. **Native-Memory Removal (`A` vs. `A0`)**: Disabling native 4-layer Engrams degrades diagnostic `Omniscience-300` `sum_nll` by `+1.0981 nats` (unadjusted `p = 0.00066`) and shifts primary `AAII-128` from `73/128` to `66/128` (`b=12, c=5`, raw `p = 0.1435`, Holm `p = 1.00`). Equal aggregate `GPQA-Diamond` scores were observed (`27/32` vs. `27/32`, with `4` discordant items: `25` both-correct, `2` `A`-only, `2` `A0`-only; this does not establish item-level invariance), while descriptive drops occurred on `HLE-Gold` (`16 -> 12/32`) and `AA-Omniscience` (`6 -> 4/32`).
2. **Gate Selectivity & Long-CoT Interference Hypothesis (`B, C` vs. `B_SHUF, C_SHUF`)**: Authentic donor addressing passes the $\tau = 0.05$ sparse gate at **`18.13x–21.20x` higher rates** than hash-remapped controls (`18.46x` in `B`, `18.13x` in `C`, `21.20x` in `D-2`), and `Mode B` shows a small non-significant diagnostic NLL reduction (`17.4222` vs. `17.5600` `A0` [`p = 0.232`] and `17.6334` `B_SHUF` [`p = 0.088`]). On long-CoT `AAII-128`, however, `B` and `C` score `65/128` (vs. `70/128` on `C_SHUF`), motivating the hypothesis that `~418` uncalibrated `Layer 1` donor gate events per item across Stage-1/2 trajectories perturb coupled deep layers (`L11, 21, 31`).
3. **Token Alternation (`D-2` vs. `D-2_SHUF`)**: While short `no_think` recall drops to `2/100` (`sum_nll` `16.8884` vs. `16.8044` on `D-2_SHUF`, `p = 0.476`), on long-CoT `AAII-128` `D-2` scores `69/128` vs. `62/128` on `D-2_SHUF` (`b=11, c=4`, raw `p = 0.1185`, Holm `p = 1.00`; `49` vs. `40` under the 5-tier strict diagnostic parser, still below native `A` primary `73/128`).

---

## 6. Engineering Conditions, Limitations, and Future Work

Synthesizing NemoSand and GraftGram suggests four engineering prerequisites and testable hypotheses for cross-model Engram portability: (1) *Shallow `Layer 1` Lexical Alignment* (`97.46%–98.97%` validation Top-1 embedding retrieval), (2) *Causal RFC-3629 UTF-8 Boundary Filtering*, (3) *Hyper-Connection Stream Masking & Sparse Thresholding* (`18.1x–21.2x` live gate-rate selectivity), and (4) *Recipient Memory Vacancy & CoT Injection-Density Control*.

**Key Limitations**: (1) `94–102/128` `AAII-128` items used Stage-2 forced `</think>` closing under the `2,048 + 32` budget, and primary heuristic substring/trailing-capital grading exhibits strong parser sensitivity (`Diag. Strict: 40–51/128`, reversing `A` vs. `A0`); (2) `SplitMix64` modular remapping is many-to-one and non-dose-matched (`single seed = 42`); (3) $N \in \{100, 128\}$ (with `32` shared `AA-Omniscience` items) is underpowered under $m=12$ Holm control; and (4) full `1M`-token execution remains untested beyond the `96,000`-token SWA reclamation probe. Future work targets dose-matched norm-controlled value swaps, `8,192`-token blind-graded evaluations, `<think>`-gated or multi-layer KL-distilled (`M5`) adapters, and hash-verified cross-generational 4-layer cartridge swapping between `tencent/Hy4-flash` (v4.0) and `Hy4.1-Flash` (v4.1).
