# GraftGram v1.1.0 · Phase 4 Tier 1

[Zenodo DOI 10.5281/zenodo.25646522](https://doi.org/10.5281/zenodo.25646522) · [Paper](paper/main.pdf) · [LaTeX archive](paper/arxiv_submit.tar.gz) · [Results](reports/phase4/tier1/final_report.md)

This revision compares native and donor memory at matching injection sites. The source of the experiment is the Phase 4 working tree based on `ecffc75565e1d0760606a7f49a54a8d9e78d8e53`. The final Tier 1 results were compiled on 2026-12-26 at 03:47:13 UTC. The exploratory Tier 3 run was discontinued. No partial Tier 3 outcomes were used.

- [Experiment plan](reports/phase4/preregistration.json) and [environment](reports/phase4/tier1/environment_manifest.json). The 194.56 GiB sidecar contains two donor tables, D1 and D14. Phase 3 accessed D1 only.
- [Scoring data](reports/phase4/tier1/) contain 12,600 teacher-forced loss rows and 3,152 generation scores. Within each suite, `task_id` indexes sorted original identifiers to preserve pairing. A0, A4, B1 and B1_SHUF reuse verified Phase 3 AAII-128 predictions. The public extracts omit raw generation tokens, prompts and local asset directories.
- [Statistical tests](reports/phase4/tier1/statistical_tests.csv) use separate families for each metric. There are 16 of 16 primary comparisons for each loss metric, eight for AAII-128 and twelve for direct generation. In the original `INTERACTION` rows the program copies `raw_p` to `holm_p`. Interpret these entries as nominal values only.
- Run `python reports/phase4/tier1/check_scores.py` from the repository root to check the published scores. The frozen files are in `reports/phase4/tier1/` here and directly in `reports/phase4/` in the Zenodo ZIP. The GitHub package and CLI version is 1.1.0. The earlier Zenodo source snapshot retains its internal Python version of 0.1.0.
- `paper/main.pdf` and `paper/arxiv_submit.tar.gz` are byte-identical to the Zenodo files. `SHA256SUMS.txt` covers every tracked file except itself, using Git blob contents before any checkout-time line-ending conversions.

---

## Phase 3 · [Original nine-mode study](https://doi.org/10.5281/zenodo.25636501)

This manifest documents the hardware, software container digest, model/sidecar assets, evaluation parameters, and report errata notes corresponding to the technical report *GraftGram: SSD-Backed Native and Cross-Model Engram Mounting — A Nine-Mode Ablation on `Hy4.1-Flash`* (`RNA4219`, December 2026).

### 1. Execution Hardware & Software Environment

| Component | Specification |
|---|---|
| Host Platform | Single NVIDIA GB10 Unified-Memory Workstation (`121.69 GiB` usable LPDDR5x UMA) |
| OS & Kernel | Ubuntu `24.04.4 LTS`, `Linux 6.17.0-1029-nvidia aarch64`, `PAGESIZE = 4096 B` (`4 KiB`) |
| NVMe Storage | `nvme0n1` (`ESL04TBTLCZ-27J4-TYN`, `3.6 TiB` TLC NVMe SSD, POSIX `mmap` + `MADV_WILLNEED` / `POSIX_FADV_DONTNEED`) |
| Container Image | `vllm/vllm-openai:nightly` (`sha256:b1c67f3e2b6921e829381cb6ba65cb1e3a781eed5f4cd73d71af134b4a64e52e`) |
| Batched Determinism Flags | `VLLM_ENABLE_V1_MULTIPROCESSING=0` (synchronous `InprocClient`), `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `temperature=0.0` |

### 2. Model, Engram Sidecar, and Fitted Adapter Assets

| Asset | Source / Format | Footprint & Integrity |
|---|---|---|
| Recipient Backbone | `RadixArk/Hy4.1-flash-NVFP4` (42 layers, 512 routed experts, top-16 active, 4-stream `iHC`) | `90.97 GiB` (28 safetensors shards; `13.083 GB/tok` BF16/FP32 + `2.612 GB/tok` active NVFP4) |
| Native 4-Layer Engram | Extracted from `tencent/Hy4.1-flash` (`Layers 1, 11, 21, 31`) | `660,006,416` rows x `192 B` BF16 = `118.018 GiB` (`29.50 GiB` L1 + `88.515 GiB` L11/21/31) |
| Foreign Donor Sidecar | Extracted from `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`Q8_0` sidecar, D1 accessed) | `768,022,850` rows x `272 B` `Q8_0` = `194.555 GiB` |
| Combined Footprint | Backbone + Native 4L + Donor sidecar (D1 accessed) | `403.54 GiB` payload (`~403.6 GiB` including metadata & `360 MiB` FP32 adapter) |
| Fitted `M4-Sparse` Adapter | `hy4-ds1214-m4-sparse-adapter/v2` (`6144 -> 5 x 3072`, `94,371,840` params, `tau=0.05`, `alpha=0.0236`) | Weights SHA-256: `2d0f141d42d106082b47368afbf1c2ce606d1acd95a29082ce7136683396e52a` |
| Evaluation Policy | `contracts/evaluation_policy.json` (`hy4-engram-ssd-3phase-v3-m12-b16-locked`) | Policy SHA-256: `7fae4f7b8ee09893dcf7ada9c97ac7834cbde0fabe4ac36456311aaba2a3d5a8` |

*Note on Redistribution Rights*: Upstream model weights (`tencent/Hy4.1-flash`, `RadixArk/Hy4.1-flash-NVFP4`, `deepseek-ai/DeepSeek-V4.1-Flash-1214`) and third-party benchmark prompt texts (`AA-Omniscience`, `HLE`, `GPQA-Diamond`, `MMLU-ProX-JA`) remain under their respective upstream licenses and are not redistributed in this repository. All custom runtime code, C++17 `mmap` readers, scoring scripts, and audited evaluation telemetry (`results/raw/*.jsonl`, `reports/*.json`) are released under the MIT License.

### 3. Evaluation Suites & Errata / Audit Notes

1. **Suite Composition & Overlap**:
   - `AA-Omniscience-300` (`diagnostic_only` teacher-forced NLL): 300 items (`1,669` target answer tokens under the recipient `Hy4.1` tokenizer, `1–45` tokens/answer).
   - `AA-Omniscience-100` (`no_think` direct generation, `batch_size=1`, max `64` tokens, observed mean `4.11–5.29` generated tokens): 100 stratified items across 4 domains.
   - `AAII-128` (`reasoning_effort="high"`, synchronous `batch_size=16`, `2,048` Stage-1 thinking tokens + `32` Stage-2 forced-close tokens with suffix token IDs `[120030, 198, 16435, 6144, 25]`): 128 items (`32` `AA-Omniscience`, `32` `HLE-Gold`, `32` `GPQA-Diamond`, `32` `MMLU-ProX-JA`). Note that the 32 `AA-Omniscience` items in `AAII-128` overlap `AA-Omniscience-100` (evaluated under different reasoning modes and documented in `contracts/evaluation_policy.json`).
   - Historical `NemoSand` reference rows (`base = 60/128`, `m4_old = 71/128`) are imported from `RNA4219/NemoSand` release `v0.2.0` (commit `8daeed473b134b5d449faa974084494052331878`).
2. **Report Errata & Interpretation Notes**:
   - `reports/stage4_3layer_verification.json`: `sample_ttft_s = -1797476864.669937` resulted from subtracting a wall-clock epoch timestamp from `time.monotonic()` in an early 3-layer gate probe; all reported TTFT/TBT timings in the paper come exclusively from `reports/phase3_williams_io_report.json` and `reports/phase3_audited_evaluation.json`.
   - `reports/phase3_1m_swa_reclamation_probe.json` vs. `reports/phase3_williams_io_report.json`: Live SWA block reclamation is empirically verified at **`96,000` concurrent tokens (`2 x 48,000` + `4` decode tokens)** inside a `2.50 GiB` (`1,065`-block) KV pool (`non_swa_capacity_ceiling_tokens = 83,712`). Analytical `1M`-token KV projections (`9.647 GiB` vs. `38.469 GiB` with `null` introspected group specs) were not tested end-to-end and are excluded from empirical claims.
