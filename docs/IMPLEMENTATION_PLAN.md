# DGX Spark 1台でのHy4.1 Flash NVFP4・DS1214 Engram SSD mmap実装計画（敵対的検証改訂・3フェーズ版）

2026年12月25日 ｜ 敵対的検証反映済み改訂版（3フェーズ分割・拡張対照群・カーネル/UMA保護・事前登録評価契約準拠）。
対象モデル: [RadixArk固定版 (`1e84bce5`)](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4/tree/1e84bce5843fd80cb48d9bc0c8cfe9bc1b543be9)（DGX Spark ローカル `/home/rna4219/models/RadixArk/Hy4.1-flash-NVFP4` 全28シャード検証済みのため追加量子化・再取得不要）。
成果物・計測レポート管理: `NemoSand` リポジトリとは完全分離した独立リポジトリ `hy4-engram-ssd` で管理・報告する。

**Stage 0 実機照合結論に基づき、vLLM（`vllm/vllm-openai:nightly` ARM64、`FlashSM120SparseBackend` / `FlashSM120SWABackend`）を主実装対象とする。** DGX導入済みの SGLang（`0.5.24.dev1+gcd1dc28`）は学習可能 DSA attention sink に対して `SM90a/SM100f` 専用の `flashmla_sparse` を強制して GB10（SM121）で実行時例外となり、さらに `hunyuan_v4_flash.py` の `.weight_scale → _inv` 変換により `ModelOptFp4` MoE の62,976スケール行列が未ロードとなる実機欠陥を確認したため、GB10（Capability 12）専用 FlashInfer SM120 Sparse MLA＋sink＋`fp8_ds_mla`＋ModelOpt NVFP4 経路を備える vLLM で一貫実装する。

---

## 1. 3フェーズ構成と比較モード体系（選択肢A）

未学習アダプターによる前提デッドロックと、共学習済み純正Engram 4層（計 `118.018 GiB`・`63.36B`＝総パラメータの `28.8%`）剥奪による因果交絡を排除するため、実装・検証を以下の3フェーズに分離する。

- **Phase 1（純正SSDオフロード基盤：Mode `A0` vs `A`）**: DS資産に一切依存せず、純正4シャードの read-only `mmap`＋GIL解放C++非同期readerを実装し、純正4層オフ対照 `A0` と純正SSD版 `A` のメモリ・I/O・品質差（純正Engram固有寄与 `A - A0`）および週末切替判断用の単体ベースラインスコアを確立する。
- **Phase 2（Hy4.1 4ストリーム動的iHC活性診断・監査済みDSアダプター学習）**: `NemoSand-8daeed4-audited.patch` および `capture_fp16.diff` の全修正（`ggml_fp32_to_fp16` 丸め、未完UTF-8 `nc_complete_utf8_end` 保留、訓練分割のみでの値スケール・P99較正）を適用し、Hy4.1 Layer 1 の4ストリーム動的iHC分布計測・共有語彙アンカー抽出・`5120→3072` 射影および `M4-Sparse` ゲート学習を実施し、CAS SHA-256で凍結する。オフライン検証で信号不成立時は `NO_CANDIDATE` として Phase 3 を中止する。
- **Phase 3（全モード・対照群比較）**: Phase 2 の凍結アダプターを用い、以下の主モードおよびモード別 `SHUFFLED_HASH` / 同発火マスク値シフト対照を比較する。

| 選択値 | 名称 | 純正Hy4（4層） | DS1214（層1） | 読み出しと残差適用 | 比較・因果識別目的 |
|---|---|---|---|---|---|
| `A0` | `ZERO_ENGRAM` | なし | なし | 全4層の純正Engram更新とDS更新を省く（iHC `carry` 確定境界は維持） | 共学習済み純正4層剥奪ダメージ（`A - A0`）の基準 |
| `A` | `HY_ONLY` | 全位置 | なし | 純正4層（層1・11・21・31）をSSD mmapから適用 | 純正SSD版の基準・週末切替の第一候補 |
| `B` | `DS_ONLY` | なし | 全位置 | 純正4層を省き、層1でDSのみ適用（対照 `B_SHUF` を併設） | `(B - A0)` vs `(B_SHUF - A0)` によるDS単独回復量 |
| `C` | `PARALLEL` | 全位置 | 全位置 | Layer 1で `Hy4[L1]` と `DS[L1]` を同時発行、両方適用（対照 `C_SHUF` 併設） | 並行I/Oの効果および `C - A` / `C - C_SHUF` の上積み検証 |
| `D-1` | `SERIAL_BOTH` | 全位置 | 全位置 | Layer 1で `Hy4[L1]` 取得完了後に `DS[L1]` を発行（後半3層はCと同条件） | Cと同一計算・同一クリティカルパスでの純粋な発行順比較 |
| `D-2` | `ALTERNATE_TOKENS` | 偶数文字完了単位 | 奇数文字完了単位 | UTF-8文字完了単位の論理位置ごとに一方のみ取得・適用（対照 `D-2_SHUF` 併設） | I/O削減と品質変化・未完UTF-8空白回避の比較 |

### モード切替とプロセス・メモリ隔離仕様

- `engram_mode` の初期値は `A` とする。未知の値や必要資産・アダプターSHA不一致時は起動または切替時に即時エラー（fail-closed）とする。`A0`・`A` はDS資産なしで動作させる。
- **vLLM V1 マルチプロセス切替プロトコル**: `EngramConfig` は起動時設定とし、モード切替は要求パラメータではなく、要求キュー空確認後の `LLM.collective_rpc("switch_engram_mode", args=(mode,))` で Worker プロセス内にてアトミックに実行する。切替時は **未完了I/O完了待ち → `torch.cuda.synchronize()` → 前要求の `HYV4FlashModelState` スロット・KV・PrefixCache・Hot-Rowキャッシュ破棄 → 不使用表の `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` 実行後に `munmap`/close** の順を厳守する（Linux VFSでは `munmap` 単体ではページキャッシュが解放されないため `POSIX_FADV_DONTNEED` を必須とする）。
- 切替所要時間は推論時間と分離記録し、`A → A0 → B → C → D-1 → D-2 → A` の一周後に初回 `A` と復帰後 `A` の logits / 貪欲生成列が完全一致することを検証する。

### CとD-1の厳密な比較境界（Layer 1 クリティカルパス整合化）

DS注入位置が Layer 1（0始まり）であるため、Layer 11・21・31 の純正48行/tok を D-1 の Layer 1 待機条件に含めると人為的ストールが生じる。これを防ぐため、比較境界を以下に統一する。

| 時点 | `C` (`PARALLEL`) | `D-1` (`SERIAL_BOTH`) |
|---|---|---|
| 行ID確定後（Layer 0前） | `Hy4[L1]`（16行/tok）と `DS[L1]`（24行/tok）をGIL解放C++ワーカーで同時発行 | `Hy4[L1]`（16行/tok）のみ先行発行 |
| Layer 1 取得中 | 先に完了した枝からPinnedバッファへ格納・H2D転送可能 | `Hy4[L1]` のCPUバッファ格納完了後に `DS[L1]` を発行 |
| 後続3層（L11/21/31） | Layer 1 発行後、両モード同一条件で後続MoE層のGPU演算と非同期重畳先読み | Cと完全同条件で後続層と非同期重畳 |
| Layer 1 残差更新 | 同一入力残差 `h_pre` を両ゲートが参照し、`h_pre + Δ_Hy4(h_pre) + Δ_DS(h_pre)` の固定順で加算 | Cと完全同順（完了順では加算しない） |

### D-2のUTF-8文字完了単位の交互位相と非選択位置保護

日本語多バイト文字のBPE途中分割位置で未完UTF-8保留（`is_dead=True`）が起きた際、物理トークン偶奇固定では「奇数位置でDS保留（両枝ゼロ）→直後の文字完成偶数位置でDSスキップ（複合語全体でDS完全消失）」が生じる。これを解消するため以下の仕様を採用する。

- **文字完了単位の偶奇切替**: バッチpadding（`t >= num_actual_tokens`）を除外した要求内トークン列において、制御トークン（BOS等）および未完UTF-8途中バイト位置では位相カウンタ `char_step` を進めず（制御トークンは両枝無効、未完UTF-8途中トークンは純正BPEトークンIDが有効な場合 `char_step` 偶数なら純正のみ適用・奇数ならDS保留を記録）、**UTF-8コードポイントが完了した有効トークンごとに `char_step` を `0, 1, 2, ...` と進め、偶数で純正4層、奇数でDSを選択**する（比較用に物理トークン位置 `pos_logical % 2` 固定モードも計測フラグで切替可能とする）。
- **両履歴の全トークン進行**: 純正の直前2トークン履歴（`lookback_token_ids`）とDS用の直近8トークン＋未完UTF-8末尾バイトリングバッファは、選択枝に関わらず全実トークンで因果的に更新する。分割prefill境界でもリセットしない。
- **非選択位置の単位RMSバイアス爆弾防止**: `FlashEngram` の `value_proj.bias` は非ゼロであり、`_gated_update_kernel` は `x=0` でも `value_proj.bias` を単位RMSへ正規化増幅して `live = max(hashes >= 0) > 0` が真なら残差へ加算する。したがってD-2では **選択位置インデックス `sel_idx` の部分テンソル `hidden[sel_idx]` のみを `FlashEngram` / DSアダプターに通して書き戻す**（または非選択位置のlookup用・Gate用 `hashes[t, :]` を全16列とも `-1` にマスクする）ことを必須とし、Gateへ未マスクの元IDを渡すことを禁止する。

---

## 2. 実機前提とDGX Spark計画メンテナンス実行枠（決定事項2）

- **ハードウェア**: DGX Spark（GB10 / SM121 / ARM64 Ubuntu 24.04.4 / Driver `580.173.02` / CUDA `13.0` / 統合メモリ `121.69 GiB`）。
- **計画メンテナンス枠プロトコル**: 常駐 `nemosand.service`（`:18085`、約 `74.4 GiB` 占有、稼働時 `MemAvailable ≈ 47.3 GiB`）と同居したままでは `108〜109 GiB` を要する単機試験は物理的に不可能なため、オーナ承認済みメンテナンス枠として以下を実行する：
  1. 停止前に `GET http://127.0.0.1:18085/health`（HTTP 200）と PID・設定を記録。
  2. `flock` 排他ロック下で `systemctl --user stop nemosand.service` を実行し、GPUプロセス解放と `MemAvailable >= 112 GiB` を確認してから実重み試験を開始。
  3. 試験完了または異常中止（`trap EXIT INT TERM`）時に単一実行保証付きで `systemctl --user start nemosand.service` を実行し、`HTTP 200 {"status":"ok"}` 復帰および単一PID稼働を検証する。
- **初期推論条件**: `TP=1, PP=1, DP=1`、テキストのみ、`batch=1`（並列幅 `width=1` 固定）、コンテキスト上限 `32K`（ベンチマーク比較枠は `4,096`〜`32,768`）、分割prefill（`512`〜`2,048`）、`kv_cache_dtype="fp8_ds_mla"`（Stage 0単層検証で `kv_scale_policy=forbidden` との互換性を確認し、非互換時は `bfloat16` KV [`32K` で `+0.19 GiB` 差] を使用）、DFly投機・CUDA Graph・`torch.compile`・Prefix Cache 無効。

---

## 3. 純正表の読み込みとGIL解放C++非同期行取得

### シャード境界とページキャッシュ保護

| 0始まり層 (`config.engram_layer_ids - 1`) | シャード番号 | 行数 (`[rows, 96]` BF16) | データ開始byte | サイズ (GB / GiB) |
|---|---:|---:|---:|---:|
| `1` (`id=2`) | `model-00009-of-00028.safetensors` | `164,994,380` | `152` | `31.678921 / 29.503294` |
| `11` (`id=12`) | `model-00007-of-00028.safetensors` | `164,999,008` | `152` | `31.679810 / 29.504122` |
| `21` (`id=22`) | `model-00004-of-00028.safetensors` | `165,004,086` | `152` | `31.680785 / 29.505030` |
| `31` (`id=32`) | `model-00001-of-00028.safetensors` | `165,008,942` | `152` | `31.681717 / 29.505898` |

1. **1始まり→0始まり変換**: `config.engram_layer_ids`（`[2, 12, 22, 32]`）から `layer_idx = layer_id - 1`（`{1, 11, 21, 31}`）へ変換して4テンソル名を解決する。ヘッダーで単独テンソル・`BF16`・`96`列・行数＝16 head素数和・`152 + rows * 192 == file_size` を厳密照合する。
2. **ローダー分離と24シャードのキャッシュ即時解放**: 4シャードを通常ローダー・起動先読みから完全除外し、残り24シャード（DFly/Vision除外後 `90.89〜91.76 GiB`）を `load_config.release_weight_page_cache = True` かつシャード読込完了ごとの `POSIX_FADV_DONTNEED` 付きでロードし、UMA上での「GPU重み＋Safetensorsページキャッシュ」二重常駐OOMを防止する。
3. **GIL解放C++ Readerと両端ページマージ先読み**:
   - Pythonの `mmap` スライスやループ復号はメジャーフォルト中にGILを保持するため禁止し、`Py_BEGIN_ALLOW_THREADS` でGILを完全解放するネイティブC++拡張（`hy4_ssd_reader.so`）で実装する。
   - オフセット `152` は16-byte境界ではない（`152 % 16 == 8`）ため、ARM64アラインメント安全な `memcpy` を用い、`madvise(MADV_WILLNEED)` はページ境界跨ぎ行（純正 `4.69%`、DS `6.64%`）を取りこぼさないよう `[row_addr // 4096 .. (row_addr + row_bytes - 1) // 4096]` の両端ページを含めて昇順マージ発行する。
4. **一時小表カーネル契約**:
   - 重複排除後のユニーク行数を `U` とするとき、Pinnedバッファ経由で `temp_table [U, 96]`（BF16）と置換済み `local_ids [T_sel, 16]`（`int32`, 無効head `-1`）のみをGPUへ非同期H2D転送する。
   - `U == 0` または `T_sel == 0` の場合はカーネルを起動せず即座に無更新で返す。
   - `lookup_norm` には `local.vocab_start/end` ではなく **`vocab_start = 0, vocab_end = U`** を明示渡しする。
   - Hot-Rowキャッシュを有効化する場合はPythonオブジェクト配列を禁止し、フラット固定長テンソル/C配列（複合64-bitタグ付き）で管理する。

---

## 4. vLLM（`8e641252` 系 ARM64）の変更箇所

| コンポーネント | 必要な変更と不変条件 |
|---|---|
| `EngramConfig` / 設定解決 | `ssd_mmap_offload` と初期 `engram_mode`・DS資産パスを追加。`cpu_offload`（全表pin＋UVA）およびDP共有と排他にする。 |
| `HYV4FlashVLForConditionalGeneration` / `is_unused_checkpoint_weight` / `DefaultModelLoader` | `language_model.` 接頭辞を考慮して4枚の `multi_head_embedding.embedding.weight` シャードを通常iterator・先読みから除外し、`release_weight_page_cache=True` を強制。 |
| `FlashEmbedding` / `FlashEngram` (`engram.py#L200, #L318`) | SSD方式では `embedding.weight` の `nn.Parameter` 登録と `loads_dummy_weights` 時の118 GiB確保を抑止。一方 `profile_run`（`attn_metadata is None` で全hash `-1`）時は実SSD I/Oを行わず、`max_num_batched_tokens` 分の一時表・DS射影ワークスペースのみ確保してKVキャッシュ過剰配分OOMを防ぐ。 |
| `verify_loaded_parts` / `weight_loading_session` (`model.py#L207, #L300`) | 4シャードのSafetensorsヘッダー検証台帳と `lookup_table` 等の非表パラメータ完全ロードを両方監査する。 |
| **`HYV4FlashModelState(DeepseekV41ModelState)`（新設）** | `get_model_state_cls()` を差し替え、要求スロットごとに ①DS用8トークンUTF-8リングバッファ＋未完UTF-8末尾バイト、②D-2の論理位置/`char_step`（M-RoPE `[3,T]` の1D化・末尾padding除外）、③要求世代IDを管理し、`prepare_inputs` 経由で `forward` へ渡す。さらに `switch_engram_mode` RPCハンドラを実装する。 |
| `init_engram` / `HYV4FlashModel.forward` (`nvidia/model.py#L137-L183`) | `cpu_offload=False` でもSSDモード時は専用H2Dストリーム・イベントを初期化。Layer 0開始前にD2Hイベント経由でC++非同期readerへ発行し、Layer 1/11/21/31で `carry` 確定と `prepare_input` 境界を全モード同一に保った上で、選択位置のみ `lookup_norm(temp_table, None, local_ids, 0, U, ...)` とDS更新を適用する。 |

---

## 5. NemoSand監査パッチ接続仕様（Phase 2・Phase 3）

未修正 `8daeed4` の参照を廃止し、`NemoSand-8daeed4-audited.patch`＋`capture_fp16.diff` の修正仕様を基準とする。

1. **DS資産とメタデータ固定**:
   - テーブル本体: `/home/rna4219/llm/deepseek-v41-spark/models/unsloth/DeepSeek-V4.1-Flash-1214-engram-Q8_0.gguf_file`（offset `192`, `768,022,850`行, `272` bytes/row `Q8_0` 256次元）。
   - 補助資産: `/home/rna4219/llm/nemochonk-step2/engram_graft/assets/ds41_engram_meta.json`、`ds41_token_map.bin`、`ds41_blk1_engram_kv_f16.npy`、および監査修正済み教師活性 `/home/rna4219/llm/nemochonk-step2/engram_graft/verify-8daeed4.x8PzR9xh/early/ds41_teacher_{train,val}.bin` のSHA-256を `rsi-lock/v1` に記録する（`NemoSand` 側ディレクトリは読み取り専用参照のみとし一切書き換えない）。
2. **未完UTF-8保留ブリッジ**:
   - Hy4.1 BPEトークンの生バイト復元末尾がUTF-8コードポイント途中の場合（`nc_complete_utf8_end == false`）は `is_dead = True` としてDS参照・注入を保留し、次の完成トークンで再開する（`ID 4341` 置換トークン衝突の完全遮断）。`dead_current` 時は空リストを返しパディング行を引かない。
3. **Phase 2 アダプター学習と4ストリーム動的iHC整合**:
   - Hy4.1 の `embed_tokens` / `lm_head` と DS4.1 間の完全バイト一致共有語彙アンカーを抽出し、`engram_train_corpus.json`（94区間）・`engram_val_corpus.json`（15区間）上で Hy4.1 Layer 0〜1 の4ストリーム残差 `h_pre [T, 4, 3072]` とブロック更新を `FP32/BF16`（旧FP16ビットOR変換禁止）で抽出する。
   - 各ストリームのRMS分布と動的iHC混合係数を診断した上で、`5120→3072` 射影・4ストリームマスク・`M4-Sparse` ゲート（`max(0, sigmoid(g) - τ)`）を学習する。値スケールは**訓練分割のみ**で決定する。
   - **ゲート参照残差の統一**: `B, C, D-1, D-2` すべてにおいて、DSゲートが参照するQuery残差は **Layer 1 純正Engram更新前の `h_pre`** に固定する。

---

## 6. 段階別受け入れゲート（事前登録品質ゲート準拠）

| 段階 | 検証内容 | 次段階への通過条件（Fail-Closed） |
|---|---|---|
| `0` 環境・契約凍結 | `vllm-openai:nightly` ARM64 SM121演算確認、`rsi-lock/v1`・`evaluation-policy/v1`・`campaign/v1` の `rasi` CLI検証、メンテナンス停止後 `MemAvailable >= 112 GiB` | `rasi policy-check` 等が `exit 0`（L5 `allow`）。全量BF16展開なし、単層SM121 Sparse MLA/SWA/NVFP4 MoE通過 |
| `1` 純正表とC++演算 | 4表の先頭・末尾・4KiBページ跨ぎ行（row 20/21）・重複・全無効（`U=0`）・不正ヘッダー。小参照表との `lookup_norm` / `gated_update` 比較 | 有効行バイトと出力が完全一致。`U=0` および非選択マスク位置で `value_proj.bias` 漏れ `0.0` |
| `2` Phase 1 (`A0`・`A`) | 24シャード `release_weight_page_cache` ロード、短文〜32K、`A0`（純正オフ）と `A`（純正SSD）の速度・メモリ・監査済みベンチマーク実測 | 全表常駐/pinなし。Swap増分 `<= 512 MiB`、OOMなし。`A` vs `A0` および対 NemoSand 比較スコア確定 |
| `3` Phase 2 (iHC診断・DS学習) | 4ストリームRMS診断、未完UTF-8保留検証、Hy4向けアダプター学習・オフライン選択比監査、CAS格納 | 未完UTF-8での `ID 4341` 衝突 `0` 件。未見検証群で正の選択比を確認（不成立なら `NO_CANDIDATE` で終了） |
| `4` `C` と `D-1` 等価性 | Step 4a: 同期・教師強制での層1残差・最終logits比較／Step 4b: 非同期重畳での取得時刻区間ログと生成一致率照合 | Step 4aで `C(α_DS=0) == A` かつ `C == D-1`（BF16丸め内一致）、D-1で `Hy4[L1]` と `DS[L1]` 取得区間が非重複 |
| `5` `D-2` 位相・境界 | 奇数長/偶数長、BOS有無、日本語多バイト分割、分割prefill幅変更、1トークンdecode | 非pad長 `L` と言語文字完了ステップ `C_len` に対し選択試行数が `⌈C_len/2⌉` / `⌊C_len/2⌋` と一致し、分割幅に依存せず出力完全一致 |
| `6` 切替と常駐復帰 | 全モード連続切替後に `A` へ復帰。終了後に `nemosand.service` 自動復帰・HTTP 200確認 | 初回 `A` と復帰後 `A` が完全一致。`:18085` が単一PIDで `HTTP 200` 復帰完了 |

---

## 7. 比較測定プロトコル・統計評価・中止条件

1. **キャリーオーバー均衡Williams設計とコールド/ウォーム分離**:
   - 巡回ラテン方格（`C→D-1` 偏り）を廃止し、`C→D-1` と `D-1→C` が同数現れる均衡順（Williams Design）を採用する。
   - **コールドNVMe性能測定**: 各試行開始前に対象表FDのみへ `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` を発行し、`mincore()` 常駐ページ `0` と `/proc/self/io` `read_bytes` 増分を実測する。
   - **ウォームキャッシュ性能測定**: 同一固定トークン列の再訪時を分離集計する。
2. **監査済み共通ベンチマークと統計判定（週末切替判定基準）**:
   - NemoSand 全層追試（`AAII-128` 思考予算2,048＋強制回答指示、`Omniscience-100` 直答64トークン、監査修正済み `selective_eval.py` 採点器、32問重複合算禁止）と同一問題ID・同一採点器SHA-256で評価する。
   - 主検定は同一 `task_id` 対応の **両側正確McNemar検定＋事前登録比較族に対するHolm-Bonferroni補正（`α = 0.05`）**、および教師強制NLLの対応比較とする。
   - **対照群の必須化**: `B, C, D-2` それぞれに同一重み・同一 `τ, α` のモード別 `SHUFFLED_HASH`（seed `1337`）および `α_DS = 0` 一致確認を設け、さらにオフラインで「ゲート発火マスク固定・値ベクトル循環シフト」対照を併記して「注入エネルギー/思考長変化」と「記憶内容」を分離する。
   - **週末切替（NemoSand → Hy4.1）推奨基準**: DGX Spark 単機でメモリ安定稼働（下記中止条件非抵触）を満たし、`AAII-128`（NemoSand V0.1基準 `71/128 [55.47%]`, Base `60/128`, `20.63 tok/s`）および `Omniscience-100`（同 `16/100 [16.0%]`, Base `13/100`）に対して正答率・総所要時間・decode `tok/s` で優位または実用上明確な上積みを示すモード（`A` 単体または `C` 等）のみを切替候補として推奨する。
3. **必須記録項目**:
   - 再現条件（モード、実行順、コールド/ウォーム、モデル/アダプター/採点器SHA-256、分割幅）、速度（切替時間、TTFT、prefill/decode `tok/s`、**総wall-clock秒**、p50/p95 TBT）、I/O（選択位置数、有効検索数、未完UTF-8保留数、ユニーク行数 `U`、キャッシュ命中率、`/proc/self/io` 実読出バイト、major fault、`Hy4[L1]`/`DS[L1]` 開始・終了時刻）、メモリ（`MemAvailable` 最小値、RSS/PSS、GPU確保ピーク、Swap増分）、品質（正解率、厳格/意味的棄権率、NLL、**平均生成長・思考長・上限強制移行数・基準との初回分岐位置**、McNemar勝敗とHolm補正p値）。
4. **数値中止条件（Fail-Closed）**:
   - 試験開始時比で **`Swap` 使用量増分 `> 512 MiB`**、または **`MemAvailable < 4.0 GiB` が連続10秒以上継続**、OOM発生、非選択枝の誤参照、`C(α_DS=0) != A` の不一致が検出された場合は当該試験を即時中止し、原因切り分け前に次段階へ進まない。
