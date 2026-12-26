# AAII-128 の厳格採点を再検証

説明のあとに最終行で選択肢を1文字だけ答える形式は、英語と日本語の両方で出題時の指示に合っています。旧版の厳格採点では、この文字を取りこぼしたり、説明中の括弧付き候補を拾ったりする場合がありました。修正版は有効な選択肢を最終行から読み取り、強制終了後の先頭回答と明示的な回答指定を優先します。主採点、NLL、論文と公開時の集計はそのまま残しました。

[条件別集計](summary.csv) · [問題別の正誤と判定根拠](items.csv) · [再採点コード](../../scripts/rescore_aaii.py)

| Phase 3 | Phase 4 での再利用 | 主採点 | 旧厳格 | 修正後 | 増減 |
|---|---|---:|---:|---:|---:|
| A0 記憶なし | A0 | 66 | 51 | 67 | +16 |
| A 純正4層 | A4 | 73 | 47 | 72 | +25 |
| B 移植1層 | B1 | 65 | 46 | 65 | +19 |
| B_SHUF | B1_SHUF | 66 | 50 | 67 | +17 |
| C 同時 | — | 65 | 47 | 68 | +21 |
| C_SHUF | — | 70 | 48 | 68 | +20 |
| D-2 交互 | — | 69 | 49 | 69 | +20 |
| D-2_SHUF | — | 62 | 40 | 62 | +22 |

各条件128問。純正4層と記憶なしの比較では、純正のみ正解が11問、記憶なしのみ正解が6問でした。両側の正確McNemar検定で未補正 p = 0.3323 です。事後の診断であり、正答率の改善を確証するものではありません。

## 照合方法と限界

- [元の生成記録](../../results/raw/) の8条件、計1,024件のトークン列をチェックサムで検証し、Hy4.1-Flashのトークナイザーで復号しました。モデルによる再生成はしていません。
- 正答キーは公開されていません。選択肢の抽出が変わった180件は、すべて修正後の文字と主採点器が同じ回答から抽出した文字が一致しました。選択式の正誤は正解文字との完全一致で決まるため、同じ回答の主採点の正誤を適用しました（`same_primary_choice`）。抽出が変わらない844件は元の厳格採点を維持しました（`unchanged`）。正答キーを使った独立再採点は未実施です。
- 160件が誤答から正答に変わりました。内訳はMMLU-ProX-JAが136件、GPQA-Diamondが24件です。残る20件のうち11件は誤答のまま、9件は正答のままでした。この9件は旧コードの再実行では候補を抽出できず、保存済みの旧正答判定と食い違いました。修正後の候補は主採点と一致しました。
- [Phase 4の公開記録](../phase4/tier1/generation_scores.jsonl) の再利用4条件は、元の問題IDのソート順と主・旧厳格採点の一致を512件確認しました。A1、B2_NATIVE、B2_ALIGNED、F1、F1_SHUFの計640件には生成トークンがなく、再採点から除外しました。異なる採点版を混ぜてA4とF1を比較できません。

## 再現手順

リポジトリのルートで [Hy4.1-flashのtokenizer.json](https://huggingface.co/tencent/Hy4.1-flash/resolve/main/tokenizer.json) を指定します。使用したファイルのSHA-256は再採点コードに記載しています。出力は標準出力のみです。`--score-only` は既存の正誤を集計するため、抽出器の変更を反映するには以下のコマンドを使います。

```bash
python -m pip install -e . tokenizers
python scripts/rescore_aaii.py --tokenizer "$HY4_REAL_MODEL_DIR/tokenizer.json"
python scripts/rescore_aaii.py --tokenizer "$HY4_REAL_MODEL_DIR/tokenizer.json" --items
```

元の実験環境に正答キーと生成ログが残っていれば、次のコマンドでPhase 4を直接再採点できます。`--raw` には `results/phase4/raw` も指定できます。`--answers` 指定時は全件を正答キーに照合します。

```bash
python scripts/rescore_aaii.py --tokenizer "$HY4_REAL_MODEL_DIR/tokenizer.json" \
  --raw reports/phase4/raw_predictions.jsonl \
  --answers "$HY4_BENCH_DATA_DIR/aaii_128.jsonl"
```
