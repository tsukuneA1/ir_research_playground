# BEIRとMS MARCOにおけるBM25とSPLADE QEの固定設定比較

BEIRのSciFact・FiQA・ArguAna・Quora・NFCorpusと、補助評価のMS MARCO devで、
BM25とSPLADE-v3によるクエリ拡張を比較した。全データセットにk=5・λ=1を共通適用し、DFフィルタは使っていない。

平均nDCG@10は6データセット中5つで上がり、ArguAnaでは小さく下がった。
QuoraとMS MARCOでは平均差の95%区間が0より上にあり、ほかの4データセットでは0をまたいだ。

2026-11-30に[クエリをブロックとしたTukey HSDによる追加比較](2026-11-30-tukey-ndcg10.md)を行い、同じ2データセットで5%水準の有意差を確認した。以下のbootstrap区間は元の分析として残す。Tukeyの比較familyと同時信頼区間はリンク先に記載した。

その後の[RM3を加えた固定設定比較](2026-11-30-rm3-fixed-settings.md)には、3手法で再計算したTukey結果を記載した。3手法を比較対象にすると、SPLADE QE対BM25で有意差を検出したのはMS MARCOであり、Quoraは有意差なしとなる。

## nDCGの比較

| データセット | 評価クエリ | BM25 | SPLADE QE | 差 | 相対変化 | 改善 同点 悪化 | 平均差95%区間 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| SciFact | 300 | 0.682575 | 0.686105 | +0.003530 | +0.52% | 17 / 269 / 14 | [-0.005029, +0.012446] |
| FiQA | 648 | 0.253635 | 0.256338 | +0.002703 | +1.07% | 81 / 496 / 71 | [-0.002386, +0.008302] |
| ArguAna | 1,406 | 0.481806 | 0.480564 | -0.001242 | -0.26% | 29 / 1352 / 25 | [-0.002769, +0.000105] |
| Quora | 10,000 | 0.808077 | 0.811434 | +0.003357 | +0.42% | 390 / 9237 / 373 | [+0.002203, +0.004555] |
| NFCorpus | 323 | 0.322180 | 0.325397 | +0.003216 | +1.00% | 66 / 195 / 62 | [-0.002190, +0.008599] |
| MS MARCO dev | 6,980 | 0.227776 | 0.233810 | +0.006034 | +2.65% | 662 / 5751 / 567 | [+0.003540, +0.008557] |

指標はnDCG@10。95%区間はクエリごとの差を10,000回再標本化したpaired bootstrapのpercentile区間（seed=20261127）。
データセットごとに算出し、多重比較の補正はしていない。

## 全指標

| データセット | 手法 | nDCG@10 | Recall@100 | Recall@1000 | MRR@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| SciFact | BM25 | 0.682575 | 0.928222 | 0.976667 | 0.646425 |
| SciFact | SPLADE QE | 0.686105 | 0.928667 | 0.980000 | 0.651819 |
| FiQA | BM25 | 0.253635 | 0.548857 | 0.759083 | 0.308873 |
| FiQA | SPLADE QE | 0.256338 | 0.558748 | 0.768179 | 0.310006 |
| ArguAna | BM25 | 0.481806 | 0.958748 | 0.991465 | 0.394569 |
| ArguAna | SPLADE QE | 0.480564 | 0.959459 | 0.991465 | 0.393234 |
| Quora | BM25 | 0.808077 | 0.977108 | 0.995844 | 0.802160 |
| Quora | SPLADE QE | 0.811434 | 0.978880 | 0.996270 | 0.804639 |
| NFCorpus | BM25 | 0.322180 | 0.246037 | 0.371816 | 0.520575 |
| NFCorpus | SPLADE QE | 0.325397 | 0.269494 | 0.472357 | 0.531794 |
| MS MARCO dev | BM25 | 0.227776 | 0.662190 | 0.854776 | 0.182314 |
| MS MARCO dev | SPLADE QE | 0.233810 | 0.681638 | 0.872147 | 0.186705 |

Recallはqrels上の既知正例を分母にする。未判定文書を含む全関連文書への再現率ではない。
各指標はクエリごとに算出して算術平均した。データセット間のクエリ数が異なるため、全クエリを一括した平均は出していない。

## 入力と実行時間

| データセット | 文書数 | 入力切り詰め | 最大入力トークン | 追加語なし | BM25秒 | QE秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SciFact | 5,183 | 0 / 300 | 64 | 0 | 20.3 | 28.0 |
| FiQA | 57,600 | 0 / 648 | 35 | 0 | 25.7 | 70.2 |
| ArguAna | 8,674 | 513 / 1406 | 1087 | 0 | 173.7 | 1672.8 |
| Quora | 522,931 | 0 / 10000 | 56 | 0 | 555.2 | 1655.2 |
| NFCorpus | 3,633 | 0 / 323 | 28 | 0 | 5.4 | 23.8 |
| MS MARCO dev | 8,841,823 | 0 / 6980 | 44 | 0 | 608.3 | 1497.9 |

SPLADEの入力上限は特殊トークン込み256。BM25の元クエリには全文を使い、SPLADEでの追加語生成だけを入力上限で切り詰める。
実行時間は各runnerの計測値であり、索引取得・展開・指標集計は含まない。
推論キャッシュの再利用はSciFactで300/300件、MS MARCOで3/6,980件、今回追加した4データセットでは0件。時間の条件は一律ではない。

## 共通条件と再実行

BM25はk1=1.2・b=0.75、Porter stemmingとLuceneの既定stopwordsを使い、全コーパスから上位1,000文書を取得した。
モデルは`naver/splade-v3`、revision=`fdfeceb91d7b9de7985b38addd3ba9f53a59a355`、CPU float32・2スレッド。
[モデルカード](https://huggingface.co/naver/splade-v3)ではMS MARCOによる学習が記載されている。
BEIRでは[公式評価の既定](https://github.com/beir-cellar/beir/blob/main/beir/retrieval/evaluation.py)と同様にクエリIDと同一の文書IDを除外する。MS MARCOでは別ID体系として同一数値も残す。

SPLADE候補の特殊トークン・継続部分語・元クエリの索引語・索引にない語を除き、同じstemは最大重みで集約した。
上位5索引語を選択して重み合計を1にし、元BM25スコアにλ倍の追加語スコアを足す。重み付きORクエリで再検索する。
対象データセットの関連度ラベルによるk・λの調整は行っていない。SciFactとMS MARCOは以前の同一設定のrunを再利用した。

`project_research/splade_query_expansion`で、DATASETを対象名に置き換えて実行する。

```bash
uv run python run_bm25.py --dataset DATASET
uv run python run_splade_qe.py --dataset DATASET --k 5 --lambda 1
uv run python run_evaluation.py --run results/DATASET/bm25.run
uv run python run_evaluation.py --run results/DATASET/splade-splade-k5-lambda1.run
```

今回の大きなrunの評価には、既存の指標関数を使うローカルの省メモリ評価スクリプトを使用した。
`results/msmarco/analysis/evaluate_streaming.py`で順位・重複・有限スコア・検索件数・SHA-256を検証しながらクエリ単位で集計した。
全6データセットでBM25とQEのクエリ集合・qrels・索引・BM25設定の一致を確認し、全runのSHA-256と評価結果を再照合した。
集計JSONは`results/all-datasets/comparison-k5-lambda1.json`、再集計スクリプトは`results/all-datasets/summarize.py`、
残り4データセットの逐次実行と実行履歴は`results/all-datasets/run_remaining.py`・`execution.jsonl`に保存した。
