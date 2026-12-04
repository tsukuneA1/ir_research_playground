"""クエリをブロックとする加法モデルから、手法間のTukey HSD比較を計算する。"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.stats import studentized_range


@dataclass(frozen=True)
class TukeyComparison:
    """右側手法−左側手法の平均差と、全手法ペアを対象にした推論結果。"""

    left: str
    right: str
    difference: float
    q_statistic: float | None
    p_value: float
    ci_low: float
    ci_high: float
    reject: bool


@dataclass(frozen=True)
class BlockedTukeyResult:
    """クエリ数、誤差分散と自由度、手法平均、全ペアの同時信頼区間。"""

    query_count: int
    method_count: int
    alpha: float
    residual_df: int
    mse: float
    critical_q: float
    means: dict[str, float]
    comparisons: list[TukeyComparison]


def blocked_tukey(
    scores: Mapping[str, Mapping[str, float]], *, alpha: float = 0.05
) -> BlockedTukeyResult:
    """同じ全クエリを評価した手法群を、クエリ効果を除いた誤差で比較する。

    scoresは手法名→クエリID→指標値。各手法で同じクエリID集合を持ち、
    手法・クエリは各2個以上、値は有限とする。欠測のあるクエリを黙って除かない。
    入力順の手法ペアについて、右側手法−左側手法の差を返す。

    加法モデル y_ij = 全体平均 + クエリ効果_i + 手法効果_j + 誤差_ij を使う。
    nクエリ・m手法の残差自由度は(n-1)(m-1)。二重に中心化した残差平方和から
    MSEを計算し、q=|平均差|/sqrt(MSE/n)のstudentized range分布を使う。
    同時信頼区間は平均差 ± q_(1-alpha; m, df) * sqrt(MSE/n)。

    通常のブロックモデルの誤差仮定のもとで、同じ呼び出し内の全手法ペアを
    比較する。別データセットや別指標まで含む多重比較補正は行わない。
    2手法の場合、p値・区間は対応のある両側t検定と一致する。
    MSE=0では分布の極限として差0ならp=1、それ以外はp=0とし、区間幅は0、
    q_statisticはNoneにする。実行結果のmseからこの退化を識別できる。
    """
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alphaは0より大きく1より小さい有限値にしてください")
    labels = list(scores)
    if len(labels) < 2:
        raise ValueError("2手法以上のクエリ別スコアが必要です")
    qids = sorted(scores[labels[0]])
    if len(qids) < 2:
        raise ValueError("2クエリ以上のスコアが必要です")
    if any(set(scores[label]) != set(qids) for label in labels):
        raise ValueError("全手法でクエリID集合を一致させてください")
    matrix = np.array(
        [[scores[label][qid] for label in labels] for qid in qids], dtype=np.float64
    )
    if not np.isfinite(matrix).all():
        raise ValueError("指標値はすべて有限値にしてください")
    n, m = matrix.shape
    means = matrix.mean(axis=0)
    centered = matrix - matrix.mean(axis=1, keepdims=True)
    residuals = centered - centered.mean(axis=0, keepdims=True)
    df = (n - 1) * (m - 1)
    mse = float(np.square(residuals).sum() / df)
    scale = math.sqrt(mse / n)
    critical = float(studentized_range.ppf(1 - alpha, m, df))
    half_width = critical * scale
    pairs = []
    for i, j in combinations(range(m), 2):
        difference = float(means[j] - means[i])
        if scale == 0:
            q_value = None
            p_value = 1.0 if difference == 0 else 0.0
        else:
            q_value = abs(difference) / scale
            p_value = float(studentized_range.sf(q_value, m, df))
        pairs.append(
            TukeyComparison(
                left=labels[i],
                right=labels[j],
                difference=difference,
                q_statistic=q_value,
                p_value=p_value,
                ci_low=difference - half_width,
                ci_high=difference + half_width,
                reject=p_value < alpha,
            )
        )
    return BlockedTukeyResult(
        query_count=n,
        method_count=m,
        alpha=alpha,
        residual_df=df,
        mse=mse,
        critical_q=critical,
        means=dict(zip(labels, map(float, means), strict=True)),
        comparisons=pairs,
    )
