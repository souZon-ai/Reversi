"""
value_metrics.py

価値予測(局面 → 勝敗)の評価指標とデータの読み込み。NumPyだけで動く(PyTorch不要)。
BPとPCなど、どの学習方法でも同じ物差しで測るためのもの。

  予測値: [-1, 1] の実数(+1に近い=勝てそう、-1に近い=負けそう)
  正解  : +1(勝ち) / 0(引き分け) / -1(負け)

  mse      : 全局面での二乗誤差の平均(引き分けも含む)
  acc      : 勝敗の的中率。引き分けの局面は除く。予測が0以上なら「勝ち」と予測する。
  acc_ply_*: 手数ごとの的中率。序盤は結果が運に左右されるので、低くなるのが普通。
  base_*   : 「石数が多いほうが勝つ」と予測した場合の的中率(基準)
"""

import math

import numpy as np

# 手数の区切り(何手目の局面か)。generate_value_data.py の基準値と同じ区切り
PLY_BINS = [(0, 15), (15, 30), (30, 45), (45, 60)]


def load_dataset(path):
    """generate_value_data.py が保存した .npz を、辞書として読み込む。"""
    d = np.load(path)
    return {k: d[k] for k in d.files if k != "meta"}


def subset_by_games(x, y, ply, game, num_games, seed):
    """
    学習データのうち、ランダムに選んだ num_games 個のゲームの局面だけを取り出す。
    局面単位ではなくゲーム単位で選ぶ(同じ対局の局面は似ているため)。
    num_games が None、またはゲーム総数以上なら、全部を返す。
    同じ seed なら、BPとPCで同じゲームが選ばれる。
    """
    ids = np.unique(game)
    if num_games is None or num_games >= len(ids):
        return x, y, ply, game
    rng = np.random.default_rng(seed)
    chosen = rng.choice(ids, size=num_games, replace=False)
    mask = np.isin(game, chosen)
    return x[mask], y[mask], ply[mask], game[mask]


def wilson_interval(k, n, z=1.96):
    """的中率の信頼区間(ウィルソン法)。95%なら z=1.96。"""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def _sign_correct(pred, y):
    """引き分けを除いた局面での、(的中数, 局面数)を返す。"""
    mask = y != 0
    n = int(mask.sum())
    if n == 0:
        return 0, 0
    pred_sign = np.where(pred[mask] >= 0, 1, -1)
    return int((pred_sign == y[mask]).sum()), n


def evaluate_predictions(pred, y, ply):
    """予測値 pred(実数)と正解 y から、各種の指標を辞書で返す。"""
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    y = np.asarray(y)
    k, n = _sign_correct(pred, y)
    lo, hi = wilson_interval(k, n)
    result = {
        "mse": float(np.mean((pred - y.astype(np.float64)) ** 2)),
        "acc": k / n if n else float("nan"),
        "n_nondraw": n,
        "acc_ci_low": lo,
        "acc_ci_high": hi,
    }
    for lo_p, hi_p in PLY_BINS:
        m = (ply >= lo_p) & (ply < hi_p)
        kk, nn = _sign_correct(pred[m], y[m])
        result[f"acc_ply_{lo_p}_{hi_p}"] = kk / nn if nn else float("nan")
    return result


def stone_count_scores(x):
    """基準となる予測値: 自分の石数 - 相手の石数(0以上なら勝ちと予測)。"""
    mine = x[:, 0].sum(axis=(1, 2))
    opp = x[:, 1].sum(axis=(1, 2))
    return (mine - opp).astype(np.float64)
