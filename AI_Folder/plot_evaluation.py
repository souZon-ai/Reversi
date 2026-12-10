"""

結果としては、貪欲法、ランダムに打つ相手に対しては高い勝率を得られたが、重み表を用いた相手(Hickendorff et al., 2010)とは互角の強さ


plot_evaluation.py

evaluate_agent.py が出力した evaluation_results.csv から、
「相手ごとの勝率(95%信頼区間つき)」の棒グラフを作る。

  横軸: 対戦相手(random / greedy / positional)
  棒  : エージェント(参考のランダム、best.pt、latest.pt など)
  縦軸: 勝率(エラーバーはウィルソン法の95%信頼区間)
  点線: 勝率0.5(五分)

使い方:
    python plot_evaluation.py
    python plot_evaluation.py --csv evaluation_results.csv --out evaluation_bars.png
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")  # 画面を開かず、ファイルに保存する
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OPPONENT_ORDER = ["random", "greedy", "positional"]


def short_name(agent):
    """表示用の短い名前。パスなら、ファイル名だけにする。"""
    if agent.startswith("random_agent"):
        return "random agent (reference)"
    return os.path.basename(agent)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="evaluation_results.csv")
    p.add_argument("--out", default="evaluation_bars.png")
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    df["label"] = df["agent"].map(short_name)
    opponents = [o for o in OPPONENT_ORDER if o in set(df["opponent"])]
    agents = list(dict.fromkeys(df["label"]))  # CSVに出てきた順
    games = int(df["games"].iloc[0])

    fig, ax = plt.subplots(figsize=(8, 4.8))
    width = 0.8 / len(agents)
    x = np.arange(len(opponents))
    for i, name in enumerate(agents):
        sub = df[df["label"] == name].set_index("opponent").loc[opponents]
        win = sub["win_rate"].values
        err = np.vstack([win - sub["ci_low"].values, sub["ci_high"].values - win])
        xs = x + (i - (len(agents) - 1) / 2) * width
        ax.bar(xs, win, width, yerr=err, capsize=3, label=name)
        for xi, w in zip(xs, win):
            ax.text(xi, 0.02, f"{w:.2f}", ha="center", va="bottom", fontsize=8, color="white")
    ax.axhline(0.5, color="black", linestyle=":", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(opponents)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Opponent")
    ax.set_ylabel("Win rate (95% CI)")
    ax.set_title(f"Win rate against each opponent ({games} games each, colors alternated)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"保存しました: {args.out}")


if __name__ == "__main__":
    main()
