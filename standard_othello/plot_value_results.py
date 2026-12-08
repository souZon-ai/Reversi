"""

---盤面から勝敗予想AIの結果をプロットするファイル。
---先にtrain_value.pyを走らせる


plot_value_results.py

train_value.py が保存した結果(value_results/)から、比較用のグラフと表を作る。

  グラフ1: 学習時間(横軸)と検証精度(縦軸)。学習方法ごとに、乱数シード間の平均と標準偏差の帯。
           学習に使うゲーム数が最大の実験の曲線を使う。
  グラフ2: 学習に使ったゲーム数(横軸、対数)とテスト精度(縦軸)。データ量が少ないとき、
           どちらの方法が強いかを見る。石数による基準の精度も、点線で示す。
  表     : 学習方法ごとの、パラメータ数、1回の更新にかかる時間、GPUのピークメモリ、
           総学習時間、テスト精度(平均±標準偏差)。

使い方:
    python plot_value_results.py
    python plot_value_results.py --results-dir value_results
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")  # 画面を開かず、ファイルに保存する
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter
import numpy as np
import pandas as pd


def label_of(method, model):
    return f"{method}/{model}"


def mean_curve(runs):
    """複数のシードの曲線を、共通の時間軸に補間して、平均と標準偏差を返す。"""
    t_end = min(r["train_time_sec"].max() for r in runs)
    if t_end <= 0:
        return None
    grid = np.linspace(0, t_end, 100)
    ys = np.stack([np.interp(grid, r["train_time_sec"], r["val_acc"]) for r in runs])
    return grid, ys.mean(axis=0), ys.std(axis=0)


def plot_time_vs_accuracy(curves, out_path):
    max_games = curves["train_games"].max()
    sub = curves[curves["train_games"] == max_games]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (method, model), g in sub.groupby(["method", "model"]):
        runs = [r.sort_values("updates") for _, r in g.groupby("seed")]
        mc = mean_curve(runs)
        if mc is None:
            continue
        grid, mean, std = mc
        ax.plot(grid, mean, label=f"{label_of(method, model)} (n={len(runs)} seeds)")
        ax.fill_between(grid, mean - std, mean + std, alpha=0.2)
    ax.set_xlabel("Training time (sec, evaluation time excluded)")
    ax.set_ylabel("Validation accuracy (win/loss)")
    ax.set_title(f"Accuracy vs. training time (training games: {max_games})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_data_vs_accuracy(results, out_path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (method, model), g in results.groupby(["method", "model"]):
        stat = g.groupby("train_games")["test_acc"].agg(["mean", "std", "count"]).reset_index()
        stat["std"] = stat["std"].fillna(0.0)
        ax.errorbar(stat["train_games"], stat["mean"], yerr=stat["std"], marker="o",
                    capsize=3, label=label_of(method, model))
    base = results.groupby("train_games")["base_acc"].mean()
    ax.plot(base.index, base.values, linestyle=":", color="gray", label="stone-count baseline")
    ax.set_xscale("log")
    games = sorted(results["train_games"].unique())
    ax.set_xticks(games)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Number of training games (log scale)")
    ax.set_ylabel("Test accuracy (win/loss)")
    ax.set_title("Accuracy vs. amount of training data")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_resource_table(results):
    max_games = results["train_games"].max()
    sub = results[results["train_games"] == max_games]
    rows = []
    for (method, model), g in sub.groupby(["method", "model"]):
        peak = pd.to_numeric(g["peak_mem_mb"], errors="coerce")
        rows.append({
            "method/model": label_of(method, model),
            "train_games": int(max_games),
            "seeds": len(g),
            "params": int(g["params"].iloc[0]),
            "ms_per_update": g["ms_per_update"].mean(),
            "train_time_sec": g["train_time_sec"].mean(),
            "peak_gpu_mem_mb": peak.mean() if peak.notna().any() else float("nan"),
            "test_acc_mean": g["test_acc"].mean(),
            "test_acc_std": g["test_acc"].std(ddof=1) if len(g) > 1 else 0.0,
        })
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="value_results")
    args = p.parse_args()

    results = pd.read_csv(os.path.join(args.results_dir, "results.csv"))
    files = glob.glob(os.path.join(args.results_dir, "curves", "*.csv"))
    curves = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    fig1 = os.path.join(args.results_dir, "fig1_time_vs_accuracy.png")
    fig2 = os.path.join(args.results_dir, "fig2_data_vs_accuracy.png")
    table_path = os.path.join(args.results_dir, "resource_table.csv")

    plot_time_vs_accuracy(curves, fig1)
    plot_data_vs_accuracy(results, fig2)
    table = make_resource_table(results)
    table.to_csv(table_path, index=False)

    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n保存しました:\n  {fig1}\n  {fig2}\n  {table_path}")


if __name__ == "__main__":
    main()
