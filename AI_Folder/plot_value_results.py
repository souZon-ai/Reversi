"""
plot_value_results.py

train_value.py が保存した結果から、比較用のグラフと表を作る。

  グラフ1: 学習時間(横軸)と検証精度(縦軸)。条件ごとに、乱数シード間の平均と標準偏差の帯。
           学習に使うゲーム数が最大の実験の曲線を使う。
  グラフ2: 学習に使ったゲーム数(横軸、対数)とテスト精度(縦軸)。線は平均、薄い点は各シード。
           (シードごとの点を出すのは、学習が不安定な条件を、平均と標準偏差だけで隠さないため)
  表     : 条件ごとの、パラメータ数、1回の更新の時間、GPUのピークメモリ、総学習時間、
           テスト精度(平均・標準偏差・最小)。さらに、ゲーム数ごとの詳細表も保存する。

使い方(1つのフォルダ):
    python plot_value_results.py --results-dir main
使い方(条件ごとにフォルダが分かれているとき。--labels は、凡例に出す名前):
    python plot_value_results.py --results-dir main_bp_adam main_bp_sgd main_pc ^
        --labels "BP (Adam)" "BP (SGD)" "PC (SGD-type)" --out-dir main_all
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
    for label, g in sub.groupby("label", sort=False):
        runs = [r.sort_values("updates") for _, r in g.groupby("seed")]
        mc = mean_curve(runs)
        if mc is None:
            continue
        grid, mean, std = mc
        ax.plot(grid, mean, label=f"{label} (n={len(runs)} seeds)")
        ax.fill_between(grid, mean - std, mean + std, alpha=0.2)
    ax.set_xscale("symlog", linthresh=10)  # 時間の桁が違う条件を、1枚に載せるため
    ax.set_xlabel("Training time (sec, evaluation time excluded; log-like scale)")
    ax.set_ylabel("Validation accuracy (win/loss)")
    ax.set_title(f"Accuracy vs. training time (training games: {max_games})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_data_vs_accuracy(results, out_path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, g in results.groupby("label", sort=False):
        stat = g.groupby("train_games")["test_acc"].agg(["mean", "std"]).reset_index()
        stat["std"] = stat["std"].fillna(0.0)
        line = ax.errorbar(stat["train_games"], stat["mean"], yerr=stat["std"], marker="o",
                           capsize=3, label=label)
        ax.scatter(g["train_games"], g["test_acc"], s=14, alpha=0.35,
                   color=line[0].get_color())
    base = results.groupby("train_games")["base_acc"].mean()
    ax.plot(base.index, base.values, linestyle=":", color="gray", label="stone-count baseline")
    ax.set_xscale("log")
    games = sorted(results["train_games"].unique())
    ax.set_xticks(games)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Number of training games (log scale)")
    ax.set_ylabel("Test accuracy (win/loss)")
    ax.set_title("Accuracy vs. amount of training data (dots: each seed)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_resource_table(results):
    max_games = results["train_games"].max()
    sub = results[results["train_games"] == max_games]
    rows = []
    for label, g in sub.groupby("label", sort=False):
        peak = pd.to_numeric(g["peak_mem_mb"], errors="coerce")
        rows.append({
            "condition": label,
            "train_games": int(max_games),
            "seeds": len(g),
            "params": int(g["params"].iloc[0]),
            "ms_per_update": g["ms_per_update"].mean(),
            "train_time_sec": g["train_time_sec"].mean(),
            "peak_gpu_mem_mb": peak.mean() if peak.notna().any() else float("nan"),
            "test_acc_mean": g["test_acc"].mean(),
            "test_acc_std": g["test_acc"].std(ddof=1) if len(g) > 1 else 0.0,
            "test_acc_min": g["test_acc"].min(),
        })
    return pd.DataFrame(rows)


def make_detail_table(results):
    d = results.groupby(["label", "train_games"], sort=False)["test_acc"].agg(
        ["mean", "std", "min", "max", "count"]).reset_index()
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", nargs="+", default=["value_results"],
                   help="結果のフォルダ。複数指定すると、重ねて比べる")
    p.add_argument("--labels", nargs="+", default=None,
                   help="各フォルダの凡例名(--results-dir と同じ数)。省略時は method/model")
    p.add_argument("--out-dir", default=None, help="グラフと表の保存先(省略時は最初のフォルダ)")
    args = p.parse_args()

    dirs = args.results_dir
    if args.labels is not None and len(args.labels) != len(dirs):
        raise SystemExit("--labels の数は、--results-dir の数と同じにしてください。")
    out_dir = args.out_dir or dirs[0]
    os.makedirs(out_dir, exist_ok=True)

    res_list, cur_list = [], []
    for i, d in enumerate(dirs):
        r = pd.read_csv(os.path.join(d, "results.csv"))
        files = glob.glob(os.path.join(d, "curves", "*.csv"))
        c = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        if args.labels is not None:
            r["label"] = args.labels[i]
            c["label"] = args.labels[i]
        else:
            r["label"] = r["method"] + "/" + r["model"]
            c["label"] = c["method"] + "/" + c["model"]
        res_list.append(r)
        cur_list.append(c)
    results = pd.concat(res_list, ignore_index=True)
    curves = pd.concat(cur_list, ignore_index=True)

    fig1 = os.path.join(out_dir, "fig1_time_vs_accuracy.png")
    fig2 = os.path.join(out_dir, "fig2_data_vs_accuracy.png")
    table_path = os.path.join(out_dir, "resource_table.csv")
    detail_path = os.path.join(out_dir, "accuracy_by_games.csv")

    plot_time_vs_accuracy(curves, fig1)
    plot_data_vs_accuracy(results, fig2)
    table = make_resource_table(results)
    table.to_csv(table_path, index=False)
    detail = make_detail_table(results)
    detail.to_csv(detail_path, index=False)

    fmt = lambda v: f"{v:.3f}"
    print(table.to_string(index=False, float_format=fmt))
    print("\nゲーム数ごとのテスト精度:")
    print(detail.to_string(index=False, float_format=fmt))
    print(f"\n保存しました:\n  {fig1}\n  {fig2}\n  {table_path}\n  {detail_path}")


if __name__ == "__main__":
    main()
