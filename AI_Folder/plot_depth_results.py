"""
plot_depth_results.py

層の数を変えて、BPとPCを比べた結果(深さごとのフォルダ)から、折れ線グラフと表を作る。

  左: 層の数(横軸)とテスト精度(縦軸)。線は平均、薄い点は各シード。
  右: 層の数(横軸)と、総学習時間(縦軸、対数)。

使い方:
    python plot_depth_results.py --dirs depth_d2 depth_d4 depth_d6 --depths 2 4 6 --out-dir depth_all
(--depths は、各フォルダの「隠れ層の数」。--dirs と同じ順・同じ数で指定する)
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LABELS = {"bp": "BP (Adam)", "pc": "PC"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", nargs="+", required=True)
    p.add_argument("--depths", type=int, nargs="+", required=True)
    p.add_argument("--labels", nargs="+", default=None,
                   help="各フォルダの凡例名(--dirs と同じ数)。省略時は method から決める")
    p.add_argument("--out-dir", default="depth_all")
    args = p.parse_args()
    if len(args.dirs) != len(args.depths):
        raise SystemExit("--dirs と --depths の数を同じにしてください。")
    if args.labels is not None and len(args.labels) != len(args.dirs):
        raise SystemExit("--labels の数は、--dirs の数と同じにしてください。")
    os.makedirs(args.out_dir, exist_ok=True)

    frames = []
    for i, (d, depth) in enumerate(zip(args.dirs, args.depths)):
        r = pd.read_csv(os.path.join(d, "results.csv"))
        r["depth"] = depth
        r["label"] = args.labels[i] if args.labels else r["method"].map(lambda m: LABELS.get(m, m))
        frames.append(r)
    df = pd.concat(frames, ignore_index=True)

    stat = df.groupby(["label", "depth"], sort=False).agg(
        seeds=("seed", "count"), params=("params", "first"),
        test_acc_mean=("test_acc", "mean"), test_acc_std=("test_acc", "std"),
        test_acc_min=("test_acc", "min"), time_sec=("train_time_sec", "mean"),
        ms_per_update=("ms_per_update", "mean")).reset_index()
    stat["test_acc_std"] = stat["test_acc_std"].fillna(0.0)
    stat.to_csv(os.path.join(args.out_dir, "depth_table.csv"), index=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))
    for label, g in stat.groupby("label", sort=False):
        line = a1.errorbar(g["depth"], g["test_acc_mean"], yerr=g["test_acc_std"],
                           marker="o", capsize=3, label=label)
        pts = df[df["label"] == label]
        a1.scatter(pts["depth"], pts["test_acc"], s=14, alpha=0.35, color=line[0].get_color())
        a2.plot(g["depth"], g["time_sec"], marker="o", label=label)
    base = df["base_acc"].mean()
    a1.axhline(base, linestyle=":", color="gray", label="stone-count baseline")
    a1.set_xticks(sorted(df["depth"].unique()))
    a1.set_xlabel("Number of hidden layers")
    a1.set_ylabel("Test accuracy (win/loss)")
    a1.set_title("Accuracy vs. depth (dots: each seed)")
    a1.grid(alpha=0.3)
    a1.legend()
    a2.set_xticks(sorted(df["depth"].unique()))
    a2.set_yscale("log")
    a2.set_xlabel("Number of hidden layers")
    a2.set_ylabel("Training time (sec, log scale)")
    a2.set_title("Training time vs. depth")
    a2.grid(alpha=0.3, which="both")
    a2.legend()
    fig.tight_layout()
    out = os.path.join(args.out_dir, "fig_depth.png")
    fig.savefig(out, dpi=150)
    print(stat.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n保存しました: {out}")


if __name__ == "__main__":
    main()
