"""
pick_best_lr.py

学習率の探索の結果(results.csv)から、方法ごとに、検証データでの的中率が最も高い学習率を選ぶ。
選ぶ基準は、テストではなく、検証データの的中率(テストを見て選ぶと、公平な評価にならないため)。

    python train_value.py --method bp --lr-list 0.5 0.2 0.1 0.05 0.02 0.01 --out-dir lrsearch
    python train_value.py --method pc --lr-list 0.5 0.2 0.1 0.05 0.02 0.01 --out-dir lrsearch
    python pick_best_lr.py --results-dir lrsearch
"""

import argparse
import os

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="lrsearch")
    args = p.parse_args()

    df = pd.read_csv(os.path.join(args.results_dir, "results.csv"))
    table = df.groupby(["method", "model", "lr"]).agg(
        val_acc=("val_acc_final", "mean"), val_acc_std=("val_acc_final", "std"),
        seeds=("seed", "count"), train_time_sec=("train_time_sec", "mean")).reset_index()
    table["val_acc_std"] = table["val_acc_std"].fillna(0.0)

    for (method, model), g in table.groupby(["method", "model"]):
        g = g.sort_values("lr")
        best = g.loc[g["val_acc"].idxmax()]
        print(f"\n=== {method}/{model} ===")
        print(g.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"→ 検証的中率が最大の学習率: {best['lr']:g} (検証的中率 {best['val_acc']:.4f})")
        if best["lr"] in (g["lr"].min(), g["lr"].max()):
            print("  注意: 探索した範囲の端が最良でした。さらに外側の値も試してください。")
        if best["seeds"] < 2:
            print("  注意: シードが1つだけなので、学習率の差がノイズの範囲かもしれません。")


if __name__ == "__main__":
    main()
