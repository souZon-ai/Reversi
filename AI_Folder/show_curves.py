"""
show_curves.py  学習曲線(更新数ごとの検証精度)を、シードを並べて表示する。

    python show_curves.py long_pc pc mlp 4000
引数: フォルダ  方法(bp/pc)  モデル  ゲーム数
"""
import sys
import pandas as pd

d, method, model, games = sys.argv[1:5]
cols = {}
for s in range(10):
    path = f"{d}/curves/curve_{method}_{model}_g{games}_s{s}.csv"
    try:
        c = pd.read_csv(path)
    except FileNotFoundError:
        continue
    cols[f"seed{s}"] = c.set_index("updates")["val_acc"]
    if "train_loss" in c.columns:
        cols[f"loss{s}"] = c.set_index("updates")["train_loss"]
df = pd.DataFrame(cols)
print("検証精度(val_acc)と学習損失(loss)の、更新数ごとの推移")
print(df.iloc[::2].to_string(float_format=lambda v: f"{v:.3f}"))
