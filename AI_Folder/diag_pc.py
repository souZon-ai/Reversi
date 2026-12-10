"""
diag_pc.py  PCのRelaxationが、実際に何ステップ走っているかを確認する診断。

    set KMP_DUPLICATE_LIB_OK=TRUE
    python diag_pc.py
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import time
import numpy as np
import torch
import train_value as tv

d = np.load("value_data.npz")
X, Y = d["x_train"].astype(np.float32), d["y_train"].astype(np.float32)
print(f"x_train {X.shape}, y_train {Y.shape}, ラベルの値={np.unique(Y)}")

dev = torch.device("cpu")
rng = np.random.default_rng(0)
for g0, steps in [(0.1, 128), (0.05, 32)]:
    pc = tv.PCLearner((256, 128), "sigmoid", 0.05, dev, gamma0=g0, max_steps=steps, seed=0)
    log, t0 = [], time.time()
    for i in range(200):
        idx = rng.integers(0, len(X), 128)
        pc.train_batch(X[idx], Y[idx])
        log.append(pc.last_steps)
    dt = (time.time() - t0) / 200 * 1000
    print(f"\n[gamma0={g0}, 最大{steps}ステップ] {dt:.1f} ms/更新")
    print(f"  実際のステップ数: 平均 {np.mean(log):.1f}, 最小 {min(log)}, 最大 {max(log)}")
    print(f"  最初の10更新: {log[:10]}")
