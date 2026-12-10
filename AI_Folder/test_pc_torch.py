"""
test_pc_torch.py

PyTorch版の PCLearner / ValueMLP が、NumPy版の参照実装(pc_reference.py)と
同じ結果になるかを確かめる。train_value.py で本番の実験を回す前に、一度だけ実行する。

    python test_pc_torch.py

最後に「すべてOK」と出れば、PyTorch版の実装は、参照実装と一致している。
"""

import numpy as np
import torch

import train_value as tv
from pc_reference import PCReference

ALL_OK = True


def check(name, diff, tol):
    global ALL_OK
    ok = diff < tol
    ALL_OK &= ok
    print(f"  [{'OK' if ok else 'NG'}] {name}: 最大の差 = {diff:.2e} (許容 {tol:.0e})")


def test_pc_matches_reference(gamma0, label):
    print(f"\n[1] PCLearner と参照実装の一致 ({label})")
    rng = np.random.default_rng(0)
    hidden = (64, 32)
    sizes = [128, *hidden, 1]
    B, alpha = 16, 0.05
    ref = PCReference(sizes, seed=0)
    pc = tv.PCLearner(hidden, "sigmoid", alpha, torch.device("cpu"), gamma0=gamma0,
                      dtype=torch.float64, seed=0)
    pc.W = [torch.tensor(w, dtype=torch.float64) for w in ref.w]  # 同じ初期の重みから始める

    worst_w, steps_log = 0.0, []
    for _ in range(5):
        x = rng.integers(0, 2, size=(B, 2, 8, 8)).astype(np.float32)
        y = rng.choice([-1.0, 0.0, 1.0], size=B).astype(np.float32)
        info = ref.train_batch(x.reshape(B, 128).astype(np.float64),
                               y[:, None].astype(np.float64), alpha=alpha, gamma0=gamma0)
        pc.train_batch(x, y)
        steps_log.append((info["steps"], pc.last_steps))
        worst_w = max(worst_w, max(float(np.max(np.abs(a - b.numpy()))) for a, b in zip(ref.w, pc.W)))
    check("5回の更新後の重み", worst_w, 1e-8)
    print(f"  (参考) Relaxationのステップ数 [参照, PyTorch]: {steps_log}")
    print("  ステップ数は、エネルギーがほぼ平らな領域で、丸め誤差により数ステップ変わりうるため、判定には使わない")


def test_bp_structure_matches():
    print("\n[2] BPのValueMLPと、PCの順伝播が、同じ関数か(同じ重みを入れて、出力を比較)")
    rng = np.random.default_rng(1)
    hidden = (64, 32)
    ref = PCReference([128, *hidden, 1], seed=0)
    model = tv.ValueMLP(hidden, "sigmoid", seed=0)
    linears = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    for m, w in zip(linears, ref.w):
        m.weight.data.copy_(torch.tensor(w, dtype=torch.float32))
    x = rng.integers(0, 2, size=(50, 2, 8, 8)).astype(np.float32)
    with torch.no_grad():
        out_bp = model(torch.from_numpy(x)).numpy()
    out_ref = ref.feedforward(x.reshape(50, 128).astype(np.float64))[-1][:, 0]
    check("出力", float(np.max(np.abs(out_bp - out_ref))), 1e-5)


def test_same_init():
    print("\n[3] 同じseedなら、BPとPCは、まったく同じ初期の重みから始まるか")
    hidden = (64, 32)
    pc = tv.PCLearner(hidden, "sigmoid", 0.05, torch.device("cpu"), seed=3)
    model = tv.ValueMLP(hidden, "sigmoid", seed=3)
    linears = [m for m in model.net if isinstance(m, torch.nn.Linear)]
    diff = max(float((a - m.weight.data).abs().max()) for a, m in zip(pc.W, linears))
    check("初期の重み", diff, 1e-12)


def test_learning_works(device):
    print(f"\n[4] 入力から決まるラベルで、BPもPCも、誤差が下がるか (device={device})")
    rng = np.random.default_rng(2)
    x = rng.integers(0, 2, size=(256, 2, 8, 8)).astype(np.float32)
    s = x.reshape(256, 128)[:, :64].sum(axis=1)
    y = np.where(s > np.median(s), 1.0, -1.0).astype(np.float32)
    hidden = (64, 32)
    for name, make in [
        ("bp", lambda: tv.BPLearner(tv.ValueMLP(hidden, "sigmoid", 0), 0.5, device, "sgd")),
        ("pc", lambda: tv.PCLearner(hidden, "sigmoid", 0.2, device, seed=0)),
    ]:
        learner = make()
        before = float(np.mean((learner.predict(x) - y) ** 2))
        for _ in range(400):
            learner.train_batch(x, y)
        after = float(np.mean((learner.predict(x) - y) ** 2))
        ok = bool(np.isfinite(after) and after < 0.9 * before)
        global ALL_OK
        ALL_OK &= ok
        print(f"  [{'OK' if ok else 'NG'}] {name}: 二乗誤差 {before:.4f} → {after:.4f} (0.9倍未満になれば合格)")


def test_adam_matches_torch():
    print("\n[5] PCの手書きAdamが、torch.optim.Adam と同じ動きか(同じ勾配の列を与えて比較)")
    rng = np.random.default_rng(3)
    w0 = rng.standard_normal((6, 5))
    p_torch = torch.nn.Parameter(torch.tensor(w0, dtype=torch.float64))
    opt = torch.optim.Adam([p_torch], lr=0.01)
    pc = tv.PCLearner((4,), "sigmoid", 0.01, torch.device("cpu"), dtype=torch.float64,
                      seed=0, optimizer="adam")
    w_mine = torch.tensor(w0, dtype=torch.float64)
    m = torch.zeros_like(w_mine)
    v = torch.zeros_like(w_mine)
    for t in range(1, 9):
        g = torch.tensor(rng.standard_normal((6, 5)), dtype=torch.float64)
        opt.zero_grad()
        p_torch.grad = g.clone()
        opt.step()
        b1, b2 = pc.adam_betas
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        w_mine = w_mine - pc.alpha * (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt() + pc.adam_eps)
    check("8回の更新後の重み", float((p_torch.detach() - w_mine).abs().max()), 1e-12)


def test_pc_adam_learns(device):
    print(f"\n[6] PC(Adam)で、入力から決まるラベルの誤差が下がるか (device={device})")
    rng = np.random.default_rng(2)
    x = rng.integers(0, 2, size=(256, 2, 8, 8)).astype(np.float32)
    s = x.reshape(256, 128)[:, :64].sum(axis=1)
    y = np.where(s > np.median(s), 1.0, -1.0).astype(np.float32)
    learner = tv.PCLearner((64, 32), "sigmoid", 0.003, device, seed=0, optimizer="adam")
    before = float(np.mean((learner.predict(x) - y) ** 2))
    for _ in range(400):
        learner.train_batch(x, y)
    after = float(np.mean((learner.predict(x) - y) ** 2))
    ok = bool(np.isfinite(after) and after < 0.9 * before)
    global ALL_OK
    ALL_OK &= ok
    print(f"  [{'OK' if ok else 'NG'}] pc-adam: 二乗誤差 {before:.4f} → {after:.4f} (0.9倍未満になれば合格)")


if __name__ == "__main__":
    test_pc_matches_reference(0.1, "通常: gamma0=0.1")
    test_pc_matches_reference(3.0, "歩幅の半減・取り消しが起きる条件: gamma0=3.0")
    test_bp_structure_matches()
    test_same_init()
    test_learning_works(torch.device("cpu"))
    if torch.cuda.is_available():
        test_learning_works(torch.device("cuda"))
    test_adam_matches_torch()
    test_pc_adam_learns(torch.device("cpu"))
    print("\n" + ("すべてOK" if ALL_OK else "NGがあります。上の表示を確認してください。"))
