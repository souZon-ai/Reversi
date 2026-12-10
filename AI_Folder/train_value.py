"""
train_value.py

価値予測(局面 → 勝敗)の学習ハーネス。BPとPCなど、複数の学習方法を
「同じデータ・同じ予算・同じ物差し」で比べるための共通の枠組み。

  学習方法は「Learner」というオブジェクトで差し替える。必要なメソッドは次の通り。
    train_batch(x, y) -> loss      x: (B,2,8,8) float32, y: (B,) float32 のNumPy配列
    predict(x) -> (N,)の予測値      [-1,1]
    num_params() -> パラメータ数
    sync()                          GPUの計算完了を待つ(時間計測を正確にするため)
    reset_peak_memory() / peak_memory_mb()
  BP(通常の誤差逆伝播)と、PC(Predictive coding)の全結合版を実装している。
  BPとPCは、同じ構造・同じ初期値(同じ seed なら、まったく同じ重み)から始まる。

  公平さのための決まり:
    - 学習の予算は「更新回数」で固定する(データ量を変えても同じ回数)
    - 時間は、検証・評価にかかる時間を除いて、学習の更新だけを測る
    - 同じ seed なら、BPとPCで、同じゲームが選ばれ、同じ順番でデータを使う

出力(--out-dir 以下):
    results.csv       1回の実験につき1行(最終のテスト結果、時間、メモリなど)
    curves/*.csv      学習中の検証精度の推移(時間 vs 精度のグラフ用)

使い方:
    python train_value.py --method bp --model mlp
    python train_value.py --method pc --model mlp --lr 0.05
    python train_value.py --method pc --lr-list 0.5 0.2 0.1 0.05 0.02 0.01   # 学習率の探索
    python train_value.py --model mlp --seeds 0 1 2 --train-games-list 100 300 1000 3000 all
"""

import argparse
import csv
import math
import os
import time

import numpy as np

from value_metrics import (PLY_BINS, evaluate_predictions, load_dataset,
                           stone_count_scores, subset_by_games)

try:
    import torch
    import torch.nn as nn
except ImportError:  # PyTorchがなくても、ハーネス自体は読み込める(テスト用)
    torch = None

BOARD_SIZE = 8

RESULT_FIELDS = (
    ["tag", "method", "model", "seed", "train_games", "train_positions", "updates",
     "batch_size", "lr", "params", "train_time_sec", "ms_per_update", "peak_mem_mb",
     "mean_relax_steps", "val_acc_final", "test_mse", "test_acc", "test_acc_ci_low", "test_acc_ci_high"]
    + [f"acc_ply_{lo}_{hi}" for lo, hi in PLY_BINS]
    + ["base_acc"] + [f"base_acc_ply_{lo}_{hi}" for lo, hi in PLY_BINS]
)
CURVE_FIELDS = ["method", "model", "seed", "train_games", "updates", "samples",
                "train_time_sec", "train_loss", "val_mse", "val_acc"]


# =====================================================================
# ハーネス(PyTorch非依存。NumPy配列だけをやり取りする)
# =====================================================================
def run_experiment(learner, data, cfg):
    """
    1回の実験を行い、(結果の辞書, 学習曲線の行のリスト)を返す。
    cfg: seed, train_games, batch_size, updates, eval_every
    """
    x_tr, y_tr, _, g_tr = subset_by_games(
        data["x_train"], data["y_train"], data["ply_train"], data["game_train"],
        cfg["train_games"], cfg["seed"])
    n_games = int(len(np.unique(g_tr)))
    n = len(y_tr)
    x_tr = x_tr.astype(np.float32)
    y_tr = y_tr.astype(np.float32)

    x_val = data["x_val"].astype(np.float32)
    y_val, ply_val = data["y_val"], data["ply_val"]

    rng = np.random.default_rng(cfg["seed"])
    bs = min(cfg["batch_size"], n)
    curve, losses = [], []
    st = {"updates": 0, "samples": 0, "time": 0.0, "last_logged": -1, "relax": 0}

    def log_curve():
        """検証データでの精度を記録する(この時間は、学習時間に含めない)。"""
        learner.sync()
        m = evaluate_predictions(learner.predict(x_val), y_val, ply_val)
        curve.append({
            "method": learner.name, "model": cfg["model"], "seed": cfg["seed"],
            "train_games": n_games, "updates": st["updates"], "samples": st["samples"],
            "train_time_sec": st["time"],
            "train_loss": float(np.mean(losses)) if losses else float("nan"),
            "val_mse": m["mse"], "val_acc": m["acc"],
        })
        losses.clear()
        st["last_logged"] = st["updates"]
        return m

    learner.reset_peak_memory()
    m_val = log_curve()  # 学習前の状態(時間0)

    while st["updates"] < cfg["updates"]:
        order = rng.permutation(n)
        for s in range(0, n - bs + 1, bs):  # 端数のバッチは捨てる
            idx = order[s:s + bs]
            learner.sync()
            t0 = time.perf_counter()
            loss = learner.train_batch(x_tr[idx], y_tr[idx])
            learner.sync()
            st["time"] += time.perf_counter() - t0
            st["updates"] += 1
            st["relax"] += getattr(learner, "last_steps", 0)
            st["samples"] += bs
            losses.append(loss)
            if st["updates"] % cfg["eval_every"] == 0:
                m_val = log_curve()
            if st["updates"] >= cfg["updates"]:
                break
    if st["last_logged"] != st["updates"]:
        m_val = log_curve()

    # 最終のテスト評価
    x_te = data["x_test"].astype(np.float32)
    y_te, ply_te = data["y_test"], data["ply_test"]
    m_te = evaluate_predictions(learner.predict(x_te), y_te, ply_te)
    base = evaluate_predictions(stone_count_scores(x_te), y_te, ply_te)

    row = {
        "tag": cfg.get("tag", ""), "method": learner.name, "model": cfg["model"],
        "seed": cfg["seed"], "train_games": n_games, "train_positions": n,
        "updates": st["updates"], "batch_size": bs, "lr": cfg.get("lr", ""),
        "params": learner.num_params(),
        "train_time_sec": st["time"],
        "ms_per_update": 1000.0 * st["time"] / max(1, st["updates"]),
        "peak_mem_mb": learner.peak_memory_mb(),
        "mean_relax_steps": st["relax"] / max(1, st["updates"]),
        "val_acc_final": m_val["acc"],
        "test_mse": m_te["mse"], "test_acc": m_te["acc"],
        "test_acc_ci_low": m_te["acc_ci_low"], "test_acc_ci_high": m_te["acc_ci_high"],
        "base_acc": base["acc"],
    }
    for lo, hi in PLY_BINS:
        row[f"acc_ply_{lo}_{hi}"] = m_te[f"acc_ply_{lo}_{hi}"]
        row[f"base_acc_ply_{lo}_{hi}"] = base[f"acc_ply_{lo}_{hi}"]
    return row, curve


def save_run(out_dir, row, curve):
    """結果の1行を results.csv に追記し、学習曲線を curves/ 以下に保存する。"""
    os.makedirs(os.path.join(out_dir, "curves"), exist_ok=True)
    results_path = os.path.join(out_dir, "results.csv")
    new = not os.path.exists(results_path)
    if not new:  # 既存ファイルの列と食い違っていたら、混ぜずに止める(列がずれて、結果を読み違えるため)
        with open(results_path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != RESULT_FIELDS:
            raise SystemExit(f"{results_path} の列が、現在の train_value.py と違います。"
                             f"別の --out-dir を使うか、fix_results_csv.py で直してください。")
    with open(results_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in RESULT_FIELDS})

    name = f"curve_{row['method']}_{row['model']}_g{row['train_games']}_s{row['seed']}.csv"
    with open(os.path.join(out_dir, "curves", name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CURVE_FIELDS)
        w.writeheader()
        w.writerows(curve)


# =====================================================================
# モデルと学習器(BPとPCで、同じ構造・同じ初期値にそろえる)
#
#   構造: 入力 → f → 線形 → f → 線形 → ... → 線形   (出力は線形、バイアスなし)
#   ※ 入力にも活性化関数 f を通す。PCのエネルギーの式 x^l - w^{l-1} f(x^{l-1}) と同じ形。
#   初期値: Xavier正規分布。同じ seed なら、BPとPCは、まったく同じ初期の重みから始まる。
# =====================================================================
if torch is not None:

    def _dsigmoid(a):
        s = torch.sigmoid(a)
        return s * (1.0 - s)

    def _dtanh(a):
        t = torch.tanh(a)
        return 1.0 - t * t

    def _drelu(a):
        return (a > 0).to(a.dtype)

    # 活性化関数 f と、その導関数 f'(PCの活動の更新で使う)
    ACTIVATIONS = {
        "sigmoid": (torch.sigmoid, _dsigmoid),
        "tanh": (torch.tanh, _dtanh),
        "relu": (torch.relu, _drelu),
    }
    ACT_LAYERS = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "relu": nn.ReLU}

    def make_xavier_weights(sizes, seed, dtype=None):
        """
        Xavier正規分布の重みを、CPU上で作る。形は、各層 (出力側のノード数, 入力側のノード数)。
        CPUの乱数で作るので、device(CPU/GPU)によらず、同じ seed なら同じ値になる。
        """
        dtype = dtype or torch.float32
        g = torch.Generator().manual_seed(seed)
        weights = []
        for l in range(len(sizes) - 1):
            std = math.sqrt(2.0 / (sizes[l] + sizes[l + 1]))
            weights.append(torch.randn(sizes[l + 1], sizes[l], generator=g, dtype=dtype) * std)
        return weights

    class ValueMLP(nn.Module):
        """BP用の全結合ネットワーク。PCと同じ構造(入力にもf、出力は線形、バイアスなし)。"""

        def __init__(self, hidden=(256, 128), act="sigmoid", seed=0):
            super().__init__()
            sizes = [2 * BOARD_SIZE * BOARD_SIZE, *hidden, 1]
            layers = []
            for l in range(len(sizes) - 1):
                layers += [ACT_LAYERS[act](), nn.Linear(sizes[l], sizes[l + 1], bias=False)]
            self.net = nn.Sequential(*layers)
            linears = [m for m in self.net if isinstance(m, nn.Linear)]
            for m, w in zip(linears, make_xavier_weights(sizes, seed)):
                m.weight.data.copy_(w)

        def forward(self, x):
            return self.net(x.flatten(1)).squeeze(1)

    class ValueCNN(nn.Module):
        """畳み込み層(プーリングなし、BatchNormなし)のあと、全結合層で勝敗を予測する。BPのみ。"""

        def __init__(self, conv_layers=2, filters=32, fc_hidden=128):
            super().__init__()
            layers, c = [], 2
            for _ in range(conv_layers):
                layers += [nn.Conv2d(c, filters, kernel_size=3, padding=1), nn.ReLU()]
                c = filters
            self.conv = nn.Sequential(*layers)
            self.head = nn.Sequential(
                nn.Linear(filters * BOARD_SIZE * BOARD_SIZE, fc_hidden), nn.ReLU(),
                nn.Linear(fc_hidden, 1), nn.Tanh())

        def forward(self, x):
            return self.head(self.conv(x).flatten(1)).squeeze(1)

    class _DeviceMixin:
        """BPとPCで共通の、時間・メモリ計測の補助。"""

        def sync(self):
            if self.device.type == "cuda":
                torch.cuda.synchronize()

        def reset_peak_memory(self):
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()

        def peak_memory_mb(self):
            if self.device.type == "cuda":
                return torch.cuda.max_memory_allocated() / 1e6
            return None

    class BPLearner(_DeviceMixin):
        """通常の誤差逆伝播。損失は 1/2 * 二乗誤差の平均(PCの更新と、大きさをそろえるため)。"""
        name = "bp"

        def __init__(self, model, lr, device, optimizer="sgd"):
            self.device = device
            self.model = model.to(device)
            if optimizer == "sgd":
                self.opt = torch.optim.SGD(self.model.parameters(), lr=lr)
            else:
                self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)

        def train_batch(self, x, y):
            self.model.train()
            xt = torch.from_numpy(x).to(self.device)
            yt = torch.from_numpy(y).to(self.device)
            loss = 0.5 * torch.mean((self.model(xt) - yt) ** 2)
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            return 2.0 * loss.item()  # 報告するのは、1/2を戻した、普通の二乗誤差

        def predict(self, x):
            self.model.eval()
            outs = []
            with torch.no_grad():
                for s in range(0, len(x), 4096):
                    xt = torch.from_numpy(x[s:s + 4096]).to(self.device)
                    outs.append(self.model(xt).cpu().numpy())
            return np.concatenate(outs)

        def num_params(self):
            return sum(p.numel() for p in self.model.parameters())

    class PCLearner(_DeviceMixin):
        """
        Predictive coding による学習(全結合版)。pc_reference.py(NumPy版)と同じ手順。

          エネルギー E = sum_l 1/2 ||x^l - W^{l-1} f(x^{l-1})||^2   (Eはバッチ全体の和)
          1. 入力x^0を固定し、順伝播の値で各層の活動を初期化
          2. 出力層x^Lを正解yに固定
          3. 重みを固定して、隠れ層の活動を dx = -gamma * dE/dx で更新(Relaxation)
             Eが減らなければ、そのステップを取り消して gamma を半分にする(2回まで)
          4. Relaxation後の活動で、重みを dW = +alpha * eps^{l+1} f(x^l)^T (バッチ平均)で更新
        """
        name = "pc"

        def __init__(self, hidden, act, alpha, device, gamma0=0.1, max_steps=128,
                     max_halvings=2, dtype=None, seed=0, optimizer="sgd",
                     adam_betas=(0.9, 0.999), adam_eps=1e-8):
            self.device = device
            self.optimizer = optimizer
            self.adam_betas, self.adam_eps = adam_betas, adam_eps
            self.dtype = dtype or torch.float32
            self.f, self.df = ACTIVATIONS[act]
            self.alpha, self.gamma0 = alpha, gamma0
            self.max_steps, self.max_halvings = max_steps, max_halvings
            sizes = [2 * BOARD_SIZE * BOARD_SIZE, *hidden, 1]
            self.L = len(sizes) - 1
            self.W = [w.to(device=device, dtype=self.dtype)
                      for w in make_xavier_weights(sizes, seed, self.dtype)]
            self.last_steps = 0  # 直近の更新で、Relaxationに使ったステップ数
            # Adam用の状態(1次・2次モーメントと、更新回数)。optimizer="sgd" のときは使わない
            self._m = [torch.zeros_like(w) for w in self.W]
            self._v = [torch.zeros_like(w) for w in self.W]
            self._t = 0

        def _feedforward(self, x0):
            xs = [x0]
            for l in range(1, self.L + 1):
                xs.append(self.f(xs[l - 1]) @ self.W[l - 1].T)
            return xs

        def _errors(self, xs):
            """eps[l] = x^l - W^{l-1} f(x^{l-1})  (l=1..L)。eps[0]は使わない。"""
            return [None] + [xs[l] - self.f(xs[l - 1]) @ self.W[l - 1].T
                             for l in range(1, self.L + 1)]

        @staticmethod
        def _energy(eps):
            return sum(0.5 * (e ** 2).sum() for e in eps[1:])

        def train_batch(self, x, y):
            x0 = torch.from_numpy(x).to(self.device, self.dtype).flatten(1)      # (B, 128)
            y_t = torch.from_numpy(y).to(self.device, self.dtype).unsqueeze(1)   # (B, 1)
            batch = x0.shape[0]

            xs = self._feedforward(x0)
            pred_loss = torch.mean((xs[self.L] - y_t) ** 2).item()  # 更新前の予測の二乗誤差(BPと同じ定義)
            xs[self.L] = y_t                                        # 出力層を正解に固定
            eps = self._errors(xs)
            energy = self._energy(eps)

            gamma, halvings, steps = self.gamma0, 0, 0
            for _ in range(self.max_steps):
                steps += 1
                x_new = list(xs)
                for l in range(1, self.L):  # 隠れ層だけ更新(入力層と出力層は固定)
                    grad = eps[l] - self.df(xs[l]) * (eps[l + 1] @ self.W[l])
                    x_new[l] = xs[l] - gamma * grad
                eps_new = self._errors(x_new)
                e_new = self._energy(eps_new)
                if e_new < energy:                   # Eが下がったので採用
                    xs, eps, energy = x_new, eps_new, e_new
                else:                                # 下がらなかったので取り消し、歩幅を半分に
                    halvings += 1
                    if halvings > self.max_halvings:
                        break
                    gamma /= 2.0
            self.last_steps = steps

            # 重みの更新。dW = eps^{l+1} f(x^l)^T (バッチ平均) は、エネルギーEを下げる向き
            # (= -dE/dW)。SGDならそのまま alpha 倍して足す。Adamなら、勾配 g = -dW として渡す。
            self._t += 1
            for l in range(self.L):
                if self.optimizer == "adam":
                    b1, b2 = self.adam_betas
                    g = -(eps[l + 1].T @ self.f(xs[l])) / batch
                    self._m[l] = b1 * self._m[l] + (1 - b1) * g
                    self._v[l] = b2 * self._v[l] + (1 - b2) * g * g
                    m_hat = self._m[l] / (1 - b1 ** self._t)
                    v_hat = self._v[l] / (1 - b2 ** self._t)
                    self.W[l] -= self.alpha * m_hat / (v_hat.sqrt() + self.adam_eps)
                else:  # SGD(これまでの実験と、計算の順序まで同じにしてある)
                    self.W[l] += self.alpha * (eps[l + 1].T @ self.f(xs[l])) / batch
            return pred_loss

        def predict(self, x):
            outs = []
            with torch.no_grad():
                for s in range(0, len(x), 4096):
                    x0 = torch.from_numpy(x[s:s + 4096]).to(self.device, self.dtype).flatten(1)
                    outs.append(self._feedforward(x0)[-1].squeeze(1).cpu().numpy())
            return np.concatenate(outs)

        def num_params(self):
            return sum(w.numel() for w in self.W)


def build_learner(args, device, seed, lr):
    """学習方法(method)と構造(model)に応じて、Learnerを作る。lr は、PCではalpha。"""
    torch.manual_seed(seed)
    if args.model == "cnn":
        if args.method != "bp":
            raise ValueError("PCのCNN版は未実装です(まず全結合版で比較します)")
        model = ValueCNN(conv_layers=args.conv_layers, filters=args.filters)
        return BPLearner(model, lr, device, args.optimizer)
    hidden = tuple(args.hidden)
    if args.method == "bp":
        return BPLearner(ValueMLP(hidden, args.act, seed), lr, device, args.optimizer)
    return PCLearner(hidden, args.act, lr, device, gamma0=args.pc_gamma,
                     max_steps=args.pc_steps, max_halvings=args.pc_halvings, seed=seed,
                     optimizer=args.optimizer)


def parse_args():
    p = argparse.ArgumentParser(description="価値予測の学習・評価ハーネス(BP / PC)")
    p.add_argument("--data", default="value_data.npz")
    p.add_argument("--out-dir", default="value_results")
    p.add_argument("--method", default="bp", choices=["bp", "pc"])
    p.add_argument("--model", default="mlp", choices=["mlp", "cnn"])
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 128], help="mlpの隠れ層の幅")
    p.add_argument("--act", default="sigmoid", choices=["sigmoid", "tanh", "relu"],
                   help="mlpの活性化関数(BPとPCで同じにする)")
    p.add_argument("--conv-layers", type=int, default=2, help="cnnの畳み込み層の数")
    p.add_argument("--filters", type=int, default=32, help="cnnのフィルタ数")
    p.add_argument("--optimizer", default="sgd", choices=["sgd", "adam"],
                   help="重みの更新の方法(BPにもPCにも適用。PCのadamは、dW=-dE/dWを勾配としてAdamに渡す)")
    p.add_argument("--lr", type=float, default=0.05, help="学習率(PCではalpha)")
    p.add_argument("--lr-list", type=float, nargs="+", default=None,
                   help="学習率の探索用。複数指定すると、順に実験する(--lrより優先)")
    p.add_argument("--pc-gamma", type=float, default=0.1, help="PC: 活動の更新の歩幅の初期値")
    p.add_argument("--pc-steps", type=int, default=128, help="PC: Relaxationの最大ステップ数")
    p.add_argument("--pc-halvings", type=int, default=2, help="PC: 歩幅を半分にする最大回数")
    p.add_argument("--updates", type=int, default=5000, help="学習の更新回数(予算)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-every", type=int, default=100, help="何回の更新ごとに検証するか")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--train-games-list", nargs="+", default=["all"],
                   help="学習に使うゲーム数のリスト。allなら全部")
    p.add_argument("--device", default="auto")
    p.add_argument("--tag", default="")
    return p.parse_args()


def main():
    args = parse_args()
    if torch is None:
        raise SystemExit("PyTorchが見つかりません。")
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    print(f"使用デバイス: {device}")
    data = load_dataset(args.data)

    lrs = args.lr_list if args.lr_list else [args.lr]
    games_list = [None if g == "all" else int(g) for g in args.train_games_list]
    for lr in lrs:
        for g in games_list:
            for seed in args.seeds:
                cfg = {"seed": seed, "train_games": g, "batch_size": args.batch_size,
                       "updates": args.updates, "eval_every": args.eval_every,
                       "model": args.model, "lr": lr, "tag": args.tag}
                learner = build_learner(args, device, seed, lr)
                row, curve = run_experiment(learner, data, cfg)
                save_run(args.out_dir, row, curve)
                print(f"[{row['method']}/{row['model']}] lr={lr:<7g} ゲーム数={row['train_games']:>5} "
                      f"seed={seed} 検証的中率={row['val_acc_final']:.3f} "
                      f"テスト的中率={row['test_acc']:.3f} (石数の基準={row['base_acc']:.3f}) "
                      f"学習時間={row['train_time_sec']:.1f}秒 ({row['ms_per_update']:.2f}ms/更新)")
    print(f"\n結果を保存しました: {args.out_dir}/results.csv")


if __name__ == "__main__":
    main()
