"""
pc_reference.py

Predictive coding(PC)の学習則を、NumPyだけで素直に書いた参照実装。
PyTorch版を作るときの「答え合わせ用」として使う。

  エネルギー  E = sum_{l=1..L} 1/2 * || x^l - w^{l-1} f(x^{l-1}) ||^2
  誤差        eps^l = x^l - w^{l-1} f(x^{l-1})
  活動の更新  dx^l = -gamma * dE/dx^l = -gamma * ( eps^l - f'(x^l) * (w^l)^T eps^{l+1} )
  重みの更新  dw^l = -alpha * dE/dw^l = +alpha * eps^{l+1} f(x^l)^T

  学習の手順:
    1. 入力 x^0 を固定し、各層の活動を順伝播の値で初期化する(このとき誤差は0)
    2. 出力層 x^L を正解 y に固定する(誤差が出力層に生まれる)
    3. 重みを固定したまま、隠れ層の活動 x^1..x^{L-1} を、Eが下がる方向に更新する(Relaxation)
         - gamma = 0.1 から始める。Eが減らなければ、そのステップは取り消して gamma を半分にする
         - 半分にするのは2回まで(0.1 → 0.05 → 0.025)。それでも減らなければ終了
         - 最大ステップ数は max_steps(教師あり学習の標準は128)
    4. Relaxationが終わった活動を使って、重みを1回更新する

  この実装で、論文と食い違う可能性があるところ(要確認):
    - 入力にも活性化関数 f を通すか(ここでは、Eの式のとおり f(x^0) を使う: activate_input=True)
    - バイアスの有無(ここでは無し)
    - Eが減らなかったときに、そのステップを取り消すのか(ここでは取り消す)
    - バッチ内の扱い(ここでは、Eはバッチ全体の和、重みの更新はバッチ平均)

実行すると、式の自己検証(数値微分との照合など)が走る:
    python pc_reference.py
"""

import numpy as np


def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))


def dsigmoid(a):
    s = sigmoid(a)
    return s * (1.0 - s)


class PCReference:
    def __init__(self, sizes, seed=0, act=sigmoid, dact=dsigmoid, activate_input=True):
        """sizes: 各層のノード数。例: [8, 16, 16, 1](入力8、隠れ16が2層、出力1)"""
        rng = np.random.default_rng(seed)
        self.L = len(sizes) - 1
        # w[l] は、l層 → l+1層の重み。形は (n_{l+1}, n_l)。Xavier正規分布で初期化
        self.w = [rng.normal(0.0, np.sqrt(2.0 / (sizes[l] + sizes[l + 1])),
                             size=(sizes[l + 1], sizes[l])) for l in range(self.L)]
        self.f, self.df = act, dact
        self.activate_input = activate_input

    # ---- 基本の計算 ----
    def g(self, l, x_l):
        """l層の活動 x^l に活性化関数を通したもの(入力層は、activate_inputに従う)"""
        if l == 0 and not self.activate_input:
            return x_l
        return self.f(x_l)

    def predictions(self, x):
        """pred[l] = w^{l-1} f(x^{l-1})。l=1..L(pred[0]は使わない)"""
        pred = [None] * (self.L + 1)
        for l in range(1, self.L + 1):
            pred[l] = self.g(l - 1, x[l - 1]) @ self.w[l - 1].T
        return pred

    def errors(self, x):
        pred = self.predictions(x)
        return [None] + [x[l] - pred[l] for l in range(1, self.L + 1)]

    def energy(self, x):
        eps = self.errors(x)
        return 0.5 * sum(float(np.sum(e ** 2)) for e in eps[1:])

    def feedforward(self, x0):
        """入力から順伝播して、各層の活動を作る。誤差はすべて0になる。"""
        x = [x0]
        for l in range(1, self.L + 1):
            x.append(self.g(l - 1, x[l - 1]) @ self.w[l - 1].T)
        return x

    # ---- 勾配 ----
    def grad_x(self, x):
        """隠れ層(l=1..L-1)の dE/dx。出力層と入力層は固定なので不要。"""
        eps = self.errors(x)
        return {l: eps[l] - self.df(x[l]) * (eps[l + 1] @ self.w[l])
                for l in range(1, self.L)}

    def grad_w(self, x):
        """dE/dw^l = - eps^{l+1} f(x^l)^T (バッチ全体の和)"""
        eps = self.errors(x)
        return [-(eps[l + 1].T @ self.g(l, x[l])) for l in range(self.L)]

    # ---- 学習 ----
    def relax(self, x0, y, gamma0=0.1, max_steps=128, max_halvings=2):
        """入力x0と出力yを固定して、隠れ層の活動を、Eが下がる方向に更新する。"""
        x = self.feedforward(x0)
        x[self.L] = np.array(y, dtype=np.float64)  # 出力層を正解に固定
        energy = self.energy(x)
        info = {"E_init": energy, "steps": 0, "gamma_final": gamma0}
        gamma, halvings = gamma0, 0
        for step in range(max_steps):
            gx = self.grad_x(x)
            x_new = list(x)
            for l in range(1, self.L):
                x_new[l] = x[l] - gamma * gx[l]
            e_new = self.energy(x_new)
            info["steps"] = step + 1
            if e_new < energy:
                x, energy = x_new, e_new       # Eが下がったので採用
            else:
                halvings += 1                   # 下がらなかったので、取り消して歩幅を半分に
                if halvings > max_halvings:
                    break
                gamma /= 2.0
                info["gamma_final"] = gamma
        info["E_final"] = energy
        return x, info

    def update_weights(self, x, alpha):
        """Relaxation後の活動を使って、重みを1回更新する(バッチ平均)。"""
        batch = x[0].shape[0]
        for l, gw in enumerate(self.grad_w(x)):
            self.w[l] -= alpha * gw / batch

    def train_batch(self, x0, y, alpha, **relax_kwargs):
        x, info = self.relax(x0, y, **relax_kwargs)
        self.update_weights(x, alpha)
        return info


# =====================================================================
# 自己検証
# =====================================================================
def _numerical_grad(fn, arr, eps=1e-6):
    """配列 arr の各要素について、fn() の中心差分による数値微分を求める。"""
    grad = np.zeros_like(arr)
    it = np.nditer(arr, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        old = arr[idx]
        arr[idx] = old + eps
        plus = fn()
        arr[idx] = old - eps
        minus = fn()
        arr[idx] = old
        grad[idx] = (plus - minus) / (2 * eps)
    return grad


def _cosine(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def selftest():
    rng = np.random.default_rng(1)
    sizes = [6, 5, 4, 1]
    net = PCReference(sizes, seed=0)
    x0 = rng.normal(size=(3, sizes[0]))
    y = rng.normal(size=(3, 1))

    print("=== 1. 解析的な勾配と、数値微分の照合(Eはバッチ全体の和) ===")
    x = net.feedforward(x0)
    x[net.L] = y
    for l in range(1, net.L):  # 活動を少し乱して、誤差が全層に出る状態にする
        x[l] = x[l] + 0.3 * rng.normal(size=x[l].shape)
    gx = net.grad_x(x)
    for l in range(1, net.L):
        num = _numerical_grad(lambda: net.energy(x), x[l])
        print(f"  dE/dx^{l}: 最大の差 = {np.max(np.abs(gx[l] - num)):.2e}")
    gw = net.grad_w(x)
    for l in range(net.L):
        num = _numerical_grad(lambda: net.energy(x), net.w[l])
        print(f"  dE/dw^{l}: 最大の差 = {np.max(np.abs(gw[l] - num)):.2e}")
    print("  (すべて 1e-8 程度以下なら、導出した式は正しい)")

    print("\n=== 2. Relaxationで、Eが下がるか ===")
    _, info = net.relax(x0, y)
    print(f"  E: {info['E_init']:.5f} → {info['E_final']:.5f}  "
          f"(ステップ数={info['steps']}, 最終のgamma={info['gamma_final']})")

    print("\n=== 3. 出力の誤差が小さいとき、PCの更新はBPの勾配に近づくか ===")
    print("  (正解を、順伝播の出力から、どれだけずらすかを変えて、各層の重みの更新方向を比べる)")
    print(f"  {'ずらす量':>8} {'ステップ上限':>10} | " + " ".join(f"層{l}: cos / ノルム比" for l in range(net.L)))
    for shift in [0.01, 0.1, 1.0]:
        for max_steps in [128, 3000]:
            out = net.feedforward(x0)[net.L]
            y_t = out + shift
            # BPの勾配: 損失 1/2 * ||y - 出力||^2 の、重みに対する勾配
            a = net.feedforward(x0)
            delta = a[net.L] - y_t
            bp = [None] * net.L
            for l in range(net.L - 1, -1, -1):
                bp[l] = delta.T @ net.g(l, a[l])
                if l > 0:
                    delta = (delta @ net.w[l]) * net.df(a[l])
            x_rel, _ = net.relax(x0, y_t, max_steps=max_steps)
            pc = [-g for g in net.grad_w(x_rel)]  # -dE/dw (PCの更新方向)
            cells = []
            for l in range(net.L):
                cells.append(f"{_cosine(pc[l], -bp[l]):.3f} / {np.linalg.norm(pc[l]) / np.linalg.norm(bp[l]):.3f}")
            print(f"  {shift:>8} {max_steps:>10} | " + "   ".join(cells))
    print("  cos=1に近いほど向きが一致。ノルム比=1に近いほど大きさも一致")


if __name__ == "__main__":
    selftest()
