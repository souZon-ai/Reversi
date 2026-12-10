"""
run_queue.py  長い実験を、順番に自動で回す(放置用)。

  - 1つずつ順に実行する(同時には回さない。学習時間の測定がずれないようにするため)
  - 途中で止まっても、再実行すれば、終わっていない実験だけを回す
      (終わった実験には、フォルダの中に .done_<名前> という印が付く)
  - 1つの実験が失敗しても、次の実験に進む。失敗は queue_log.txt に残る
  - 実行の記録は queue_log.txt に保存される

使い方:
    python run_queue.py --dry-run                 # 何を回すかと、時間の目安だけ表示(実行しない)
    python run_queue.py                           # 全部を回す
    python run_queue.py --groups gamma bp_depth   # 一部のグループだけ
    python run_queue.py --pc-lr 0.02              # 深さの実験でPCに使う学習率

グループ(この順に実行される):
    bp_sgd    BP(SGD)の学習率 0.5・0.2・0.05・0.02(15000更新、3シード。0.1は実施済み)。速い
    bp_adam   BP(Adam)の学習率 0.003・0.0003(15000更新、3シード。0.001は実施済み)。速い
    bp_sgd_depth  BP(SGD)の層の数(2・4・6)、学習率 0.02 と 0.1。SGD同士で深さを比べるため。速い
    pc_depth_lr   4層のPCで、学習率 0.05 と 0.1(seed 0 だけ)。平らな領域を早く抜けられるか
    gamma     PCの歩幅を 0.05・32ステップにした条件(速い)。lr=0.05 と 0.02、各3シード
    bp_depth  BP(Adam)の、層の数(2・4・6)の比較。3シード
    lr001     PCの学習率 0.01(遅い)
    pc_depth  PCの、層の数(2・4・6)の比較。学習率は --pc-lr(学習率を決めてから!)

注意: 実行中は、他の重い作業を避ける(PCの学習時間が、ずれるため)。
"""

import argparse
import datetime
import os
import subprocess
import sys
import time

COMMON = ["--seeds", "0", "1", "2", "--train-games-list", "all",
          "--updates", "15000", "--eval-every", "500"]


def build_jobs(pc_lr):
    jobs = []
    # --- bp_sgd / bp_adam: BPにも、PCと同じ手間(15000更新・3シード)で、学習率を選び直す機会を与える ---
    for lr in ("0.5", "0.2", "0.05", "0.02"):
        tag = lr.replace(".", "")
        jobs.append(dict(
            group="bp_sgd", name=f"bp_sgd_lr{tag}", est_min=2, out=f"long_bp_sgd_lr{tag}",
            args=["--method", "bp", "--optimizer", "sgd", "--lr", lr, "--tag", "long"] + COMMON))
    for lr in ("0.003", "0.0003"):
        tag = lr.replace(".", "")
        jobs.append(dict(
            group="bp_adam", name=f"bp_adam_lr{tag}", est_min=2, out=f"long_bp_adam_lr{tag}",
            args=["--method", "bp", "--optimizer", "adam", "--lr", lr, "--tag", "long"] + COMMON))
    # --- bp_sgd_depth: BP(SGD)の層の数。PC(SGD型)と、最適化手法をそろえた比較のため ---
    for d in (2, 4, 6):
        for lr in ("0.02", "0.1"):
            tag = lr.replace(".", "")
            jobs.append(dict(
                group="bp_sgd_depth", name=f"bp_sgd_d{d}_lr{tag}", est_min=2,
                out=f"depth_d{d}_bpsgd_lr{tag}",
                args=["--method", "bp", "--optimizer", "sgd", "--lr", lr, "--hidden"]
                     + ["128"] * d + ["--tag", f"d{d}"] + COMMON))
    # --- pc_depth_lr: 4層のPCの学習率を上げて、平らな領域を早く抜けられるか(seed 0 だけ) ---
    for lr in ("0.05", "0.1"):
        tag = lr.replace(".", "")
        jobs.append(dict(
            group="pc_depth_lr", name=f"pc_d4_lr{tag}", est_min=20, out=f"depth_d4_pc_lr{tag}",
            args=["--method", "pc", "--lr", lr, "--hidden", "128", "128", "128", "128",
                  "--tag", "d4", "--seeds", "0", "--train-games-list", "all",
                  "--updates", "15000", "--eval-every", "500"]))
    # --- gamma: PCの歩幅0.05・32ステップ(論文の強化学習の設定)---
    for lr in ("0.05", "0.02"):
        tag = lr.replace("0.", "")
        jobs.append(dict(
            group="gamma", name=f"pc_g005_lr{tag}", est_min=12, out=f"long_pc_g005_lr{tag}",
            args=["--method", "pc", "--lr", lr, "--pc-gamma", "0.05", "--pc-steps", "32",
                  "--tag", "gamma005"] + COMMON))
    # --- bp_depth: BP(Adam)の層の数 ---
    for d in (2, 4, 6):
        jobs.append(dict(
            group="bp_depth", name=f"bp_d{d}", est_min=3, out=f"depth_d{d}_bp",
            args=["--method", "bp", "--optimizer", "adam", "--lr", "0.001",
                  "--hidden"] + ["128"] * d + ["--tag", f"d{d}"] + COMMON))
    # --- lr001: PC 学習率 0.01 ---
    jobs.append(dict(
        group="lr001", name="pc_lr001", est_min=45, out="long_pc_lr001",
        args=["--method", "pc", "--lr", "0.01", "--tag", "long"] + COMMON))
    # --- pc_depth: PCの層の数(時間の目安は、層が増えるほど長い) ---
    for d, est in ((2, 25), (4, 50), (6, 75)):
        jobs.append(dict(
            group="pc_depth", name=f"pc_d{d}", est_min=est, out=f"depth_d{d}_pc",
            args=["--method", "pc", "--lr", str(pc_lr), "--hidden"] + ["128"] * d
                 + ["--tag", f"d{d}"] + COMMON))
    return jobs


def log(msg, log_path):
    line = f"[{datetime.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--groups", nargs="+", default=["bp_sgd", "bp_adam", "bp_sgd_depth", "pc_depth_lr", "gamma", "bp_depth", "lr001", "pc_depth"])
    p.add_argument("--pc-lr", type=float, default=0.02, help="pc_depth で使うPCの学習率")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--script", default="train_value.py")
    p.add_argument("--log", default="queue_log.txt")
    args = p.parse_args()

    jobs = [j for g in args.groups for j in build_jobs(args.pc_lr) if j["group"] == g]
    total = sum(j["est_min"] for j in jobs if not os.path.exists(os.path.join(j["out"], f".done_{j['name']}")))
    print(f"実験 {len(jobs)} 個(終わっていないものの時間の目安: 約 {total} 分 = {total / 60:.1f} 時間)")
    for j in jobs:
        done = os.path.exists(os.path.join(j["out"], f".done_{j['name']}"))
        print(f"  {'済' if done else '  '} [{j['group']:<8}] {j['name']:<14} → {j['out']:<22} 約{j['est_min']}分")
    if args.dry_run:
        return

    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE")
    results = []
    for j in jobs:
        marker = os.path.join(j["out"], f".done_{j['name']}")
        if os.path.exists(marker):
            log(f"スキップ(済): {j['name']}", args.log)
            continue
        if os.path.exists(j["out"]):  # 途中で止まった実験の残り。重複して追記しないよう、退避する
            moved = f"{j['out']}_partial_{datetime.datetime.now():%m%d_%H%M%S}"
            os.rename(j["out"], moved)
            log(f"途中の結果を退避: {j['out']} → {moved}", args.log)
        cmd = [args.python, args.script, "--out-dir", j["out"]] + j["args"]
        log(f"開始: {j['name']}  (目安 約{j['est_min']}分)\n    {' '.join(cmd)}", args.log)
        t0 = time.time()
        try:
            r = subprocess.run(cmd, env=env)
            ok = (r.returncode == 0)
        except Exception as e:  # noqa
            log(f"実行エラー: {e}", args.log)
            ok = False
        dt = (time.time() - t0) / 60
        if ok:
            os.makedirs(j["out"], exist_ok=True)
            open(marker, "w").close()
            log(f"完了: {j['name']} ({dt:.1f}分)", args.log)
        else:
            log(f"失敗: {j['name']} ({dt:.1f}分)。次に進みます", args.log)
        results.append((j["name"], ok, dt))

    log("全部終わりました: " + ", ".join(f"{n}={'OK' if ok else 'NG'}({dt:.0f}分)" for n, ok, dt in results),
        args.log)


if __name__ == "__main__":
    main()
