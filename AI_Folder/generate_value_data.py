"""
generate_value_data.py

「局面 → 最終的な勝敗」を予測するネットワーク(価値予測)の学習用データを作る。
バックプロパゲーションとPCの比較実験で、同じデータを両方に使うためのもの。

  各局面: 手番視点の盤面(2, 8, 8)。チャンネル0=自分の石、チャンネル1=相手の石
  ラベル: その局面で打つ側から見た、最終結果(+1=勝ち, 0=引き分け, -1=負け)

  対局の作り方:
    - agent-ratio の割合のゲームは、学習済みAIの自己対戦(ゲームごとにランダムな手の確率εを
      eps-min〜eps-max から選ぶ。多様な局面を作るため)
    - 残りのゲームは、ランダム同士の対戦

  分割は「ゲーム単位」で行う(学習/検証/テスト)。
  同じ対局の局面はとても似ているので、局面単位で分けると、テストに学習データとほぼ同じ
  局面が混ざって、精度が高く出すぎてしまう。

使い方:
  python generate_value_data.py                          # 学習済みAI50% + ランダム50%
  python generate_value_data.py --agent-ratio 0          # ランダム対戦のみ(PyTorch不要)
  python generate_value_data.py --games 10000 --out value_data.npz

注意: 開始局面など、序盤の局面は何度も登場し、結果もゲームごとに違う。
      序盤ほど正解率が上がらないのは、このデータの性質による(ノイズ)。
"""

import argparse
import json
import random
import time

import numpy as np

from standard_othello_env import OthelloEnv, BOARD_SIZE, BLACK, WHITE


def random_policy(env):
    return random.choice(env.legal_actions())


def play_and_record(env, choose_action):
    """
    1ゲームを最後まで打ち、各局面(打つ直前、手番視点)を記録して、最終結果でラベル付けする。
    戻り値: (状態 (n,2,8,8) uint8, ラベル (n,) int8, 手数 (n,) int8)
    """
    env.reset()
    states, players, plies = [], [], []
    ply = 0
    while not env.done: #試合を最後まで回す
        states.append(env.get_state().astype(np.uint8)) #盤面の状態の 2channel を保存
        players.append(env.current_player) #どちらの手かを保存
        plies.append(ply) #何手目かを保存
        env.step(choose_action(env)) 
        ply += 1

    black = int(np.sum(env.board == BLACK))
    white = int(np.sum(env.board == WHITE))
    if black > white:
        winner = BLACK
    elif white > black:
        winner = WHITE
    else:
        winner = 0

    # 各局面で打つ側から見た結果。パスで同じ側が続く場合も、players に記録済みなので正しく扱える
    labels = np.array([0 if winner == 0 else (1 if p == winner else -1) for p in players],
                      dtype=np.int8) #それぞれの手に対して、最終的な勝敗をラベル付け
    return np.stack(states), labels, np.array(plies, dtype=np.int8)


def split_games(num_games, train_ratio, val_ratio): #5000試合から、学習データ(8割)、検証データ(1割)、評価データ(1割)に分ける。
    """ゲーム番号をシャッフルして、学習/検証/テストに分ける。"""
    order = np.random.permutation(num_games)
    n_train = int(num_games * train_ratio)
    n_val = int(num_games * val_ratio)
    return order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]


def stone_count_baseline(x, y, ply):
    """
    単純な基準: 「石数が多いほうが勝つ」と予測した場合の正解率(引き分けのラベルは除く)。
    石数が同じ(差0)のときは、便宜上「勝ち」と予測する。
    ネットワークがこれを上回って初めて、石数以上の何かを学んだと言える。
    """
    my = x[:, 0].sum(axis=(1, 2)).astype(np.int32)
    opp = x[:, 1].sum(axis=(1, 2)).astype(np.int32)
    pred = np.where(my - opp >= 0, 1, -1)
    mask = y != 0 #引き分けデータを除外(引き分けの部分だけFalseが入る)
    print("  石数による単純な予測の正解率(引き分けを除く):")
    print(f"    全体: {np.mean(pred[mask] == y[mask]):.3f}  (n={int(mask.sum())})") #正解ラベルとの比較を行い、正解率を表示
    for lo, hi in [(0, 15), (15, 30), (30, 45), (45, 60)]:
        m = mask & (ply >= lo) & (ply < hi)
        if m.sum() > 0:
            print(f"    {lo:>2}〜{hi - 1:>2}手目: {np.mean(pred[m] == y[m]):.3f}  (n={int(m.sum())})")


def label_distribution(y): #勝敗ラベルを受け取り、勝利数を返す
    n = len(y)
    return f"勝ち {np.mean(y == 1):.3f} / 引分 {np.mean(y == 0):.3f} / 負け {np.mean(y == -1):.3f} (n={n})"


def parse_args():
    p = argparse.ArgumentParser(description="価値予測用データの生成")
    p.add_argument("--games", type=int, default=5000, help="生成するゲーム数")
    p.add_argument("--agent-ratio", type=float, default=0.5,
                   help="学習済みAIの自己対戦にするゲームの割合(0〜1)。0ならランダム対戦のみ")
    p.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    p.add_argument("--filters", type=int, default=64)
    p.add_argument("--conv-layers", type=int, default=4)
    p.add_argument("--eps-min", type=float, default=0.05)
    p.add_argument("--eps-max", type=float, default=0.5)
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="value_data.npz")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    model = None
    device = None
    select_action = None
    if args.agent_ratio > 0: #学習済みモデルを使う場合
        # PyTorchが必要になるのは、学習済みAIを使うときだけ
        import torch
        from evaluate_agent import load_model #学習済みモデルを返す関数
        from standard_dqn_train import select_action #ε-greedyで手を決める
        device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                              else ("cpu" if args.device == "auto" else args.device))
        model = load_model(args.checkpoint, args.filters, args.conv_layers, device)
        print(f"学習済みモデルを読み込みました: {args.checkpoint} (device={device})")

    env = OthelloEnv()
    game_states, game_labels, game_plies = [], [], []
    n_agent_games = 0
    t0 = time.time()

    for g in range(args.games): #ゲームを回す
        if model is not None and random.random() < args.agent_ratio: #1/2の確率で、学習済みモデルによって手を決める
            eps = random.uniform(args.eps_min, args.eps_max) #ε-greedyの確率を変化させる
            choose = lambda e, eps=eps: select_action(model, e, eps, device) #打つ手を決める
            n_agent_games += 1 #手を打った数
        else:
            choose = random_policy #ランダムモデルによって手を決める
        s, y, ply = play_and_record(env, choose) #石を打ったことによる盤面、その手の最終的な勝敗、何手目、の情報を返す
        game_states.append(s) #盤面のデータ
        game_labels.append(y) #その盤面の勝敗
        game_plies.append(ply) #それらのデータが何手目であるか
        if (g + 1) % 1000 == 0: #1000ゲームずつ時間を表示
            print(f"  {g + 1}/{args.games}ゲーム生成 ({time.time() - t0:.0f}秒)")

    train_idx, val_idx, test_idx = split_games(args.games, args.train_ratio, args.val_ratio) #試合を、学習データ(8割)、検証データ(1割)、評価データ(1割)に分ける。

    def gather(idx):
        x = np.concatenate([game_states[i] for i in idx]) #指定ゲーム数のデータを取り出して、それらを連結する。
        y = np.concatenate([game_labels[i] for i in idx]) #勝敗のラベル
        ply = np.concatenate([game_plies[i] for i in idx])
        gid = np.concatenate([np.full(len(game_labels[i]), i, dtype=np.int32) for i in idx]) #それぞれの試合の長さを保存
        return x, y, ply, gid

    data = {}
    for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]: #train, train_idx -> val, val_idx -> test, test_idxの順で取り出される
        x, y, ply, gid = gather(idx) #学習、評価、テストの順に、データを取り出す
        data[f"x_{name}"], data[f"y_{name}"] = x, y
        data[f"ply_{name}"], data[f"game_{name}"] = ply, gid
        print(f"\n[{name}] {len(idx)}ゲーム / {len(y)}局面") #それぞれ振り分けたデータの長さを表示
        print(f"  ラベルの内訳: {label_distribution(y)}") #勝敗数を表示

    print("\n[test] の基準値") 
    stone_count_baseline(data["x_test"], data["y_test"], data["ply_test"]) #予測のベースライン作成。単純に、石が多い方を勝利予想とする

    meta = {"args": vars(args), "agent_games": n_agent_games,
            "shapes": {k: list(v.shape) for k, v in data.items()}} #argsを辞書として保存、打った手の数、ゲームデータ、の辞書(meta)
    np.savez_compressed(args.out, meta=np.array(json.dumps(meta, ensure_ascii=False)), **data) #meta, data を保存
    print(f"\n保存しました: {args.out}")


if __name__ == "__main__":
    main()
