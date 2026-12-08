"""
...........
evaluate_agent.py

学習済みモデルを、複数のタイプの相手と多数回対戦させて、強さを測り直す。
学習中の評価(100ゲーム)よりゲーム数を増やすことで、誤差を小さくする。

  相手の種類:
    random      : ランダムに合法手を打つ
    greedy      : 一度に最も多くの石を返せる手を打つ(同数ならランダム)
    positional  : 盤面の位置ごとの重み表(角が高く、角の隣が低い)が最大の手を打つ

  参考として、ランダムに打つエージェント自身が各相手にどれだけ勝てるかも測る。
  (「相手がどれくらい強いか」の目安になる)

  勝率には、ウィルソン法による95%信頼区間を付ける。

使い方:
  python evaluate_agent.py
  python evaluate_agent.py --checkpoints checkpoints/best.pt checkpoints/latest.pt --games 1000

注意: --filters / --conv-layers は、学習時の設定と同じ値にすること(既定は64と4)。
"""

import argparse
import csv
import math
import os
import random
import time

import numpy as np
import torch

from standard_othello_env import OthelloEnv, BOARD_SIZE, BLACK, WHITE
from standard_cnn_model import OthelloCNN
from standard_dqn_train import select_action

# 位置ごとの重み表。オセロの簡易な評価として広く使われている形(角が高く、角の隣が低い)。(Hickendorff et al., 2010)
POSITION_WEIGHTS = np.array([
    [100, -20, 10,  5,  5, 10, -20, 100],
    [-20, -50, -2, -2, -2, -2, -50, -20],
    [ 10,  -2, -1, -1, -1, -1,  -2,  10],
    [  5,  -2, -1, -1, -1, -1,  -2,   5],
    [  5,  -2, -1, -1, -1, -1,  -2,   5],
    [ 10,  -2, -1, -1, -1, -1,  -2,  10],
    [-20, -50, -2, -2, -2, -2, -50, -20],
    [100, -20, 10,  5,  5, 10, -20, 100],
])


# =====================================================================
# 相手(プレイヤー)の定義。どれも env を受け取って、行動(0〜63)を返す関数
# =====================================================================
def random_player(env): #標準。
    return random.choice(env.legal_actions())


def greedy_player(env):
    """一度に最も多くの石を返せる手を選ぶ。同数ならランダム。"""
    player = env.current_player
    best_n, best_actions = -1, []
    for a in env.legal_actions(): #おける位置を返す
        row, col = divmod(a, BOARD_SIZE) #商と余りを代入
        n = len(env._get_flips(row, col, player))  # 裏返す石の位置を返してその長さを調べる
        if n > best_n:
            best_n, best_actions = n, [a]
        elif n == best_n:
            best_actions.append(a)
    return random.choice(best_actions) #同じ個数返すなら、ランダムに一つの位置を返す


def positional_player(env):
    """位置の重み表が最大のマスを選ぶ。同点ならランダム。"""
    best_w, best_actions = None, []
    for a in env.legal_actions():
        row, col = divmod(a, BOARD_SIZE) #商と余りを代入
        w = POSITION_WEIGHTS[row][col] #重み表から数字を取り出す
        if best_w is None or w > best_w:
            best_w, best_actions = w, [a]
        elif w == best_w:
            best_actions.append(a)
    return random.choice(best_actions) #最も重みの大きい位置を返す


# =====================================================================
# 対戦と集計
# =====================================================================
def play_match(agent, opponent, num_games, seed): #実際に試合を行い、勝敗についても結果を出力する
    """
    agent と opponent を num_games 回対戦させ、(勝ち, 引き分け, 負け)の回数を返す。
    agent は、黒番と白番を交互に担当する。
    seed を毎回そろえるので、同じ相手に対しては、乱数の流れが同じになる。
    """
    random.seed(seed)
    env = OthelloEnv()
    wins = draws = losses = 0
    for g in range(num_games):
        agent_color = BLACK if g % 2 == 0 else WHITE #一ゲームごとに先攻後攻交替
        env.reset() #ゲームリセット
        while not env.done: #ゲーム終了まで
            if env.current_player == agent_color:
                action = agent(env)
            else:
                action = opponent(env)
            env.step(action) #石を置いてゲームを進める

        black = int(np.sum(env.board == BLACK))
        white = int(np.sum(env.board == WHITE))
        margin = (black - white) * agent_color  # agent側から見た石数の差
        if margin > 0:
            wins += 1
        elif margin < 0:
            losses += 1
        else:
            draws += 1
    return wins, draws, losses #評価


def wilson_interval(wins, n, z=1.96): #真の値がその区間に存在する確率
    """勝率の信頼区間(ウィルソン法)。95%なら z=1.96。"""
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def load_model(path, filters, conv_layers, device): #学習済みのモデルパラメータを用いて、勝率を調べる
    """best.pt(重みのみ)でも latest.pt(辞書)でも読み込めるようにしてある。"""
    model = OthelloCNN(board_size=BOARD_SIZE, in_channels=2,
                       num_filters=filters, num_conv_layers=conv_layers).to(device)
    ckpt = torch.load(path, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model #学習済みのモデルを返す


def parse_args():
    p = argparse.ArgumentParser(description="学習済みオセロAIの再評価")
    p.add_argument("--checkpoints", nargs="+",
                   default=["checkpoints/best.pt", "checkpoints/latest.pt"])
    p.add_argument("--games", type=int, default=1000, help="1つの相手あたりの対戦数")
    p.add_argument("--filters", type=int, default=64)
    p.add_argument("--conv-layers", type=int, default=4)
    p.add_argument("--device", type=str, default="auto", help="auto / cpu / cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="evaluation_results.csv")
    p.add_argument("--no-random-agent", action="store_true",
                   help="参考用のランダムエージェントの行を省く")
    return p.parse_args()


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"使用デバイス: {device} / 1つの相手あたり {args.games} ゲーム")

    opponents = [
        ("random", random_player),
        ("greedy", greedy_player),
        ("positional", positional_player),
    ]

    agents = []
    if not args.no_random_agent: #ランダム相手も評価
        agents.append(("random_agent(reference)", random_player))
    for path in args.checkpoints: #学習済みのパラメータを読み込む
        if not os.path.exists(path):
            print(f"[警告] {path} が見つからないので飛ばします")
            continue
        model = load_model(path, args.filters, args.conv_layers, device)
        agents.append((path, lambda env, m=model: select_action(m, env, 0.0, device))) #ε-greedyで手を決める。ε = 0.0
        #agentsには、ランダムに手を決めるモデルと、学習済みモデルが含まれている。
    if not agents:
        print("評価するエージェントがありません。")
        return

    rows = []
    print(f"\n{'agent':<28}{'opponent':<12}{'win':>7}{'draw':>7}{'loss':>7}   win-rate (95% CI)") #表の見出し作成
    for agent_name, agent_fn in agents:
        for opp_name, opp_fn in opponents:
            t0 = time.time()
            wins, draws, losses = play_match(agent_fn, opp_fn, args.games, args.seed)
            n = args.games
            lo, hi = wilson_interval(wins, n) #信頼区間評価
            rows.append([agent_name, opp_name, n, wins, draws, losses,
                         wins / n, draws / n, losses / n, lo, hi])
            print(f"{agent_name:<28}{opp_name:<12}{wins / n:>7.3f}{draws / n:>7.3f}{losses / n:>7.3f}"
                  f"   {wins / n:.3f} ({lo:.3f}-{hi:.3f})  [{time.time() - t0:.0f}s]") #結果書き出し

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["agent", "opponent", "games", "wins", "draws", "losses",
                         "win_rate", "draw_rate", "loss_rate", "ci_low", "ci_high"])
        writer.writerows(rows)
    print(f"\n結果を保存しました: {args.out}")


if __name__ == "__main__":
    main()
