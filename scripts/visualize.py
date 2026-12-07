"""
Visualise — Render a genome navigating a map
==============================================
Loads a saved genome and replays it on a given map with Pygame rendering.

Usage
-----
    python scripts/visualize.py --genome output/train/champion_genome.pkl --map data/maps/test/level_4/map_200000.json

Nếu không có --config, dùng neat_config.ini nằm cạnh file genome (runner lưu sẵn),
nếu không có thì configs/neat_recurrent.ini. Kiểu mạng (hồi quy hay truyền thẳng)
suy ra từ feed_forward của config (lỗi L21); --recurrent / --no-recurrent để ép.
"""

import argparse
import json
import sys
import time
from pathlib import Path

# Cho phép chạy "python scripts/visualize.py" từ thư mục gốc dự án
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.env.robot_env import RobotNavEnv
from src.neat_engine.parallel import load_genome, make_policy, neat_policy_spec


def main():
    from src.console import utf8_stdout
    utf8_stdout()
    parser = argparse.ArgumentParser(description="Visualise NEAT agent")
    parser.add_argument("--genome", type=str, required=True)
    parser.add_argument("--map", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--recurrent", dest="recurrent", action="store_true", default=None)
    parser.add_argument("--no-recurrent", dest="recurrent", action="store_false")
    args = parser.parse_args()

    # Load genome
    genome = load_genome(args.genome)

    config_path = args.config
    if config_path is None:
        beside = Path(args.genome).with_name("neat_config.ini")
        config_path = str(beside) if beside.exists() else "configs/neat_recurrent.ini"

    # Create network: dựng như phần chấm (parallel.make_policy); kiểu mạng suy từ feed_forward của config (L21)
    spec, _ = neat_policy_spec(genome, config_path, args.recurrent)
    net = make_policy(spec)

    # Load map
    with open(args.map, "r", encoding="utf-8") as f:
        map_data = json.load(f)

    # Run with rendering
    env = RobotNavEnv(map_data=map_data, render_mode="human")
    obs, _ = env.reset()

    if hasattr(net, "reset"):       # mạng hồi quy: xóa trạng thái đầu lượt
        net.reset()

    terminated = truncated = False
    while not (terminated or truncated):
        action = np.array(net.activate(obs.tolist()), dtype=np.float32)
        obs, _, terminated, truncated, info = env.step(action)
        env.render()
        time.sleep(0.05)

    status = "GOAL" if info["is_success"] else ("COLLISION" if info["is_collision"] else "TIMEOUT")
    print(f"\nResult: {status}  |  Steps: {info['steps']}  |  Dist: {info['dist_to_goal']:.2f} m")

    time.sleep(2)
    env.close()


if __name__ == "__main__":
    main()
