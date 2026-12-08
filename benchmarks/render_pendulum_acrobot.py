"""Animate a saved ct-rl pendulum or acrobot policy. Run from the ct-rl repo root."""

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "disable")

from PIL import Image, ImageDraw, ImageFont
from benchmarks.eval_control_metrics import load_ct_policy
from benchmarks.run_ct_rl import make_ct_env
from common.utils import load_ct_hyperparams_from_table


TITLES = {"windypendulum": "Windy pendulum", "pendulum": "Pendulum", "acrobot": "Windy acrobot"}
FONT = ImageFont.load_default(size=17)


def frame(env, name, torque, policy_name):
    image = Image.new("RGB", (460, 360), "#fafafa")
    draw = ImageDraw.Draw(image)
    draw.text((16, 12), f"{TITLES[name]}  |  {policy_name}", font=FONT, fill="#152135")
    draw.text((16, 36), f"t = {env.cur_t:.2f} s     torque = {torque:+.2f} N·m", font=FONT, fill="#405166")
    pivot = (230, 195)
    if name == "acrobot":
        a, b = env.state[:2]
        angles = [a, a + b]
        scale = 69
        bar = pivot[1] - scale
        draw.line((50, bar, 410, bar), fill="#9aa9b9", width=2)
        draw.text((52, bar - 21), "goal height", font=FONT, fill="#617285")
    else:
        angles = [env._theta]
        scale = 112
        draw.line((pivot[0], pivot[1] - scale, *pivot), fill="#b9c3cb", width=2)
        draw.text((pivot[0] + 8, pivot[1] - scale - 12), "upright", font=FONT, fill="#617285")
    for angle, color in zip(angles, ["#2672a5", "#c85920"]):
        x, y = pivot
        tip = (x + scale * math.sin(angle), y + scale * math.cos(angle))
        draw.line((pivot, tip), fill=color, width=7)
        draw.circle(pivot, 5, fill="#152135")
        pivot = tip
    draw.circle(pivot, 7, fill=color)
    return image.convert("P", palette=Image.Palette.ADAPTIVE, colors=64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("env", choices=TITLES)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--model", type=Path, help="CT-SAC checkpoint. Omit for a zero-torque rollout.")
    parser.add_argument("--obs_window", type=int, help="Match the checkpoint observation history.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    _, options, model, algo, _ = load_ct_hyperparams_from_table(
        algo="ct_sac", env_id=args.env, mode="top", hyperparams_dir="benchmarks/hyperparams"
    )
    if args.obs_window is not None:
        options["obs_window"] = args.obs_window
    env = make_ct_env(args.env, args.seed, options)
    policy = None
    if args.model is not None:
        policy = load_ct_policy("ct_sac", env, model, algo, args.model)
    label = "CT-SAC" if policy else "zero torque"
    obs, _ = env.reset(seed=args.seed)
    frames = [frame(env, args.env, 0, label)]
    stride = 5
    for i in range(1, env.max_steps + 1):
        action = policy(obs).reshape(-1) if policy else [0.0]
        obs, _, terminated, truncated, _ = env.step(action)
        if i % stride == 0 or terminated or truncated:
            frames.append(frame(env, args.env, float(action[0]), label))
        if terminated or truncated:
            break
    out = args.out or Path("previews") / f"{args.env}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], loop=0,
                   duration=round(1000 * stride * env.dt))
    print(f"{out} | {env.cur_t:.2f} s | {len(frames)} frames | terminated={terminated}")
    env.close()


if __name__ == "__main__":
    main()
