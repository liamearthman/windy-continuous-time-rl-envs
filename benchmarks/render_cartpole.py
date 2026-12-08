"""
Render a windy cart-pole rollout to an animated GIF.

Draws with matplotlib rather than the env's built-in pygame render(), for two
reasons: pygame is not installed in this venv, and drawing here lets the frame
carry the physics that matters -- elapsed time, pole angle against the +/-12 deg
termination limit, cart position against the +/-2.4 track limit, and the force
being applied. A bare animation of a falling pole tells you very little; the
annotated one shows whether the controller is working or the wind is winning.

Geometry note: `length` on the env is the pole's HALF-length (0.5), so the pole
drawn here is 2*length long, and theta is measured from upright.

The state layout is (x, theta, p_x, p_theta) -- positions then momenta -- so the
pole angle is state[1]. (The env's own render() used to read state[2], which is
p_x; that is fixed now, but it is the kind of thing worth restating.)

Run from the repository root with python -m benchmarks.render_cartpole --help.
"""

from __future__ import annotations

import argparse
import math
import os
from collections import deque
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import imageio.v2 as imageio

os.environ.setdefault("MUJOCO_GL", "disable")

from environment.cartpole import CartPoleEnv

INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
C_CART, C_POLE, C_LIMIT = "#2a78d6", "#eb6834", "#c9c8c3"
C_WIND = "#1baf7a"   # third hue, separable from cart/pole for colour-vision too


def build_policy(args, env):
    """A callable obs -> force. Either a checkpoint, or a scripted baseline."""
    if args.model:
        from common.utils import load_ct_hyperparams_from_table
        from benchmarks.eval_control_metrics import load_ct_policy
        _, _, model_kwargs, algo_kwargs, _ = load_ct_hyperparams_from_table(
            algo=args.algo, env_id="cartpole", mode=args.mode,
            hyperparams_dir=args.hyperparams_dir)
        pol = load_ct_policy(args.algo, env, model_kwargs, algo_kwargs, args.model)
        return lambda obs: float(np.asarray(pol(obs)).reshape(-1)[0]), "ct_sac"
    if args.policy == "random":
        rng = np.random.default_rng(args.seed)
        return (lambda obs: float(rng.uniform(-env.max_force, env.max_force)),
                "random force")
    return lambda obs: 0.0, "no control (u=0)"


def draw(ax, env, x, theta, t, force, label, wind, w_now=0.0, w_sig=1.0, trace=()):
    """One frame: track, cart, pole, limits, and the numbers behind them.

    w_now is the REALIZED wind from the last step, as the angular velocity it
    imparted (rad/s); w_sig is that quantity's 1-sigma scale. Showing the
    realization rather than only sigma matters because the wind is what the
    controller is actually reacting to on any given frame.
    """
    ax.clear()
    ax.set_facecolor(SURFACE)
    L = 2 * env.length                      # `length` is the HALF-length
    xlim, cart_w, cart_h = 3.0, 0.5, 0.25

    # Track, and the cart-position limits that end the episode.
    ax.plot([-xlim, xlim], [0, 0], color=MUTED, lw=1.2, zorder=1)
    for lim in (-env.x_threshold, env.x_threshold):
        ax.plot([lim, lim], [-0.15, 0.15], color=C_LIMIT, lw=2.5, zorder=1)

    # The +/-12 deg wedge the pole has to stay inside, drawn from the cart's pivot.
    thr = env.theta_threshold_radians
    for s in (-1, 1):
        ax.plot([x, x + s * L * math.sin(thr)], [cart_h, cart_h + L * math.cos(thr)],
                color=C_LIMIT, lw=1.0, ls="--", zorder=2)

    ax.add_patch(Rectangle((x - cart_w / 2, 0), cart_w, cart_h,
                           facecolor=C_CART, edgecolor=INK, lw=1.0, zorder=4))
    # theta from upright: tip is (x + L sin, cart_h + L cos).
    ax.plot([x, x + L * math.sin(theta)], [cart_h, cart_h + L * math.cos(theta)],
            color=C_POLE, lw=5, solid_capstyle="round", zorder=5)
    ax.plot([x], [cart_h], "o", color=INK, ms=5, zorder=6)

    # Force arrow on the cart, scaled to the torque limit.
    if abs(force) > 1e-6:
        ax.arrow(x, cart_h / 2, 0.6 * force / env.max_force, 0,
                 head_width=0.07, head_length=0.06, fc=INK, ec=INK,
                 length_includes_head=True, zorder=7)

    # --- realized wind -------------------------------------------------------
    # Arrow at the pole tip pointing the way the gust is pushing, scaled against
    # 3 sigma so a typical gust is clearly visible and an extreme one saturates.
    tipx, tipy = x + L * math.sin(theta), cart_h + L * math.cos(theta)
    frac = 0.0 if w_sig <= 0 else max(-1.0, min(1.0, w_now / (3 * w_sig)))
    if abs(frac) > 0.02:
        ax.arrow(tipx, tipy + 0.10, 0.5 * frac, 0, head_width=0.05,
                 head_length=0.05, fc=C_WIND, ec=C_WIND,
                 length_includes_head=True, zorder=8)
    ax.text(tipx, tipy + 0.20, "wind", fontsize=8, color=C_WIND, ha="center",
            va="bottom", zorder=8)

    # Rolling trace, so the wind reads as a fluctuating process rather than a
    # single number that happens to change. Drawn in axes coordinates.
    if len(trace) > 1:
        tw, th_, tx0, ty0 = 1.5, 0.22, -xlim + 0.15, -0.28
        n = len(trace)
        xsp = np.linspace(tx0, tx0 + tw, n)
        sc = max(3 * w_sig, 1e-12)
        ysp = ty0 + th_ / 2 * np.clip(np.asarray(trace) / sc, -1, 1)
        ax.plot([tx0, tx0 + tw], [ty0, ty0], color=C_LIMIT, lw=0.8, zorder=3)
        ax.plot(xsp, ysp, color=C_WIND, lw=1.0, zorder=4)
        ax.text(tx0 + tw + 0.08, ty0, "recent gusts ($\\pm3\\sigma$)", fontsize=8,
                color=MUTED, va="center", zorder=4)

    over = abs(theta) > thr
    ax.text(-xlim, 1.60, label, fontsize=12, color=INK, va="top")
    ax.text(-xlim, 1.44, wind, fontsize=9, color=MUTED, va="top")
    ax.text(-xlim, 1.30,
            f"gust now  {w_now:+.4f} rad/s   ({w_now / w_sig if w_sig > 0 else 0:+.1f}$\\sigma$)",
            fontsize=9, color=C_WIND, va="top", family="monospace")
    ax.text(xlim, 1.60, f"t = {t:5.2f} s", fontsize=10, color=MUTED,
            va="top", ha="right", family="monospace")
    ax.text(xlim, 1.44,
            f"theta = {math.degrees(theta):+6.1f} deg"
            f"{'   OUT' if over else ''}",
            fontsize=10, color=C_POLE if over else MUTED, va="top", ha="right",
            family="monospace")
    ax.text(xlim, 1.30, f"x = {x:+5.2f} m   F = {force:+6.2f} N", fontsize=10,
            color=MUTED, va="top", ha="right", family="monospace")

    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-0.45, 1.7)
    ax.set_aspect("equal")
    ax.axis("off")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None, help="checkpoint (.pth); omit for a baseline")
    p.add_argument("--policy", default="zero", choices=("zero", "random"),
                   help="baseline used when --model is not given")
    p.add_argument("--algo", default="ct_sac")
    p.add_argument("--mode", default="top")
    p.add_argument("--hyperparams_dir", default="benchmarks/hyperparams")
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--obs_window", type=int, default=16)
    p.add_argument("--sigma_gust", type=float, default=0.002)
    p.add_argument("--sigma_turb", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stride", type=int, default=4,
                   help="render every Nth step (dt=0.01 x stride 4 -> 25 fps real time)")
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--trace_len", type=int, default=120,
                   help="gusts kept in the rolling wind trace")
    p.add_argument("--hold_end", type=int, default=12,
                   help="repeat the final frame this many times, so the end is visible")
    p.add_argument("--out", default="figures/cartpole.gif")
    args = p.parse_args()

    env = CartPoleEnv(dt=args.dt, max_steps=args.max_steps, obs_window=args.obs_window,
                      sigma_gust=args.sigma_gust, sigma_turb=args.sigma_turb)
    obs, _ = env.reset(seed=args.seed)
    policy, label = build_policy(args, env)
    wind = f"$\\sigma_{{gust}}$={args.sigma_gust}, $\\sigma_{{turb}}$={args.sigma_turb}"

    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=100)
    fig.patch.set_facecolor(SURFACE)
    frames = []
    force = 0.0
    steps = 0
    w_now, w_sig = 0.0, env.wind_sigma_delta_thetadot()
    trace = deque(maxlen=args.trace_len)
    for k in range(args.max_steps):
        x, theta = float(env.state[0]), float(env.state[1])
        if k % args.stride == 0:
            draw(ax, env, x, theta, env.cur_t, force, label, wind,
                 w_now, w_sig, list(trace))
            fig.canvas.draw()
            frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        force = float(np.clip(policy(obs), -env.max_force, env.max_force))
        obs, _, term, trunc, _ = env.step(np.array([force], dtype=np.float32))
        # Read the gust the integrator actually drew for this step.
        w_now = env.wind_delta_thetadot()
        w_sig = env.wind_sigma_delta_thetadot()
        trace.append(w_now)
        steps = k + 1
        if term or trunc:
            break

    # Final frame, held so the outcome is readable rather than a single flash.
    x, theta = float(env.state[0]), float(env.state[1])
    draw(ax, env, x, theta, env.cur_t, force, label, wind, w_now, w_sig, list(trace))
    fig.canvas.draw()
    last = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    frames.extend([last] * args.hold_end)
    plt.close(fig)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(args.out, frames, fps=args.fps, loop=0)
    print(f"[render_cartpole] {label}: survived {steps} steps "
          f"({steps * args.dt:.2f} s), {len(frames)} frames -> {args.out}")


if __name__ == "__main__":
    main()
