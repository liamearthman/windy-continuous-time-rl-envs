# Continuous-Time Reinforcement Learning (CT-RL)

This repository contains implementations of CT-SAC and CT-TD3 and benchmarks for other Continuous-Time Reinforcement Learning (CT-RL) algorithms together standard Discrete-Time RL baselines. It includes environments for control tasks (DeepMind Control Suite) and financial trading.

## Quickstart for cart-pole, pendulum, and acrobot

Use these IDs with the continuous-time runner, `benchmarks.run_ct_rl`.

| Environment ID | Control task | What to look for in a replay |
| --- | --- | --- |
| `cartpole` | Push the cart to balance the pole under wind. | The dashed lines mark ±12° from upright. The arrow at the pole tip shows the wind kick and the arrow on the cart shows the applied force. |
| `windypendulum` | Apply torque to stabilize a single pendulum under gusts and speed-dependent turbulence. | The saved policy starts near upright (θ = π). Watch how it corrects deviations from the upright line. |
| `pendulum` | Stabilize the same upright target with deterministic dynamics. | Use the same reset seed as the windy replay to compare the two saved policies. |
| `acrobot` | Swing up a two-link arm using elbow torque. Wind acts on the unactuated shoulder. | The episode ends when the tip clears the horizontal goal line or the time limit expires. |

### Set up the download

Unzip the GitHub download (or clone the repository), then open a terminal in the folder containing this README and `requirements.txt`. Create a Python 3.11 environment and install the dependencies once:

```sh
conda create -n ct-rl python=3.11
conda activate ct-rl
python -m pip install -r requirements.txt
```

An existing Python 3.11 virtual environment also works. Run the following commands from the same folder with that environment active.

### Watch the saved CT-SAC policies

The download includes three example checkpoints under [benchmarks/checkpoints](benchmarks/checkpoints) and a deterministic pendulum checkpoint under `save_seeds/`. Each command creates a looping GIF in `previews/`. Open the GIF in a web browser to play it.

```sh
python -m benchmarks.render_cartpole --model benchmarks/checkpoints/cartpole.pth --seed 0 --out previews/cartpole.gif
python -m benchmarks.render_pendulum_acrobot windypendulum --model benchmarks/checkpoints/windypendulum.pth
python -m benchmarks.render_pendulum_acrobot acrobot --model benchmarks/checkpoints/acrobot.pth
python -m benchmarks.render_pendulum_acrobot pendulum --model save_seeds/ct_sac/pendulum/top/seed_0/dt_0_01_maxs_1000_2026-06-21_17-28-46/final_model.pth
```

The cart-pole example uses the 300,000-step checkpoint, with every fourth simulation step rendered at 25 fps. The windy-pendulum example uses a 25-frame observation history, gust strength 0.1, turbulence 0.05, and the v1 reward. The acrobot example uses a 16-frame history and an elbow torque limit of 1.0. Its replay can reach the time limit before the tip clears the goal.

### Compare with zero control

Omit `--model` to replay the same initial condition and wind seed with zero force or torque. Use a second output filename to keep both versions.

```sh
python -m benchmarks.render_cartpole --seed 0 --out previews/cartpole-zero.gif
python -m benchmarks.render_pendulum_acrobot windypendulum --seed 3 --out previews/windypendulum-zero.gif
python -m benchmarks.render_pendulum_acrobot acrobot --seed 3 --out previews/acrobot-zero.gif
```

For cart-pole, change `--sigma_gust` for the baseline disturbance and `--sigma_turb` for the speed-dependent disturbance. Set both to zero for calm conditions.

### Compare Energy–Casimir, IDA-PBC, and CT-SAC

Choose the controller for the task you want to run. The single pendulum accepts torque at its pivot, the cart-pole accepts force on the cart, and the acrobot accepts torque at its elbow. Each analytic law uses the dynamics of its own plant.

| Task | Analytic controllers | Other comparisons |
| --- | --- | --- |
| `pendulum`, `windypendulum` | Energy–Casimir and pendulum IDA-PBC (example below) | CT-SAC and zero torque |
| `cartpole` | Cart-pole IDA-PBC in the local research checkout | CT-SAC and zero force |
| `acrobot` | This checkout has no acrobot-specific Energy–Casimir or IDA-PBC implementation. | CT-SAC and zero elbow torque |

#### Single-pendulum comparison from a GitHub download

The following example runs with the repository dependencies and no checkpoint. From the repository root, paste it into Python or save it as `compare_pendulum.py` and run `python compare_pendulum.py`. It uses the repository’s [IDA-PBC law and closed-loop simulator](inverse_problem/control.py) and defines the stateful Energy–Casimir law inline. Each policy starts 0.3 radians from upright with zero momentum and receives the same sequence of wind draws.

```python
from math import pi, remainder
from inverse_problem.control import IDAPBC, run_closed_loop
from inverse_problem.pendulum import Params

plant = Params.from_physical(m=1, L=1, g=9.81, b_base=0.3, b_amp=0.5,
                             sigma_gust=0.1, sigma_turb=0.05)
initial = (pi + 0.3, 0.0)  # (angle, angular momentum)
dt = 0.01

def energy_casimir(initial_angle):
    xi = remainder(initial_angle - pi, 2 * pi)

    def torque(state):
        nonlocal xi
        angle, momentum = state
        omega = momentum / plant.inertia
        error = remainder(angle - pi, 2 * pi)
        u = -15.0 * xi - 2.0 * omega
        xi += dt * (omega + 5.0 * (error - xi))
        return u

    return torque

policies = {
    "Energy–Casimir": energy_casimir(initial[0]),
    "IDA-PBC": IDAPBC(plant).act,
    "Zero torque": lambda state: 0.0,
}
for name, policy in policies.items():
    result = run_closed_loop(policy, plant, initial, dt=dt, n_steps=1000, seed=3)
    print(name, result.summary())
```

Read the final angular error alongside the control effort (the time integral of squared torque). Set both wind coefficients to zero for a calm run. For a new episode, construct the Energy–Casimir policy again to reset its internal state. The analytic laws have access to angle and momentum. The bundled CT-SAC policies receive a history of position measurements, so sensor access differs even with the same reset seed.

#### Plot comparisons in the local research checkout

These commands use the comparison helper installed at `~/ct-rl-previews/compare_controllers.py` on the development Mac. The helper and the `PHAST/` controller modules it imports live outside the GitHub download. Run from the checkout that contains the saved research checkpoints:

```sh
cd ~/ct-rl-local/ct-rl
compare="$HOME/ct-rl-previews/compare_controllers.py"

.venv/bin/python "$compare" windypendulum casimir ida-pbc --seed 3
.venv/bin/python "$compare" pendulum casimir ida-pbc --seed 3

.venv/bin/python "$compare" cartpole ida-pbc ct-sac zero --seed 0 \
  --model save_cartpole/ct_sac/cartpole/top/seed_0/*/*_300000_steps.pth

.venv/bin/python "$compare" acrobot ct-sac zero --seed 3 \
  --model save_acro/ct_sac/acrobot/top/seed_0/*/final_model.pth
```

To include the trained policy in the windy-pendulum plot, add `ct-sac` and pass `--model save_heun_g0.1_t0.05/ct_sac/windypendulum/top/seed_0/*/final_model.pth`. Each command writes `~/ct-rl-previews/<task>-controllers.png` with motion above and applied force or torque below. Acrobot’s motion panel shows tip height. Use `--out` to keep plots from different seeds.

### Train a new CT-SAC policy

For headless training of these custom tasks, set `MUJOCO_GL=disable` in the terminal first. Use `export MUJOCO_GL=disable` on macOS/Linux or `$env:MUJOCO_GL='disable'` in PowerShell. The GIF renderers set this automatically.

```sh
python -m benchmarks.run_ct_rl --algos ct_sac --env_id windypendulum --mode top --seed 0 --total_timesteps 200000 --log_root log_windy --save_root save_windy --n_eval_episodes 10
```

Substitute any environment ID from the table. The CT-SAC `top` presets match the observation dimensions of the bundled checkpoints. Use `--total_timesteps 5` to check startup and checkpoint saving. To watch your own run, pass its `final_model.pth` to the corresponding renderer with `--model`. If you trained with a different observation history, pass the same `--obs_window` to the renderer.

# What is different than original CT-RL
The main difference is that there is a custom implement pendulum environment, that uses strang-splitting for integration, so that we can compare ct-rl to PHAST on the same environment. You will find the environment in the environment directory, and there are added metrics capabilities for comparison. 

## Training

The repository provides two main entry points for training: one for Continuous-Time algorithms and one for Discrete-Time algorithms.

### Continuous-Time RL
To train a continuous-time algorithm (e.g., CT-SAC), use the `benchmarks.run_ct_rl` module:

```bash
python -m benchmarks.run_ct_rl --algos ct_sac --env_id cheetah-run --log_root log_test --save_root save_test --total_timesteps 80000
```

**Parameters:**
*   `--algos`: Comma-separated algorithm IDs, such as `ct_sac` or `ct_td3`.
*   `--env_id`: Use an ID from the quickstart, a DeepMind Control Suite task such as `cheetah-run`, or `trading`.
*   `--log_root`: Directory to store TensorBoard logs and CSV metrics.
*   `--save_root`: Directory to save trained models.
*   `--total_timesteps`: Total number of timesteps to train.

### Discrete-Time RL
To train a standard discrete-time algorithm (e.g., SAC) using Stable-Baselines3, use the `benchmarks.run_discrete_rl` module:

```bash
python -m benchmarks.run_discrete_rl --algo sac --env_id cheetah-run --log_root log_test --save_root save_test --total_timesteps 80000
```

**Parameters:**
*   `--algo`: The algorithm to use. Options: `sac`, `td3`, `ppo`, `trpo`.
*   `--env_id`: Select a task supported by the discrete runner, such as `cheetah-run`.

## Reproducing Results & Reporting

This repository includes a comprehensive evaluation pipeline to generate plots, tables, and statistical tests.

### Large Assets & Pre-trained Models

The `logs`, `saved_models`, and `data/trading/processed_data` asset folders are too large to be included directly in the repository. They are hosted on SwissTransfer via 2 different links. Because these links expire every month due to SwissTransfer's policy, they will be updated here frequently for reproducibility:

Link1: [https://www.swisstransfer.com/d/6579e0c9-ee61-4bba-a010-933d22ff242b](https://www.swisstransfer.com/d/6579e0c9-ee61-4bba-a010-933d22ff242b)

Link2: [https://www.swisstransfer.com/d/146de302-80a7-4b20-920c-e89474e030c2](https://www.swisstransfer.com/d/146de302-80a7-4b20-920c-e89474e030c2)

Password: icml2026

Please download from these SwissTransfer links the following folders `logs`, `saved_models`, and `data/trading/processed_data` in order to get train logs, saved checkpoints, and trading processed features. After that, please proceed to the below steps for reproducing our reports.

### Performance Report
To generate the full performance report from trained logs:

```bash
python -m evaluations.performance_report
```

This script will read from your log directories and produce the following in `out/final_reports`:
*   **RL Evaluation Plots**: Learning curves comparing algorithms.
*   **Ablation Table**: Analysis of top performing hyperparameters.
*   **Significance Testing**: Statistical analysis using Welch t-test and paired t-test.
*   **Runtime Analysis**: Execution time statistics.

**Hyperparameters:**
Detailed hyperparameter tuning spaces for each of the 5 environments and 8 algorithms (one file per algorithm) can be found in:
`out/final_report/hyperparam_spaces`

### Evaluation on Regular Settings
To evaluate the performance of models trained under irregular time settings when deployed in a regular time setting:

```bash
python -m evaluations.evaluation_on_regular
```

## Trading Environment Data

If using the `trading` environment, you need to download and preprocess the data first.

1.  **Download Data**: Use `data/trading/download_data.py` to fetch data using the Alpaca API.
2.  **Process Data**: Use `data/trading/preprocess_data.py` to generate the feature sets required for the environment.

## Directory Structure

*   **`algorithms/`**: Implementations of all main continuous-time RL algorithms (CT-SAC, CT-TD3, CPPO, etc.).
*   **`benchmarks/`**: Contains the main training scripts (`run_ct_rl.py` and `run_discrete_rl.py`) and hyperparameter configurations.
*   **`common/`**: Shared utilities, including callbacks, replay buffers, and logger configurations.
*   **`data/`**: Logic for downloading financial data and processing it for the trading environment.
*   **`environment/`**: Implementations of the environments (DMC wrappers, Trading environment).
*   **`evaluations/`**: Scripts for generating reports, plots, and statistical analysis from saved logs and models.
*   **`models/`**: Definitions of neural networks (Stochastic policies, Value functions V, q, and Q=V+q) used by the algorithms.
*   **`tests/`**: Unit and integration tests.

## Media

Visualizations of agent performance (videos and images) are generated in `out/final_reports/media/images` or `out/final_reports/media/videos`.

### Sample Episodes

**Walker Sample Run**

The image below shows CT-SAC's performance over a single Walker episode, compared against continuous-time baselines

![Continuous-time RL Walker](sample_images/walker-run_ct_sac_vs_continuous_regular_last.png)

---

**Cheetah Sample Run**

The image below shows CT-SAC's performance over a single Cheetah episode, compared against discrete-time baselines

![Dicrete-time RL Cheetah](sample_images/cheetah-run_ct_sac_vs_discrete_regular_last.png)

---

**Trading Sample Run**

The image below shows CT-SAC's performance over a single Trading (2-weeks) episode, compared against SAC with $15,000 and $5,500 PnL respectively.

![Trading CT-SAC vs SAC](sample_images/trading_ct_sac_vs_sac.png)
