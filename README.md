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

### Watch the saved policies on this Mac

Open the GIFs in `~/ct-rl-previews/` to watch immediately. The commands below regenerate them using the existing checkout and checkpoints. Run them from the repository root so the benchmark can find its hyperparameter tables. Invoke the virtual environment's Python directly because its activation script references the checkout's old path.

```bash
cd ~/ct-rl-local/ct-rl
export MUJOCO_GL=disable
```

**Cart-pole.** The repository includes an [annotated GIF renderer](benchmarks/render_cartpole.py). These commands replay the 300,000-step CT-SAC checkpoint and a zero-force baseline with the same seed. At a 0.01-second simulation step, saving every fourth step at 25 fps gives real-time playback.

```bash
.venv/bin/python -m benchmarks.render_cartpole \
  --model save_cartpole/ct_sac/cartpole/top/seed_0/*/*_300000_steps.pth \
  --seed 0 --stride 4 --fps 25 --out ~/ct-rl-previews/cartpole.gif

.venv/bin/python -m benchmarks.render_cartpole \
  --policy zero --seed 0 --stride 4 --fps 25 --out ~/ct-rl-previews/cartpole-zero.gif
```

The zero-force replay also works in a fresh checkout with dependencies installed. To change the wind, set `--sigma_gust` (baseline disturbance) or `--sigma_turb` (speed-dependent disturbance). Set both to zero for calm conditions.

**Pendulum and acrobot.** The local helper at `~/ct-rl-previews/replay.py` lives alongside the GIFs, outside the repository. From the same repository root, run:

```bash
.venv/bin/python ~/ct-rl-previews/replay.py windypendulum
.venv/bin/python ~/ct-rl-previews/replay.py pendulum
.venv/bin/python ~/ct-rl-previews/replay.py acrobot
```

Each command writes `~/ct-rl-previews/<environment ID>.gif` and defaults to reset seed 3. To see what the controller contributes, replay the same seed with zero torque and save it under a second name:

```bash
.venv/bin/python ~/ct-rl-previews/replay.py acrobot \
  --seed 3 --policy zero --out ~/ct-rl-previews/acrobot-zero.gif
```

### Train a new CT-SAC policy

Use any ID in the table with `--env_id`. This example trains the windy pendulum for 200,000 steps, writes logs to `log_windy/`, and saves checkpoints under `save_windy/`:

```bash
.venv/bin/python -m benchmarks.run_ct_rl \
  --algos ct_sac --env_id windypendulum --mode top --seed 0 \
  --obs_window 25 --reward_version v1 --sigma_gust 0.1 --sigma_turb 0.05 \
  --total_timesteps 200000 \
  --log_root log_windy --save_root save_windy --n_eval_episodes 10
```

The wind, reward, and observation flags match the saved windy-pendulum policy used by the replay helper. Its actor expects 25 angle measurements (50 inputs from cosine and sine). The current `top` preset defaults to four measurements, so keep `--obs_window 25` when reproducing that configuration. For cart-pole, acrobot, or deterministic pendulum, omit that line to use the selected environment's own preset. Use `--total_timesteps 5` for a quick check that the runner starts and saves a checkpoint.

# What is different than original CT-RL
The main difference is that there is a custom implement pendulum environment, that uses strang-splitting for integration, so that we can compare ct-rl to PHAST on the same environment. You will find the environment in the environment directory, and there are added metrics capabilities for comparison. 

## Installation & Setup

It is recommended to use a Conda environment to manage dependencies.

1. **Create and activate a Conda environment:**
   ```bash
   conda create -n ct-rl python=3.9
   conda activate ct-rl
   ```

2. **Install dependencies:**
   You can install the required packages using the provided `requirements.txt`.
   ```bash
   pip install -r requirements.txt
   ```
   *Note: If you need to generate a new requirements file based on imports, you can use `pipreqs`.*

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
