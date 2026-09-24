# Action-coordinate world models for precise control from offline data

Tobias Schmähling, Edgar Wolf, Tobias Windisch

**[Project page](https://hs-kempten.github.io/ac_world_model/)**

Code for the ICLR 2027 paper of the same title. It contains the proposed method (AC-WM), the world-model
and offline-RL baselines of the paper, and the environments.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
export WORKING_DIR=/path/to/runs   # default: ./outputs
```

Runs go to `$WORKING_DIR/positioning_wms/<method>/<run>/` (`progress.json`, `eval_curves.npz`,
the checkpoint, the Hydra config). Datasets are collected on first use into
`$WORKING_DIR/positioning_wms/datasets/` and reused by every method; `collect_dataset.py`
pre-collects one without training, e.g. `python collect_dataset.py env=lens_alignment dataset=lens_alignment`.

## Methods

| script | paper name | arm |
| --- | --- | --- |
| `train_ac_wm.py` | AC-WM | `model.fit_b=true` fits the gain B per episode, `model.fit_b=false` pins B = I; `model.history=k` sets the encoder window; `online.enabled=true` is the online variant |
| `train_vanilla_wm.py` | RG-WM | `planner.optimizer=gradient` |
| | S-WM | `planner.optimizer=cem` |
| | MPC-WM | `planner.optimizer=cem planner.cem_horizon=5` |
| `train_offline.py` | IQL, TD3+BC | `algo=iql`, `algo=td3bc` (`cql`, `bc` also available) |
| `train_mopo.py` | MOPO | |
| `train_combo.py` | COMBO | |
| `train_maple.py` | MAPLE | |
| `train_tdmpc2.py` | TD-MPC2 | online |

Configs are in `conf/` (one per script, plus the groups `env/`, `dataset/`, `dynamics/`);
every value can be overridden on the command line (Hydra).

## Environments

| `env=` | paper | observation |
| --- | --- | --- |
| `beam_alignment`, `beam_alignment_image` | BeamAlignment | beam vector, screen image (particle-accelerator beam tuning, `cheetah-accelerator`) |
| `sphero`, `sphero_rotated` | SpheroEnv (simulated) | camera image; `_rotated` draws a hidden action frame per episode |
| `sphero_real`, `sphero_real_rotated` | SpheroEnv (hardware) | camera image of the physical Sphero BOLT+ |
| `interferobot`, `interferobot_image` | Interferobot | handle state, fringe-image stack |
| `lens_alignment`, `lens_alignment_image` | LensAlignment | MTF vector, rendered image (`optiland`) |
| `light_tunnel` | LightTunnel (hardware) | camera image of the Causal Chambers remote lab |
| `synth_*` | synthetic systems of the appendix | closed-form charts |

`lens_alignment*`, `interferobot*` and `light_tunnel` need their dataset group
(`dataset=lens_alignment`, `dataset=lens_alignment_image`, `dataset=interferobot`, `dataset=light_tunnel`).
The two hardware environments run against real devices: `sphero_real*` talk to the `rlive-world`
camera/BLE server of the rlive repository, `light_tunnel` needs Causal Chambers remote-lab
credentials and the chamber id (`CAUSALCHAMBER_ID`, `CAUSALCHAMBER_USER`, `CAUSALCHAMBER_PW`). `sphero_real_rotated_offline` trains on
recorded hardware data with the simulator standing in for the robot.

## Commands of the paper's experiments

Seeds 0, 1, 2 (`seed=S dataset.seed=S`). `{k}` is the encoder window of the cell and
`{B}` is empty for a fitted gain or `model.fit_b=false` for B = I (Table "grid configs").

AC-WM:

```bash
python train_ac_wm.py env=beam_alignment dataset.n_episodes=1500 train.epochs=240
python train_ac_wm.py env=beam_alignment_image model.history=3 train.patience=20 dataset.n_episodes=1500
python train_ac_wm.py env=sphero dataset.anchor_start=true dataset.n_episodes=500 train.goal_tol=1.0 train.patience=20 model.fit_b=false eval.n_probe=4
python train_ac_wm.py env=sphero_rotated dataset.anchor_start=true dataset.n_episodes=500 train.goal_tol=1.0 train.patience=20
python train_ac_wm.py env=interferobot dataset=interferobot train.at_goal_source=terminals model.fit_b=false
python train_ac_wm.py env=interferobot_image dataset=interferobot train.at_goal_source=terminals model.image_encoder=sharpness model.fit_b=false
python train_ac_wm.py env=lens_alignment dataset=lens_alignment env.observation_mode=mtf model.shared_b=true model.fit_b=false train.at_goal_source=terminals train.epochs=400 train.loss_weights.w_dyn=0.03 train.loss_weights.w_tgt=32 eval.episodes=20 eval.steps=45 eval.n_probe=16
python train_ac_wm.py env=lens_alignment_image dataset=lens_alignment_image model.history=5 model.shared_b=true model.fit_b=false model.image_encoder=spectral model.frame_features=64 train.at_goal_source=terminals train.epochs=400 train.batch_size=16 train.loss_weights.w_dyn=0.06 train.loss_weights.w_tgt=32 eval.episodes=12 eval.steps=45 eval.n_probe=16
python train_ac_wm.py env=light_tunnel dataset=light_tunnel model.history=5 model.image_encoder=spectral train.epochs=400 train.at_goal_source=terminals train.loss_weights.w_tgt=32 eval.episodes=12 eval.steps=40 eval.n_probe=10
python train_ac_wm.py env=sphero_real_rotated 'dataset.pool_seeds=[0,1,2]' dataset.n_episodes=150 dataset.action_scale=1.0 dataset.anchor_start=true train.goal_tol=1.0 train.patience=20 env.attach=false eval.episodes=0
```

Vanilla world models (add `planner.optimizer=cem` for S-WM and `planner.optimizer=cem planner.cem_horizon=5` for MPC-WM):

```bash
python train_vanilla_wm.py env=beam_alignment train.offline=true dataset.level_rewards=true dataset.n_episodes=1500
python train_vanilla_wm.py env=beam_alignment_image train.offline=true train.offline_epochs=400 dataset.level_rewards=true train.reward_mode=encoded dataset.n_episodes=1500
python train_vanilla_wm.py env=sphero train.offline=true dataset.anchor_start=true dataset.n_episodes=500
python train_vanilla_wm.py env=sphero_rotated train.offline=true dataset.anchor_start=true dataset.n_episodes=500
python train_vanilla_wm.py env=interferobot dataset=interferobot train.offline=true dataset.level_rewards=true
python train_vanilla_wm.py env=interferobot_image dataset=interferobot train.offline=true dataset.level_rewards=true
python train_vanilla_wm.py env=lens_alignment dataset=lens_alignment env.observation_mode=mtf train.offline=true train.offline_epochs=400 eval.episodes=20 eval.final_episodes=20 eval.steps=45
python train_vanilla_wm.py env=lens_alignment_image dataset=lens_alignment_image world_model.image_encoder=spectral train.offline=true train.offline_epochs=50 train.batch_size=32 train.reward_mode=encoded eval.episodes=12 eval.final_episodes=12 eval.steps=45
python train_vanilla_wm.py env=light_tunnel dataset=light_tunnel world_model.image_encoder=spectral
python train_vanilla_wm.py env=sphero_real_rotated train.offline=true train.offline_epochs=600 world_model.look_back=3 'dataset.pool_seeds=[0,1,2]' dataset.n_episodes=150 dataset.action_scale=1.0 dataset.anchor_start=true env.attach=false eval.episodes=0 eval.final_episodes=0
```

Offline RL (`algo=iql gamma=0.5 reward_scaler=standard` or `algo=td3bc gamma=0.5`; anchored data
as below, random data with `dataset.anchor_start=false`):

```bash
STOP="n_steps=1000000 n_steps_per_epoch=10000 stop.min_steps=100000 stop.patience=10 stop.min_rel_improve=0.1 stop.window=5 eval.curve_episodes=20 eval.episodes=100"
IMG="n_steps=600000 n_steps_per_epoch=20000 stop.min_steps=200000 stop.patience=8 stop.min_rel_improve=0.1 stop.window=5 eval.curve_episodes=20 eval.episodes=100"
python train_offline.py algo=iql gamma=0.5 reward_scaler=standard env=beam_alignment dataset.n_episodes=1500 eval.steps=50 $STOP
python train_offline.py algo=iql gamma=0.5 reward_scaler=standard env=beam_alignment_image dataset.n_episodes=1500 eval.steps=50 $IMG
python train_offline.py algo=iql gamma=0.5 reward_scaler=standard env=sphero dataset.anchor_start=true dataset.n_episodes=500 eval.steps=30 $IMG
python train_offline.py algo=iql gamma=0.5 reward_scaler=standard env=lens_alignment dataset=lens_alignment env.observation_mode=mtf dataset.n_episodes=1000 model.history=10 eval.n_probe=9 eval.steps=45 $STOP
python train_offline.py algo=iql gamma=0.5 reward_scaler=standard env=interferobot dataset=interferobot dataset.n_episodes=1500 eval.steps=30 $STOP
```

State-of-the-art comparison on the beam (offline: MOPO; online: TD-MPC2 against online AC-WM):

```bash
python train_mopo.py env=beam_alignment dataset.n_episodes=1500
python train_tdmpc2.py env=beam_alignment
python train_ac_wm.py env=beam_alignment dataset.n_episodes=500 online.enabled=true online.anchor_tol=0
```

## Third-party code

`positioning_wms/baselines/tdmpc2` (TD-MPC2, MIT), `positioning_wms/baselines/offlinerlkit`
(OfflineRL-Kit, MIT; MOPO and COMBO) and `positioning_wms/baselines/maple` (polixir/OfflineRL,
Apache-2.0; MAPLE) are vendored at pinned commits; every change is listed in their `PATCHES.md`.
`positioning_wms/envs/interferobot.py` is a numpy port of `gym_interf` (Sorokin et al.), part of
the MIT-licensed [interferobotProject](https://github.com/dmitrySorokin/interferobotProject); its
licence notice is at the top of that file.
The Sphero bolt simulator and hardware client are the `rlive` packages, pinned in `pyproject.toml`.
The remaining environments build on `cheetah-accelerator`, `optiland` and `causalchamber`.
The project page (`docs/`) ships the Inter and Source Serif 4 fonts (SIL Open Font License 1.1,
`docs/assets/fonts/<family>/LICENSE`).
`cheetah-accelerator` is licensed under GPL-3.0. It is installed as a dependency and not included
in this repository, but anything redistributed together with it (e.g. a container image) is
subject to the GPL-3.0.
