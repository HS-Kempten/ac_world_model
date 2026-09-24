"""TD-MPC2 baseline (Hansen, Su, Wang 2024), online, with the official implementation.

The agent is the vendored official code (``positioning_wms/baselines/tdmpc2``) with the
official single-task hyperparameters (conf/tdmpc2.yaml); ``env.max_steps = train.max_steps``
is the upstream ``episode_length``. Evaluation is ``evaluate_policy`` through a
``predict()/reset()`` adapter, the x-axis real env transitions consumed by training. The loop
follows upstream ``OnlineTrainer.train``: random actions for the first ``seed_steps`` steps,
``seed_steps`` updates at once when they are over, then one update per env step; evaluation
only at episode boundaries. The observation window ``model.history=k`` (``stack_window``
layout) is stacked outside the agent. Writes ``tdmpc2.pt`` and ``progress.json``::

    python train_tdmpc2.py env=beam_alignment seed=0
"""

import json
import os
import time
import types
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from positioning_wms.baselines.tdmpc2 import MODEL_SIZE, TDMPC2
from positioning_wms.baselines.tdmpc2_buffer import SliceBuffer
from positioning_wms.policy_eval import evaluate_policy
from positioning_wms.world_model import get_device
from train_offline import stack_window


def agent_cfg(block, obs_dim, action_dim, episode_length, device, seed_steps=None, task="task"):
    """The ``cfg`` object the vendored agent reads: the config block plus what upstream's
    ``parse_cfg`` / ``make_env`` derive -- the MODEL_SIZE preset, ``bin_size``, single-task
    fields (``task_dim = 0``), the observation/action shapes, ``episode_length`` and
    ``seed_steps = max(1000, 5 * episode_length)``."""
    d = dict(block)
    size = d.pop("model_size", None)
    if size is not None:
        d.update(MODEL_SIZE[int(size)])
    d["bin_size"] = (d["vmax"] - d["vmin"]) / (d["num_bins"] - 1)
    d.update(
        multitask=False,
        task=task,
        tasks=[task],
        task_dim=0,
        obs="state",
        obs_shape={"state": (int(obs_dim),)},
        action_dim=int(action_dim),
        episode_length=int(episode_length),
        seed_steps=int(seed_steps) if seed_steps else max(1000, 5 * int(episode_length)),
        device=str(device),
    )
    return types.SimpleNamespace(**d)


def window_dim(obs_dim, action_dim, k):
    return int(k) * int(obs_dim) + (int(k) - 1) * int(action_dim)


def build_agent(config, env, device):
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    k = int(OmegaConf.select(config, "model.history", default=1) or 1)
    cfg = agent_cfg(
        OmegaConf.to_container(config.tdmpc2, resolve=True),
        window_dim(obs_dim, act_dim, k),
        act_dim,
        int(config.train.max_steps),
        device,
        seed_steps=OmegaConf.select(config, "tdmpc2.seed_steps"),
        task=str(HydraConfig.get().runtime.choices.get("env", "env")) if HydraConfig.initialized() else "env",
    )
    return TDMPC2(cfg)


class TDMPC2Policy:
    """sb3-style ``predict(obs, deterministic=True) -> (action, None)`` plus ``reset()`` over a
    TDMPC2 agent, for evaluate_policy / train_offline.evaluate. ``reset`` marks the next call
    as ``t0``: MPPI restarts from the zero mean instead of warm-starting from the previous
    step's plan (upstream ``OnlineTrainer.eval``: ``t0=t==0``). With ``history > 1`` it keeps
    the episode's frames and its own actions (stack_window layout)."""

    def __init__(self, agent, history=1, n_actions=None):
        self.agent, self.k, self.n_actions = agent, int(history), n_actions
        self.reset()

    def reset(self):
        self.t0, self.frames, self.actions = True, [], []

    def predict(self, obs, deterministic=True):
        x = np.asarray(obs, np.float32)
        if self.k > 1:
            self.frames.append(x)
            acts = self.actions if self.actions else [np.zeros(self.n_actions, np.float32)]
            x = stack_window(self.frames, acts, self.k, False)
        a = self.agent.act(torch.as_tensor(x), t0=self.t0, eval_mode=deterministic)
        a = a.numpy().astype(np.float32)
        self.t0 = False
        if self.k > 1:
            self.actions.append(a)
        return a, None


@hydra.main(version_base=None, config_path="conf", config_name="tdmpc2")
def main(config: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    print(OmegaConf.to_yaml(config))
    started = time.time()

    device = torch.device(config.device) if config.device else get_device()
    if device.type == "cpu" and not bool(config.get("allow_cpu", False)):
        raise RuntimeError(
            "CUDA is not available and allow_cpu is not set, so this would be a CPU run "
            f"(torch={torch.__version__} for CUDA {torch.version.cuda}); pass allow_cpu=true to "
            "proceed anyway."
        )
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 8))  # 22 threads are 15x slower here
    seed = int(config.seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = instantiate(config.env)
    if getattr(env, "observation_mode", "features") == "image":
        raise ValueError("train_tdmpc2.py runs the state encoder only; use a vector observation")
    env.reset(seed=seed)
    env.max_steps = int(config.train.max_steps)
    env.action_space.seed(seed)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    k = int(OmegaConf.select(config, "model.history", default=1) or 1)

    agent = build_agent(config, env, device)
    cfg = agent.cfg
    buffer = SliceBuffer(
        int(cfg.buffer_size),
        window_dim(obs_dim, act_dim, k),
        act_dim,
        cfg.horizon,
        cfg.batch_size,
        device,
    )
    policy = TDMPC2Policy(agent, k, act_dim)
    print(agent.model)
    print(
        f"device={device}  obs={env.observation_space}  act={env.action_space}  window k={k} -> "
        f"agent input {window_dim(obs_dim, act_dim, k)}  seed_steps={cfg.seed_steps}",
        flush=True,
    )

    total = int(config.total_timesteps)
    eval_every, eval_steps, eval_eps = (
        int(config.eval.every),
        int(config.eval.steps),
        int(config.eval.episodes),
    )
    progress, info = [], {}
    LOSS_KEYS = (
        "consistency_loss",
        "reward_loss",
        "value_loss",
        "pi_loss",
        "grad_norm",
        "pi_grad_norm",
        "pi_scale",
        "pi_entropy",
    )
    agg = {}  # running sums of the update statistics since the last eval (means go into the curve)

    def record(info):
        for key in LOSS_KEYS:
            if key in info:
                v = float(info[key])
                agg[key] = (agg.get(key, (0.0, 0))[0] + v, agg.get(key, (0.0, 0))[1] + 1)

    def write_progress(final=None):
        payload = {
            "method": "tdmpc2",
            "history": k,
            "seed": seed,
            "eval_steps": eval_steps,
            "curve": progress,
        }
        if final is not None:
            payload["final"] = final
            payload["cost"] = {
                "updates": n_updates,
                "wall_clock_minutes": (time.time() - started) / 60.0,
            }
        (output_dir / "progress.json").write_text(json.dumps(payload, indent=2))

    def stacked(frames, actions):
        if k == 1:
            return torch.as_tensor(frames[-1])
        acts = actions if actions else [np.zeros(act_dim, np.float32)]
        return torch.as_tensor(stack_window(frames, acts, k, False))

    step, done, eval_due, n_updates = 0, True, True, 0
    frames = actions = None
    ep_obs = ep_act = ep_rew = ep_term = None
    while step < total:
        if done:
            if step > 0:
                assert not ep_term[-1], "termination in non-episodic mode"
                buffer.add_episode(
                    torch.stack(ep_obs),
                    torch.stack(ep_act),
                    torch.tensor(ep_rew),
                    torch.tensor(ep_term),
                )
            if eval_due:  # at episode boundaries only, as upstream: no partial episode is lost
                best, final, ediag = evaluate_policy(policy, env, eval_steps, eval_eps)
                means = {k: v[0] / v[1] for k, v in agg.items() if v[1]}
                agg.clear()
                progress.append(
                    {
                        "transitions": step,
                        "best": best,
                        "final": final,
                        "updates": n_updates,
                        **means,
                    }
                )
                losses = "  ".join(
                    f"{n}={means[n]:.3g}"
                    for n in (
                        "consistency_loss",
                        "reward_loss",
                        "value_loss",
                        "pi_loss",
                        "grad_norm",
                        "pi_scale",
                    )
                    if n in means
                )
                print(
                    f"[tdmpc2 {step:7d} transitions] best={best:.6f} final={final:.6f}  {losses}  "
                    f"{(time.time() - started) / 60:.1f} min",
                    flush=True,
                )
                write_progress()
                eval_due = False
            obs, _ = env.reset()  # also restarts the episode evaluate_policy interrupted
            frames, actions = [np.asarray(obs, np.float32)], []
            ep_obs, ep_act, ep_rew, ep_term = [stacked(frames, actions)], [], [], []
        if step > cfg.seed_steps:
            action = agent.act(ep_obs[-1], t0=len(ep_obs) == 1).numpy()
        else:
            action = env.action_space.sample().astype(np.float32)
        obs, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)
        frames.append(np.asarray(obs, np.float32))
        actions.append(np.asarray(action, np.float32))
        ep_obs.append(stacked(frames, actions))
        ep_act.append(torch.as_tensor(action, dtype=torch.float32))
        ep_rew.append(float(reward))
        ep_term.append(float(terminated))
        if step >= cfg.seed_steps:
            if step == cfg.seed_steps:
                print("Pretraining agent on seed data...", flush=True)
            for _ in range(cfg.seed_steps if step == cfg.seed_steps else 1):
                info = agent.update(buffer)
                record(info)
                n_updates += 1
        step += 1
        if step % eval_every == 0:
            eval_due = True

    best, final, fdiag = evaluate_policy(policy, env, eval_steps, int(config.eval.final_episodes))
    print(
        f"FINAL (tdmpc2) steps={eval_steps:3d}: best={best:.6f}  final={final:.6f}  "
        f"({int(config.eval.final_episodes)} episodes)",
        flush=True,
    )
    torch.save({"model": agent.model.state_dict(), "cfg": vars(cfg)}, output_dir / "tdmpc2.pt")
    write_progress(final={"best": best, "final": final, "episodes": int(config.eval.final_episodes), **fdiag})
    print(f"done. output dir: {output_dir}")


if __name__ == "__main__":
    main()
