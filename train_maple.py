"""MAPLE baseline (Chen et al., NeurIPS 2021) on the shared offline datasets, from polixir/OfflineRL.

The offline model-based baseline that reads the whole episode history: an ensemble dynamics model
as in MOPO, and a policy and a critic that each see the episode through their own GRU over
(observation, previous action), so the policy can identify the hidden context of the episode it
is in and adapt to it. It consumes the same ``OfflineDataset`` files as MOPO/COMBO/CQL and is
evaluated by the same protocol (``evaluate_policy`` for the curve, ``train_offline.evaluate`` for
the seeded final episodes).

The algorithm is the implementation vendored in ``positioning_wms/baselines/maple``: the ensemble
trained once on the whole dataset; dataset episodes cut into segments of ``maple.horizon`` steps
whose initial GRU states are computed from the full episodes; per outer iteration a model rollout
of ``horizon`` steps from ``rollout_batch_size`` dataset segments with the MOPO penalty, then
``in_train_epoch`` SAC steps on batches of segments (``real_data_ratio`` of them real). This file
is upstream's outer loop; networks, sizes and optimizers are upstream's ``algo_init``. The env
never terminates (``terminal_fn`` is constant False), and the evaluation replaces upstream's
per-iteration return on the real env. Writes ``policy.pth``, ``policy_best.pth``, the ensemble,
``eval_curves.npz`` and ``progress.json``::

    python train_maple.py env=beam_alignment dataset.n_episodes=1500 dataset.seed=0 seed=0
"""

import functools
import json
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from positioning_wms.baselines.maple import AlgoTrainer, GRU_Model, Maple_actor, algo_init, loader
from positioning_wms.policy_eval import evaluate_policy
from positioning_wms.world_model import get_device
from train_mopo import critic_diverged, never_terminates  # also registers the rand_id resolver
from train_offline import evaluate

POLICY_PARTS = ("policy_gru", "actor", "value_gru", "q1", "q2")


def maple_args(config, env, device):
    """Upstream's ``args`` dict: the ``maple:`` block plus what ``algo_init`` reads from the task
    (spaces, termination function) and the device."""
    args = OmegaConf.to_container(config.maple, resolve=True)
    for key in ("dataset_terminals", "action_bound"):  # ours, not upstream's
        args.pop(key, None)
    args.update(
        obs_space=env.observation_space,
        action_space=env.action_space,
        terminal_fn=never_terminates,
        device=str(device),
    )
    return args


def action_bound(config):
    """``maple.action_bound``: the box MAPLE acts in, as a fraction of the env's [-1, 1]. The
    policy and the ensemble work on actions divided by it, the env receives the policy's action
    times it -- the bound the planners and AC-WM get on the same env. 1.0 = the full box."""
    return float(OmegaConf.select(config, "maple.action_bound", default=1.0) or 1.0)


class MapleAdapter:
    """``predict(obs, deterministic=True) -> (action, None)`` plus ``reset()`` for
    evaluate_policy / train_offline.evaluate: upstream's ``test_one_trail`` -- the policy GRU
    state and the previous action start at zero and are carried from step to step, the action is
    the deterministic (tanh-squashed mean) one. No random probes: the history is the GRU's, not
    a window to fill. ``bound`` scales the policy's [-1, 1] action into the env's box; the GRU
    keeps reading the unscaled one, as in training."""

    def __init__(self, policy_gru, actor, action_dim, hidden, device, bound=1.0):
        self.policy_gru, self.actor = policy_gru, actor
        self.action_dim, self.hidden_units, self.device = int(action_dim), int(hidden), device
        self.bound = float(bound)
        self.reset()

    def reset(self, seed=None):
        self.hidden = torch.zeros((1, 1, self.hidden_units), device=self.device)
        self.last_action = torch.zeros((1, 1, self.action_dim), device=self.device)

    @torch.no_grad()
    def predict(self, obs, deterministic=True):
        state = torch.as_tensor(np.asarray(obs, np.float32).reshape(1, 1, -1), device=self.device)
        hidden = self.policy_gru(state, self.last_action, self.hidden, [1])  # (1, 1, H)
        mu, action, _logp, _std = self.actor(hidden, state)
        a = mu if deterministic else action
        self.hidden, self.last_action = hidden, a
        return (a.reshape(-1).cpu().numpy() * self.bound).astype(np.float32), None


def policy_state(trainer):
    """The networks a run saves (``policy.pth``): the policy GRU and actor the evaluation needs,
    plus the critic's GRU and Q-networks."""
    return {
        name: {k: v.detach().clone() for k, v in getattr(trainer, name).state_dict().items()} for name in POLICY_PARTS
    }


def load_policy(run_dir, device, env, ckpt="best"):
    """The trained policy of a run dir behind its adapter: policy GRU and actor rebuilt from the
    run's config, weights from ``policy_best.pth`` (the best curve point, chosen by evaluating in
    the env) or, with ``ckpt="last"``, ``policy.pth`` (the last iterate)."""
    run_dir = Path(run_dir)
    config = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    hidden = int(config.maple.lstm_hidden_unit)
    dev = str(device)
    policy_gru = GRU_Model(obs_dim, act_dim, dev, hidden).to(dev)
    actor = Maple_actor(obs_dim, act_dim, lstm_hidden_unit=hidden).to(dev)
    path = run_dir / ("policy.pth" if ckpt == "last" else "policy_best.pth")
    if not path.exists():
        path = run_dir / "policy.pth"
    state = torch.load(path, map_location=dev)
    policy_gru.load_state_dict(state["policy_gru"])
    actor.load_state_dict(state["actor"])
    policy_gru.eval(), actor.eval()
    return MapleAdapter(policy_gru, actor, act_dim, hidden, dev, action_bound(config))


def _set_mode(trainer, train):
    for name in POLICY_PARTS:
        getattr(trainer, name).train(train)


@hydra.main(version_base=None, config_path="conf", config_name="maple")
def main(config: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    print(OmegaConf.to_yaml(config))
    started = time.time()

    device = torch.device(config.device) if config.device else get_device()
    # Fail loudly rather than silently becoming a CPU run (see train_offline.py).
    if device.type == "cpu" and not bool(config.get("allow_cpu", False)):
        raise RuntimeError(
            "CUDA is not available and allow_cpu is not set, so this would be a CPU run. "
            f"torch={torch.__version__} built for CUDA {torch.version.cuda}; pass allow_cpu=true "
            "to proceed anyway."
        )
    seed = int(config.seed)
    # upstream's setup_seed: np.random (elites, rollout starts, batches) and torch (nets, noise)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = instantiate(config.env)  # measurement only: MAPLE never steps the env for data
    env.reset(seed=seed)
    act_dim = int(np.prod(env.action_space.shape))

    m = config.maple
    in_steps = int(m.in_train_epoch)
    n_steps = int(config.n_steps)
    eval_every = int(config.eval.every)
    if n_steps % in_steps or eval_every % in_steps:
        raise ValueError(
            f"n_steps={n_steps} and eval.every={eval_every} must be multiples of in_train_epoch={in_steps}"
        )
    out_epochs = n_steps // in_steps

    dataset = instantiate(config.dataset, env=env, env_factory=functools.partial(instantiate, config.env))
    raw = dict(dataset.data)
    if not bool(m.dataset_terminals):
        raw["terminals"] = np.zeros_like(raw["terminals"])
    bound = action_bound(config)
    a_max = float(np.abs(raw["actions"]).max())
    if a_max > bound * (1 + 1e-6):
        raise ValueError(f"maple.action_bound={bound} cuts the dataset's actions (max |a| = {a_max:.4g})")
    raw["actions"] = (np.asarray(raw["actions"], np.float32) / bound).astype(np.float32)
    data, traj_lens, traj_num, max_traj_len = loader.data_loader_utils(raw)
    print(
        f"device={device}  obs={env.observation_space} act={env.action_space}  dataset rows="
        f"{data['observations'].shape[0]} in {traj_num} trajectories (max length {max_traj_len})  "
        f"terminals={int(data['terminals'].sum())}  action bound {bound} (data max |a| {a_max:.3g})  "
        f"-> {out_epochs} x {in_steps} gradient steps",
        flush=True,
    )

    args = maple_args(config, env, device)
    args["data_name"] = raw  # upstream's loader reads the dataset by this key (PATCHES.md M3)
    trainer = AlgoTrainer(algo_init(args), args)

    # 1. the ensemble, once, on the whole dataset; the trajectory pools with their GRU states
    trainer.prepare(data)
    dlog = trainer.dynamics_log
    model_diag = {
        "epochs_run": len(dlog),
        "holdout_loss_final": dlog[-1]["loss/dynamics_val_loss"] if dlog else None,
        "holdout_curve": [e["loss/dynamics_val_loss"] for e in dlog],
        "elites": [int(i) for i in trainer.dynamics.model.elites.data.cpu().numpy()],
        "minutes": (time.time() - started) / 60.0,
    }
    print(
        f"[dynamics] {len(dlog)} epochs, holdout {model_diag['holdout_loss_final']:.5f}, "
        f"{model_diag['minutes']:.1f} min",
        flush=True,
    )

    adapter = MapleAdapter(trainer.policy_gru, trainer.actor, act_dim, int(m.lstm_hidden_unit), str(device), bound)
    eval_steps, eval_eps = int(config.eval.steps), int(config.eval.episodes)
    curve = []
    best_curve, best_step, best_state = float("inf"), None, None

    def write_progress(final=None, aborted=None):
        payload = {
            "method": "maple",
            "history": "gru",
            "seed": seed,
            "eval_steps": eval_steps,
            "curve_x": "gradient_steps",
            "curve": curve,
            "model": model_diag,
        }
        if aborted is not None:
            payload["final"] = None
            payload["aborted"] = aborted
        if final is not None:
            payload["final"] = final
            payload["cost"] = {
                "sac_gradient_steps": n_steps,
                "model_transitions_generated": int(m.rollout_batch_size) * int(m.horizon) * out_epochs,
                "wall_clock_minutes": (time.time() - started) / 60.0,
            }
        (output_dir / "progress.json").write_text(json.dumps(payload, indent=2))

    # 2. upstream's outer loop, a curve point every eval.every gradient steps
    for i in range(out_epochs):
        _set_mode(trainer, True)
        stats = trainer.train_epoch(i)
        step = (i + 1) * in_steps
        if step % eval_every and i + 1 != out_epochs:
            continue
        _set_mode(trainer, False)
        best, final, ediag = evaluate_policy(adapter, env, eval_steps, eval_eps)
        point = {
            "gradient_steps": step,
            "best": best,
            "final": final,
            "ref_no_action": ediag["eval/reference_no_action"],
            "penalty_mean": float(stats["uncertainty_mean"]),
            "penalty_max": float(stats["uncertainty_max"]),
            "rollout_reward_mean": float(stats["rollout_reward_mean"]),
            "alpha": float(stats["alpha"]),
            "critic_loss": float(stats["q_loss"]),
            "actor_loss": float(stats["policy_loss"]),
        }
        curve.append(point)
        if final < best_curve:
            best_curve, best_step, best_state = final, step, policy_state(trainer)
        print(
            f"[maple {step:8d} grad steps] best={best:.6f} final={final:.6f}  "
            f"penalty={point['penalty_mean']:.3g} r_roll={point['rollout_reward_mean']:.3f}  "
            f"alpha={point['alpha']:.3g} critic={point['critic_loss']:.3g}  "
            f"{(time.time() - started) / 60:.1f} min",
            flush=True,
        )
        write_progress()
        if critic_diverged([p["critic_loss"] for p in curve]):
            write_progress(
                aborted={
                    "gradient_steps": step,
                    "critic_loss": point["critic_loss"],
                    "alpha": point["alpha"],
                    "rollout_reward_mean": point["rollout_reward_mean"],
                    "final": final,
                }
            )
            print(
                f"ABORTED (maple) diverged at step {step}: critic={point['critic_loss']:.3g} "
                f"alpha={point['alpha']:.3g} r_roll={point['rollout_reward_mean']:.3f} final={final:.6f}",
                flush=True,
            )
            print(f"done. output dir: {output_dir}")
            return

    # 3. the offline baselines' final protocol (seeded episodes, as the MOPO/COMBO/CQL runs)
    _set_mode(trainer, False)
    final_eps = int(config.eval.final_episodes)
    best, final, ref, curves = evaluate(adapter, env, eval_steps, final_eps, seed)
    np.savez(output_dir / "eval_curves.npz", curves=curves)
    last_state = policy_state(trainer)
    torch.save(last_state, output_dir / "policy.pth")
    trainer.dynamics.save(str(output_dir))
    payload = {"best": best, "final": final, "ref_no_action": ref, "episodes": final_eps}
    if best_state is not None:
        for name in POLICY_PARTS:
            getattr(trainer, name).load_state_dict(best_state[name])
        b_best, b_final, _ref, b_curves = evaluate(adapter, env, eval_steps, final_eps, seed)
        np.savez(output_dir / "eval_curves_best.npz", curves=b_curves)
        torch.save(best_state, output_dir / "policy_best.pth")
        payload["best_ckpt"] = {"best": b_best, "final": b_final, "gradient_steps": best_step}
        print(f"BEST-CKPT (maple) step={best_step}: best={b_best:.6f} final={b_final:.6f}", flush=True)
        for name in POLICY_PARTS:
            getattr(trainer, name).load_state_dict(last_state[name])
    write_progress(final=payload)
    print(
        f"FINAL (maple) steps={eval_steps}: best={best:.6f} final={final:.6f} "
        f"(no-action {ref:.6f}, {final_eps} episodes)",
        flush=True,
    )
    print(f"done. output dir: {output_dir}")


if __name__ == "__main__":
    main()
