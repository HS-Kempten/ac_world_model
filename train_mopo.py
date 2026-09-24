"""MOPO baseline (Yu et al. 2020) on the shared offline datasets, from OfflineRL-Kit.

The offline model-based counterpart to CQL/BC in ``train_offline.py``: the same
``OfflineDataset`` files, the same observation window ``model.history=k`` and the same
evaluation protocol (``evaluate_policy`` for the curve, ``train_offline.evaluate`` for the
seeded final episodes), so a row here is comparable to CQL / AC-WM on the same data.

The algorithm is the reference implementation vendored in
``positioning_wms/baselines/offlinerlkit``: a probabilistic ensemble predicting
``[delta_obs, reward]``, trained once with early stopping on a holdout; model rollouts of
``rollout_length`` steps from dataset states every ``rollout_every`` gradient steps, with the
predicted reward penalized by ``penalty_coef * max_i ||sigma_i(s, a)||`` over the ensemble; and
SAC on batches mixing ``real_ratio`` real with model transitions. ``train_model_based`` is the
reference trainer loop; the env never terminates (``terminal_fn`` is constant False) and the
dataset's ``terminals`` can be switched off with ``mopo.dataset_terminals=false``. Writes
``policy.pth``, ``policy_best.pth``, the ensemble, ``eval_curves.npz`` and ``progress.json``::

    python train_mopo.py env=beam_alignment dataset.n_episodes=1500 dataset.seed=0 seed=0
"""

import functools
import json
import math
import secrets
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from positioning_wms.baselines.offlinerlkit import (
    MLP,
    ActorProb,
    Critic,
    EnsembleDynamics,
    EnsembleDynamicsModel,
    MOPOPolicy,
    ReplayBuffer,
    StandardScaler,
    TanhDiagGaussian,
)
from positioning_wms.policy_eval import evaluate_policy
from positioning_wms.world_model import get_device
from train_offline import _SB3Adapter, evaluate, stack_window

# the run dir / wandb id, as in train_vanilla_wm/train_ac_wm/train_offline (replace=True: harmless
# if another trainer already registered it in the same process)
OmegaConf.register_new_resolver(
    "rand_id",
    lambda: "".join(secrets.choice("0123456789abcdefghijklmnopqrstuvwxyz") for _ in range(8)),
    replace=True,
)


def never_terminates(obs, act, next_obs):
    """``terminal_fn`` of the reference dynamics for an env that never terminates
    (``terminated`` is always False on every env here). Shape ``(N, 1)`` bool, as the
    reference's D4RL functions return."""
    return np.zeros((np.asarray(next_obs).shape[0], 1), dtype=bool)


def window_dataset(data, k):
    """The D4RL arrays with ``observations`` and ``next_observations`` replaced by the policy
    window of ``train_offline.stack_window``; ``next_observations`` is the window one step
    later, so every row stays a valid ``(w_t, a_t, r_t, w_{t+1})`` transition. ``k == 1``
    returns the arrays unchanged."""
    k = int(k)
    if k == 1:
        return dict(data)
    obs, nxt, acts = data["observations"], data["next_observations"], data["actions"]
    ends = data["timeouts"].astype(bool) | data["terminals"].astype(bool)
    win, win_next, frames, actions = [], [], [], []
    for i in range(obs.shape[0]):
        frames.append(obs[i])
        pad = actions if actions else [np.zeros_like(acts[i])]
        win.append(stack_window(frames, pad, k, False))
        win_next.append(stack_window(frames + [nxt[i]], actions + [acts[i]], k, False))
        actions.append(acts[i])
        if ends[i]:
            frames, actions = [], []
    out = dict(data)
    out["observations"] = np.stack(win).astype(np.float32)
    out["next_observations"] = np.stack(win_next).astype(np.float32)
    return out


def normalise_rewards(data, mode):
    """Reward preprocessing (``mopo.reward_norm``): ``"standard"`` z-scores the reward over the
    dataset, anything falsy leaves it alone. The level reward ``-O(x)`` is unbounded above, so
    a value bootstrapped on it is large; the knob only rescales the learning signal, the
    evaluation reports ``env_metric``, so a normalised run stays comparable."""
    if not mode:
        return data
    if str(mode).lower() != "standard":
        raise ValueError(f"reward_norm {mode!r}: use false or 'standard'")
    r = np.asarray(data["rewards"], np.float64)
    mu, sigma = float(r.mean()), float(r.std())
    out = dict(data)
    out["rewards"] = ((r - mu) / max(sigma, 1e-8)).astype(np.float32)
    print(f"reward normalised: mean {mu:.3f} std {sigma:.3f} -> mean 0 std 1", flush=True)
    return out


def action_bound(config, block="mopo"):
    """``<block>.action_bound`` (``mopo`` / ``combo``): the box the policy acts in, as a fraction
    of the env's [-1, 1] -- the bound the planners and AC-WM get on the same env. 1.0 (also a
    config without the key) = the full box."""
    return float(OmegaConf.select(config, f"{block}.action_bound", default=1.0) or 1.0)


def bound_actions(data, bound):
    """The D4RL arrays with the actions divided by ``bound``, so that the policy and the ensemble
    work on [-1, 1] while the env receives the policy's action times ``bound``
    (``policy_adapter``). Refuses a bound that would cut the dataset's own actions."""
    if bound == 1.0:
        return dict(data)
    a_max = float(np.abs(data["actions"]).max())
    if a_max > bound * (1 + 1e-6):
        raise ValueError(f"action_bound={bound} cuts the dataset's actions (max |a| = {a_max:.4g})")
    out = dict(data)
    out["actions"] = (np.asarray(data["actions"], np.float32) / bound).astype(np.float32)
    return out


class _DynamicsLog:
    """The duck-typed logger ``EnsembleDynamics.train`` writes to: keeps the per-epoch holdout
    losses for progress.json and points ``model_dir`` at the run dir (``dynamics.pth``,
    ``mu.npy`` / ``std.npy``)."""

    def __init__(self, model_dir):
        self.model_dir = str(model_dir)
        self.epochs = []
        self._kv = {}
        self.messages = []

    def log(self, s, *args, **kwargs):
        self.messages.append(str(s))
        print(f"[dynamics] {s}", flush=True)

    def logkv(self, key, val):
        self._kv[key] = float(val)

    def set_timestep(self, t):
        self._kv["epoch"] = int(t)

    def dumpkvs(self, exclude=None):
        self.epochs.append(dict(self._kv))
        e = self._kv
        if e.get("epoch", 0) % 10 == 0:
            print(
                f"[dynamics epoch {e.get('epoch')}] train={e.get('loss/dynamics_train_loss'):.4f} "
                f"holdout={e.get('loss/dynamics_holdout_loss'):.5f}",
                flush=True,
            )
        self._kv = {}


def build_policy(obs_dim, act_dim, config, device):
    """Networks, optimizers, dynamics and policy exactly as OfflineRL-Kit's run_mopo.py builds
    them (MLP actor and critics, tanh-Gaussian actor, automatic entropy coefficient with target
    -|A|, Swish ensemble with per-layer weight decay), so only the data differs."""
    sac, ens, mopo = config.sac, config.ensemble, config.mopo
    dev = str(device)
    hidden = list(sac.hidden_dims)
    actor_backbone = MLP(input_dim=obs_dim, hidden_dims=hidden)
    critic1_backbone = MLP(input_dim=obs_dim + act_dim, hidden_dims=hidden)
    critic2_backbone = MLP(input_dim=obs_dim + act_dim, hidden_dims=hidden)
    dist = TanhDiagGaussian(
        latent_dim=actor_backbone.output_dim,
        output_dim=act_dim,
        unbounded=True,
        conditioned_sigma=True,
    )
    actor = ActorProb(actor_backbone, dist, dev)
    critic1 = Critic(critic1_backbone, dev)
    critic2 = Critic(critic2_backbone, dev)
    actor_optim = torch.optim.Adam(actor.parameters(), lr=float(sac.actor_lr))
    critic1_optim = torch.optim.Adam(critic1.parameters(), lr=float(sac.critic_lr))
    critic2_optim = torch.optim.Adam(critic2.parameters(), lr=float(sac.critic_lr))
    if bool(sac.auto_alpha):
        target_entropy = -float(act_dim)
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        alpha_optim = torch.optim.Adam([log_alpha], lr=float(sac.alpha_lr))
        alpha = (target_entropy, log_alpha, alpha_optim)
    else:
        alpha = float(sac.alpha)

    dynamics_model = EnsembleDynamicsModel(
        obs_dim=obs_dim,
        action_dim=act_dim,
        hidden_dims=list(ens.hidden_dims),
        num_ensemble=int(ens.n_ensemble),
        num_elites=int(ens.n_elites),
        weight_decays=[float(w) for w in ens.weight_decay],
        device=dev,
    )
    dynamics_optim = torch.optim.Adam(dynamics_model.parameters(), lr=float(ens.lr))
    dynamics = EnsembleDynamics(
        dynamics_model,
        dynamics_optim,
        StandardScaler(),
        never_terminates,
        penalty_coef=float(mopo.penalty_coef),
        uncertainty_mode=str(mopo.uncertainty_mode),
    )
    policy = MOPOPolicy(
        dynamics,
        actor,
        critic1,
        critic2,
        actor_optim,
        critic1_optim,
        critic2_optim,
        tau=float(sac.tau),
        gamma=float(sac.gamma),
        alpha=alpha,
    )
    return policy


class _BatchPredict:
    """The ``predict(batch) -> actions`` face of a MOPO/SAC policy that ``_SB3Adapter``
    expects from a d3rlpy algo: deterministic (mode) actions, numpy in and out."""

    def __init__(self, policy):
        self.policy = policy

    def predict(self, x):
        return self.policy.select_action(np.asarray(x, np.float32), deterministic=True)


class _BoundedAdapter(_SB3Adapter):
    """``_SB3Adapter`` for a policy trained on actions divided by ``bound`` (``bound_actions``):
    the env receives the action times ``bound``, the window keeps the unscaled one, as in
    training."""

    def __init__(self, algo, history, n_actions, bound):
        super().__init__(algo, False, history, n_actions)
        self.bound = float(bound)

    def predict(self, obs, deterministic=True):
        a, state = super().predict(obs, deterministic)
        return (a * self.bound).astype(np.float32), state


def policy_adapter(policy, history, n_actions, bound=1.0):
    """``predict(obs, deterministic=True) -> (action, None)`` plus ``reset()`` for
    evaluate_policy / train_offline.evaluate; ``history > 1`` keeps the episode's frames and
    its own actions (the same window the dataset was built with). ``bound``: the run's
    ``action_bound``."""
    if float(bound) != 1.0:
        return _BoundedAdapter(_BatchPredict(policy), int(history), int(n_actions), bound)
    return _SB3Adapter(_BatchPredict(policy), False, int(history), int(n_actions))


def checkpoint_path(run_dir, ckpt="best"):
    """``policy_best.pth`` (the best curve point, chosen by evaluating in the env) or, with
    ``ckpt="last"``, ``policy.pth`` (the last iterate); the last iterate if no best was kept."""
    path = Path(run_dir) / ("policy.pth" if ckpt == "last" else "policy_best.pth")
    return path if path.exists() else Path(run_dir) / "policy.pth"


def load_policy(run_dir, device, env, ckpt="best"):
    """The trained policy of a run dir behind its window adapter: networks rebuilt from the
    run's config, weights from ``checkpoint_path(run_dir, ckpt)``."""
    run_dir = Path(run_dir)
    config = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    k = int(OmegaConf.select(config, "model.history", default=1) or 1)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    win_dim = k * obs_dim + (k - 1) * act_dim
    policy = build_policy(win_dim, act_dim, config, device)
    policy.load_state_dict(torch.load(checkpoint_path(run_dir, ckpt), map_location=device))
    policy.eval()
    return policy_adapter(policy, k, act_dim, action_bound(config, "mopo"))


REFERENCE_EPOCH = 1000  # OfflineRL-Kit's step_per_epoch: the unit of its LR schedules and logs
CRITIC_DIVERGENCE = 1e6  # critic loss above which two consecutive eval points abort the run


def critic_diverged(critic_losses, threshold=CRITIC_DIVERGENCE):
    """The abort criterion: the critic loss non-finite, or above ``threshold`` at the last two
    eval points -- two consecutive points, not one, so an isolated spike does not end a run
    (diverging runs sit orders of magnitude above stable ones)."""
    if not critic_losses:
        return False
    last = float(critic_losses[-1])
    if not math.isfinite(last):
        return True
    return len(critic_losses) >= 2 and last > threshold and float(critic_losses[-2]) > threshold


def train_model_based(
    config, mb, policy, adapter, env, real_buffer, fake_buffer, output_dir, method, started, k, seed, lr_scheduler=None
):
    """OfflineRL-Kit's ``MBPolicyTrainer.train`` for a policy with ``rollout(init_obss, h)`` and
    ``learn({"real", "fake"})`` (MOPO, COMBO) on this repo's data and evaluation protocol:
    the ensemble once on the whole dataset, then ``config.n_steps`` gradient steps with model
    rollouts every ``mb.rollout_every`` steps from ``mb.rollout_batch_size`` dataset states and
    batches of ``mb.real_ratio`` real rows; a curve point every ``eval.every`` steps, the seeded
    final protocol, ``policy.pth`` and the ensemble in ``output_dir``. ``mb`` is the method's
    block (``mopo:`` / ``combo:``), ``lr_scheduler`` is stepped once per reference epoch (COMBO's
    cosine actor schedule). A diverging critic ends the run with ``"final": null`` in
    progress.json."""
    rollout_length = int(mb.rollout_length)
    # 1. the model, once, on the whole dataset (the reference trains it before the SAC loop)
    dlog = _DynamicsLog(output_dir)
    max_epochs = config.ensemble.max_epochs
    policy.dynamics.train(
        real_buffer.sample_all(),
        dlog,
        max_epochs=None if max_epochs is None else int(max_epochs),
        max_epochs_since_update=int(config.ensemble.max_epochs_since_update),
    )
    model_diag = {
        "epochs_run": len(dlog.epochs),
        "holdout_loss_final": dlog.epochs[-1].get("loss/dynamics_holdout_loss") if dlog.epochs else None,
        "holdout_curve": [e.get("loss/dynamics_holdout_loss") for e in dlog.epochs],
        "elites": [int(i) for i in policy.dynamics.model.elites.data.cpu().numpy()],
        "minutes": (time.time() - started) / 60.0,
    }
    if max_epochs is not None and len(dlog.epochs) >= int(max_epochs):
        print(f"warn: ensemble.max_epochs={max_epochs} bound before early stopping", flush=True)

    # 2. offline SAC on penalized model rollouts, the reference trainer loop
    n_steps = int(config.n_steps)
    batch_size = int(config.sac.batch_size)
    real_ratio = float(mb.real_ratio)
    real_n = int(batch_size * real_ratio)
    eval_every, eval_steps, eval_eps = (
        int(config.eval.every),
        int(config.eval.steps),
        int(config.eval.episodes),
    )
    curve, rinfo, loss = [], {}, {}
    penalties = []
    # the best epoch, kept in memory (these nets are small) and measured again at the end on the
    # full seeded protocol -- see train_offline.py for why the selection and the measurement must
    # not share their episodes
    best_curve, best_step, best_state = float("inf"), None, None

    def write_progress(final=None, aborted=None):
        payload = {
            "method": method,
            "history": k,
            "seed": seed,
            "eval_steps": eval_steps,
            "curve_x": "gradient_steps",
            "curve": curve,
            "model": model_diag,
        }
        if aborted is not None:
            payload["final"] = None  # discover() drops the run, the inventory says "aborted"
            payload["aborted"] = aborted
        if final is not None:
            payload["final"] = final
            payload["cost"] = {
                "sac_gradient_steps": n_steps,
                "model_transitions_generated": int(mb.rollout_batch_size)
                * rollout_length
                * (n_steps // int(mb.rollout_every)),
                "wall_clock_minutes": (time.time() - started) / 60.0,
            }
        (output_dir / "progress.json").write_text(json.dumps(payload, indent=2))

    policy.train()
    for step in range(n_steps):
        if step % int(mb.rollout_every) == 0:
            init = real_buffer.sample(int(mb.rollout_batch_size))["observations"].cpu().numpy()
            transitions, rinfo = policy.rollout(init, rollout_length)
            fake_buffer.add_batch(**transitions)
            # the penalty the reference subtracts inside dynamics.step: recompute its mean on
            # the stored rollout from raw vs. penalized reward is not possible, so probe once
            m = min(1024, len(init))  # the first h*len(init) rollout rows start from init
            _, _, _, info = policy.dynamics.step(init[:m], transitions["actions"][:m])
            penalties.append(float(info["penalty"].mean()) if "penalty" in info else 0.0)
        batch = {
            "real": real_buffer.sample(real_n),
            "fake": fake_buffer.sample(batch_size - real_n),
        }
        loss = policy.learn(batch)
        if lr_scheduler is not None and (step + 1) % REFERENCE_EPOCH == 0:
            lr_scheduler.step()

        if (step + 1) % eval_every == 0 or step + 1 == n_steps:
            policy.eval()
            best, final, ediag = evaluate_policy(adapter, env, eval_steps, eval_eps)
            policy.train()
            point = {
                "gradient_steps": step + 1,
                "best": best,
                "final": final,
                "ref_no_action": ediag["eval/reference_no_action"],
                "penalty_mean": penalties[-1] if penalties else None,
                "rollout_reward_mean": float(rinfo.get("reward_mean", float("nan"))),
                "alpha": float(loss.get("alpha", float("nan"))),
                "critic_loss": float(loss.get("loss/critic1", float("nan"))),
                "actor_loss": float(loss.get("loss/actor", float("nan"))),
            }
            curve.append(point)
            if final < best_curve:
                best_curve, best_step = final, step + 1
                best_state = {k_: v_.detach().clone() for k_, v_ in policy.state_dict().items()}
            print(
                f"[{method} {step + 1:8d} grad steps] best={best:.6f} final={final:.6f}  "
                f"penalty={point['penalty_mean']:.3g} r_roll={point['rollout_reward_mean']:.3f}  "
                f"alpha={point['alpha']:.3g} critic={point['critic_loss']:.3g}  "
                f"{(time.time() - started) / 60:.1f} min",
                flush=True,
            )
            write_progress()
            if critic_diverged([p["critic_loss"] for p in curve]):
                write_progress(
                    aborted={
                        "gradient_steps": step + 1,
                        "critic_loss": point["critic_loss"],
                        "alpha": point["alpha"],
                        "rollout_reward_mean": point["rollout_reward_mean"],
                        "final": final,
                    }
                )
                print(
                    f"ABORTED ({method}) diverged at step {step + 1}: critic={point['critic_loss']:.3g} "
                    f"alpha={point['alpha']:.3g} r_roll={point['rollout_reward_mean']:.3f} final={final:.6f}",
                    flush=True,
                )
                print(f"done. output dir: {output_dir}")
                return

    # 3. the offline baselines' final protocol (seeded episodes, as the CQL/BC runs)
    policy.eval()
    best, final, ref, curves = evaluate(adapter, env, eval_steps, int(config.eval.final_episodes), seed)
    np.savez(output_dir / "eval_curves.npz", curves=curves)
    torch.save(policy.state_dict(), output_dir / "policy.pth")
    policy.dynamics.save(str(output_dir))
    payload = {
        "best": best,
        "final": final,
        "ref_no_action": ref,
        "episodes": int(config.eval.final_episodes),
    }
    if best_state is not None:
        last_state = {k_: v_.detach().clone() for k_, v_ in policy.state_dict().items()}
        policy.load_state_dict(best_state)
        policy.eval()
        b_best, b_final, _ref, b_curves = evaluate(adapter, env, eval_steps, int(config.eval.final_episodes), seed)
        np.savez(output_dir / "eval_curves_best.npz", curves=b_curves)
        torch.save(best_state, output_dir / "policy_best.pth")
        payload["best_ckpt"] = {"best": b_best, "final": b_final, "gradient_steps": best_step}
        print(f"BEST-CKPT ({method}) step={best_step}: best={b_best:.6f} final={b_final:.6f}", flush=True)
        policy.load_state_dict(last_state)
    write_progress(final=payload)
    print(
        f"FINAL ({method}) steps={eval_steps}: best={best:.6f} final={final:.6f} "
        f"(no-action {ref:.6f}, {int(config.eval.final_episodes)} episodes)",
        flush=True,
    )
    print(f"done. output dir: {output_dir}")


@hydra.main(version_base=None, config_path="conf", config_name="mopo")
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
    # the reference draws elites, model noise and the holdout split from np.random / torch
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = instantiate(config.env)  # measurement only: MOPO never steps the env for data
    env.reset(seed=seed)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    k = int(OmegaConf.select(config, "model.history", default=1) or 1)
    win_dim = k * obs_dim + (k - 1) * act_dim

    dataset = instantiate(config.dataset, env=env, env_factory=functools.partial(instantiate, config.env))
    bound = action_bound(config, "mopo")
    data = window_dataset(bound_actions(dataset.data, bound), k)
    data = normalise_rewards(data, OmegaConf.select(config, "mopo.reward_norm", default=None))
    if not bool(config.mopo.dataset_terminals):
        data["terminals"] = np.zeros_like(data["terminals"])
    n_rows = int(data["observations"].shape[0])
    print(
        f"device={device}  obs={env.observation_space} act={env.action_space}  window k={k} -> "
        f"policy input {win_dim}  dataset rows={n_rows}  terminals={int(data['terminals'].sum())}  "
        f"action bound={bound}",
        flush=True,
    )

    real_buffer = ReplayBuffer(n_rows, (win_dim,), np.float32, act_dim, np.float32, str(device))
    real_buffer.load_dataset(data)
    mopo = config.mopo
    rollout_length = int(mopo.rollout_length)
    fake_buffer = ReplayBuffer(
        int(mopo.rollout_batch_size) * rollout_length * int(mopo.model_retain_epochs),
        (win_dim,),
        np.float32,
        act_dim,
        np.float32,
        str(device),
    )

    policy = build_policy(win_dim, act_dim, config, device)
    adapter = policy_adapter(policy, k, act_dim, bound)

    train_model_based(
        config, mopo, policy, adapter, env, real_buffer, fake_buffer, output_dir, "mopo", started, k, seed
    )


if __name__ == "__main__":
    main()
