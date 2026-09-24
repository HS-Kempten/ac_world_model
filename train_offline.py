"""Offline-RL baselines (CQL, BC, IQL, TD3+BC) on the shared offline datasets.

The same ``OfflineDataset`` files and evaluation protocol (``evaluate``: median metric over
seeded episodes) as train_ac_wm / train_vanilla_wm, so a row here is comparable to AC-WM /
RG-WM. d3rlpy provides the algorithms (defaults are the papers' D4RL values, conf/offline.yaml).
Images are encoded by the soft-argmax keypoint trunk AC-WM uses
(``model.image_encoder=keypoint``; ``pixel`` is d3rlpy's Nature-DQN conv), vectors by an MLP;
``model.history=k`` stacks the policy input (``stack_window``).

After every epoch the policy is measured on a few episodes (the curve in ``progress.json``);
the best epoch is re-measured on the seeded final protocol (``best_ckpt``). Writes
``model.d3``, ``model_best.d3``, ``eval_curves.npz`` and ``progress.json`` to the run dir::

    python train_offline.py env=sphero algo=cql dataset.n_episodes=500
"""

import functools
import inspect
from dataclasses import dataclass, field
import json
import math
import os
import secrets
import time

import hydra
import numpy as np
import torch
import torch.nn as nn
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

import d3rlpy
from d3rlpy.algos import BCConfig, CQLConfig, IQLConfig, TD3PlusBCConfig
from d3rlpy.dataset import MDPDataset
from d3rlpy.logging import NoopAdapterFactory
from d3rlpy.models.encoders import (
    EncoderFactory,
    PixelEncoderFactory,
    VectorEncoderFactory,
    register_encoder_factory,
)
from d3rlpy.models.torch.encoders import Encoder, EncoderWithAction
from d3rlpy.preprocessing import (
    MultiplyRewardScaler,
    StandardObservationScaler,
    StandardRewardScaler,
)

from positioning_wms.data import env_metric
from positioning_wms.policy_eval import evaluate_policy
from positioning_wms.world_model import SpatialSoftmaxEncoder

# The paper's spelling of each algo.
ARM = {"cql": "CQL", "bc": "BC", "iql": "IQL", "td3bc": "TD3+BC"}


def _as_uint8(frames):
    """Image frames as the uint8 the encoders are fed: float frames in [0, 1] are scaled,
    uint8 frames passed through unchanged."""
    x = np.asarray(frames)
    if x.dtype == np.uint8:
        return x
    return (x * 255.0).clip(0, 255).astype(np.uint8)


def _mlp(sizes):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers)


class _KeypointNet(nn.Module):
    """Frame(s) -> soft-argmax keypoints -> MLP: the AC-WM image trunk (``SpatialSoftmaxEncoder``)
    under the policy's and the critics' MLP; the critics' action joins after the keypoints. The
    input is d3rlpy's float cast of the uint8 batch, 0..255, rescaled here; a window of ``k``
    frames arrives stacked on the channel axis (``k*C`` channels)."""

    def __init__(self, observation_shape, feature_size, hidden_units, n_kp, action_size=0):
        super().__init__()
        self.trunk = SpatialSoftmaxEncoder(
            tuple(observation_shape), int(feature_size), n_kp=int(n_kp), channels_last=False
        )
        self.mlp = _mlp([int(feature_size) + int(action_size), *[int(h) for h in hidden_units]])

    def forward(self, x, action=None):
        h = torch.relu(self.trunk(x / 255.0))
        if action is not None:
            h = torch.cat([h, action], dim=-1)
        return self.mlp(h)


class _KeypointEncoder(Encoder):
    def __init__(self, observation_shape, feature_size, hidden_units, n_kp):
        super().__init__()
        self.net = _KeypointNet(observation_shape, feature_size, hidden_units, n_kp)

    def forward(self, x):
        return self.net(x)


class _KeypointEncoderWithAction(EncoderWithAction):
    def __init__(self, observation_shape, action_size, feature_size, hidden_units, n_kp):
        super().__init__()
        self.net = _KeypointNet(observation_shape, feature_size, hidden_units, n_kp, action_size)

    def forward(self, x, action):
        return self.net(x, action)


@dataclass()
class KeypointEncoderFactory(EncoderFactory):
    """d3rlpy factory for ``_KeypointEncoder``, registered at import so that saved models
    reload; ``feature_size`` is the width the keypoints are projected to before the MLP."""

    feature_size: int = 32
    hidden_units: list[int] = field(default_factory=lambda: [256, 256])
    n_kp: int = 32

    def create(self, observation_shape):
        assert len(observation_shape) == 3, observation_shape
        return _KeypointEncoder(observation_shape, self.feature_size, self.hidden_units, self.n_kp)

    def create_with_action(self, observation_shape, action_size, discrete_action=False):
        assert len(observation_shape) == 3 and not discrete_action
        return _KeypointEncoderWithAction(
            observation_shape, action_size, self.feature_size, self.hidden_units, self.n_kp
        )

    @staticmethod
    def get_type():
        return "keypoint"


register_encoder_factory(KeypointEncoderFactory)


def make_encoder(is_image, config):
    """The encoder factory for the observation: an MLP for vectors, the trunk named by
    ``model.image_encoder`` for images (``keypoint``, the AC-WM trunk, or ``pixel``)."""
    hidden = list(OmegaConf.select(config, "hidden_units", default=[256, 256]))
    if not is_image:
        return VectorEncoderFactory(hidden_units=hidden)
    name = str(OmegaConf.select(config, "model.image_encoder", default="pixel"))
    if name == "keypoint":
        return KeypointEncoderFactory(hidden_units=hidden)
    if name == "pixel":
        return PixelEncoderFactory()
    raise ValueError(f"model.image_encoder={name!r}: use keypoint or pixel")


def _reward_scaler(spec):
    """``reward_scaler`` of conf/offline.yaml: null (none), ``standard`` (z-score over the
    dataset) or a number (constant multiplier)."""
    if spec is None or spec == "null":
        return None
    if isinstance(spec, str):
        if spec.lower() == "standard":
            return StandardRewardScaler()
        raise ValueError(f"reward_scaler {spec!r}: use null, 'standard' or a number")
    return MultiplyRewardScaler(multiplier=float(spec))


def _block(config, name):
    """The algo's hyperparameter block of conf/offline.yaml (empty when absent)."""
    b = OmegaConf.select(config, name, default=None)
    return {} if b is None else OmegaConf.to_container(b, resolve=True)


def build_algo_config(algo_name, enc, config, is_image=False):
    """The d3rlpy config of ``algo_name`` with the encoder ``enc`` and the matching block of
    ``config`` (conf/offline.yaml); CQL and BC keep d3rlpy's defaults. On images TD3+BC's
    state normalisation is skipped (a per-pixel z-score would break the 0..255 rescaling)."""
    batch = int(config.batch_size)
    rs = _reward_scaler(OmegaConf.select(config, "reward_scaler", default=None))
    gamma = float(OmegaConf.select(config, "gamma", default=0.99))
    if algo_name == "cql":
        return CQLConfig(
            actor_encoder_factory=enc,
            critic_encoder_factory=enc,
            batch_size=batch,
            gamma=gamma,
            reward_scaler=rs,
        )
    if algo_name == "bc":
        return BCConfig(encoder_factory=enc, batch_size=batch)
    if algo_name == "iql":
        b = _block(config, "iql")
        return IQLConfig(
            actor_encoder_factory=enc,
            critic_encoder_factory=enc,
            value_encoder_factory=enc,
            batch_size=batch,
            gamma=gamma,
            actor_learning_rate=float(b.get("actor_lr", 3e-4)),
            critic_learning_rate=float(b.get("critic_lr", 3e-4)),
            expectile=float(b.get("expectile", 0.7)),
            weight_temp=float(b.get("weight_temp", 3.0)),
            max_weight=float(b.get("max_weight", 100.0)),
            reward_scaler=rs,
        )
    if algo_name == "td3bc":
        b = _block(config, "td3bc")
        return TD3PlusBCConfig(
            actor_encoder_factory=enc,
            critic_encoder_factory=enc,
            batch_size=batch,
            gamma=gamma,
            actor_learning_rate=float(b.get("actor_lr", 3e-4)),
            critic_learning_rate=float(b.get("critic_lr", 3e-4)),
            alpha=float(b.get("alpha", 2.5)),
            target_smoothing_sigma=float(b.get("target_smoothing_sigma", 0.2)),
            target_smoothing_clip=float(b.get("target_smoothing_clip", 0.5)),
            update_actor_interval=int(b.get("update_actor_interval", 2)),
            # the TD3+BC paper normalises the states (its one preprocessing step); the
            # scaler is fitted on the dataset inside fitter() and saved with the model
            observation_scaler=(
                StandardObservationScaler()
                if b.get("normalize_observations", True) and not is_image
                else None
            ),
            reward_scaler=rs,
        )
    raise ValueError(f"unknown algo {algo_name!r}; use one of {sorted(ARM)}")


def diverged(losses):
    """The abort criterion of the epoch loop: any non-finite epoch-mean loss."""
    return any(not math.isfinite(float(v)) for v in losses.values())


class Plateau:
    """Stop before ``n_steps`` once the in-training curve stops improving. The curve value is
    the median ``final`` metric of the short evaluation after each epoch, smoothed by a running
    median over the last ``window`` evaluations; the run stops once it has not improved by
    ``min_rel_improve`` (relative) for ``patience`` epochs, never before ``min_steps``, or when
    ``max_minutes`` of wall clock have passed. ``patience: null`` and ``max_minutes: null``
    (the defaults) reproduce a fixed budget."""

    def __init__(self, patience=None, min_steps=0, min_rel_improve=0.1, window=5, max_minutes=None):
        self.patience = None if patience is None else int(patience)
        self.min_steps, self.window = int(min_steps), int(window)
        self.min_rel_improve = float(min_rel_improve)
        self.max_minutes = None if max_minutes is None else float(max_minutes)
        self.values, self.best, self.since = [], math.inf, 0

    @classmethod
    def from_config(cls, config):
        b = _block(config, "stop")
        return cls(**{k: b[k] for k in ("patience", "min_steps", "min_rel_improve", "window", "max_minutes") if k in b})

    def describe(self):
        return {
            "patience": self.patience,
            "min_steps": self.min_steps,
            "min_rel_improve": self.min_rel_improve,
            "window": self.window,
            "max_minutes": self.max_minutes,
        }

    def update(self, steps, value, minutes):
        """Record one evaluation; the reason to stop now, or None."""
        self.values.append(float(value))
        smoothed = float(np.median(self.values[-self.window :]))
        if smoothed < self.best * (1.0 - self.min_rel_improve):  # best starts at inf
            self.best, self.since = smoothed, 0
        else:
            self.since += 1
        if self.max_minutes is not None and minutes >= self.max_minutes:
            return "max_minutes"
        if self.patience is not None and steps >= self.min_steps and self.since >= self.patience:
            return "plateau"
        return None


# the run dir / wandb id, as in train_vanilla_wm/train_ac_wm (replace=True: harmless if
# another trainer already registered it in the same process)
OmegaConf.register_new_resolver(
    "rand_id",
    lambda: "".join(secrets.choice("0123456789abcdefghijklmnopqrstuvwxyz") for _ in range(8)),
    replace=True,
)


def stack_window(frames, actions, k, is_image):
    """The policy input from the last ``k`` frames and the ``k-1`` actions between them -- the
    AC-WM encoder's window ``h_t = (o_{t-k+1}, a_{t-k+1}, ..., a_{t-1}, o_t)``, padded with the
    first frame and zero actions before the episode start. Vector observations are concatenated
    with the actions; images are stacked along the channel axis and the actions dropped."""
    frames = list(frames)[-k:]
    actions = list(actions)[-(k - 1) :] if k > 1 else []
    assert k == 1 or actions, "stack_window needs at least one action (a zero one at t=0)"
    while len(frames) < k:
        frames.insert(0, frames[0])
        actions.insert(0, np.zeros_like(actions[0]))
    if is_image:
        return np.concatenate(frames, axis=0)  # (k*C, H, W)
    parts = []
    for i, f in enumerate(frames):
        parts.append(np.asarray(f, np.float32).ravel())
        if i < k - 1:
            a = actions[i]
            parts.append(np.asarray(a, np.float32).ravel())
    return np.concatenate(parts)


class _SB3Adapter:
    """Wrap a d3rlpy algo in the ``predict(obs, deterministic=True) -> (action, None)``
    interface ``evaluate_policy`` expects; with ``history > 1`` it keeps the window of the
    episode's frames and its own actions, ``reset`` starts a new episode. ``n_probe`` takes
    that many random actions of magnitude ``probe_scale`` at the start of each episode (the
    protocol AC-WM is evaluated under), so a ``k > 1`` window is filled with exploratory
    rather than near-deterministic actions. Off by default.
    """

    def __init__(self, algo, is_image, history=1, n_actions=None, n_probe=0, probe_scale=1.0):
        self.algo, self.is_image, self.k = algo, is_image, int(history)
        self.n_actions = n_actions
        self.n_probe, self.probe_scale = int(n_probe), float(probe_scale)
        self.reset()

    def reset(self, seed=None):
        """Start a new episode; ``seed`` makes the probes reproducible per episode."""
        self.frames, self.actions, self.t = [], [], 0
        self.rng = np.random.default_rng(seed)

    def predict(self, obs, deterministic=True):
        x = np.asarray(obs)
        if self.is_image:
            x = _as_uint8(x)
        if self.k > 1:
            self.frames.append(x)
            acts = self.actions if self.actions else [np.zeros(self.n_actions, np.float32)]
            x = stack_window(self.frames, acts, self.k, self.is_image)
        if self.t < self.n_probe:
            # the same draw as the AC-WM protocol; recorded in the window like any action
            d = self.n_actions if self.n_actions else self.algo.predict(x[None])[0].shape[0]
            a = (self.rng.uniform(-1, 1, size=int(d)) * self.probe_scale).astype(np.float32)
        else:
            a = self.algo.predict(x[None])[0].astype(np.float32)
        self.t += 1
        if self.k > 1:
            self.actions.append(a)
        return a, None


def _stack_dataset(data, is_image, k):
    """Windowed observations for the whole dataset; the window restarts at every episode
    boundary (a timeout or a terminal) and is padded there."""
    obs, acts = data["observations"], data["actions"]
    ends = data["timeouts"].astype(bool) | data["terminals"].astype(bool)
    out, frames, actions = [], [], []
    for i in range(obs.shape[0]):
        frames.append(obs[i])
        out.append(stack_window(frames, actions if actions else [np.zeros_like(acts[i])], k, is_image))
        actions.append(acts[i])
        if ends[i]:
            frames, actions = [], []
    return np.stack(out)


def _to_mdp(data, is_image, history=1):
    """The dataset's D4RL arrays as a d3rlpy MDPDataset: images as uint8, ``history > 1``
    windows the observations (``stack_window``)."""
    obs = data["observations"]
    if is_image:
        obs = _as_uint8(obs)
    if int(history) > 1:
        obs = _stack_dataset({**data, "observations": obs}, is_image, int(history))
    terminals = data["terminals"].astype(np.float32)
    # anchored episodes end on the same step with both a terminal (the anchor sits at the
    # goal) and a timeout (episode boundary); d3rlpy requires them disjoint, and it splits
    # episodes on either, so demote the coincident timeout -- the terminal already cuts it.
    timeouts = (data["timeouts"].astype(np.float32) * (1.0 - terminals)).astype(np.float32)
    # MDPDataset reconstructs transitions from (obs, action, reward, terminal, timeout);
    # next_observations are implied by the following row, which holds within an episode.
    return MDPDataset(
        observations=obs.astype(np.uint8 if is_image else np.float32),
        actions=data["actions"].astype(np.float32),
        rewards=data["rewards"].astype(np.float32),
        terminals=terminals,
        timeouts=timeouts,
    )


def evaluate(model, env, steps, episodes, seed):
    """Median (best, final, no-action reference) of ``env_metric`` over seeded episodes, plus
    the ``(episodes, steps+1)`` metric curves -- the convention of train_ac_wm's ``evaluate``."""
    previous_max = env.max_steps
    env.max_steps = int(steps)
    seeds = np.random.default_rng(seed).integers(1 << 30, size=int(episodes))
    # a windowed adapter that probes wants the episode seed, so the random probes are part of
    # the protocol rather than of the process's RNG state; world models take no argument
    takes_seed = hasattr(model, "reset") and "seed" in inspect.signature(model.reset).parameters
    curves = []
    try:
        for s in seeds:
            obs, _info = env.reset(seed=int(s))
            if takes_seed:
                model.reset(seed=int(s))
            elif hasattr(model, "reset"):
                model.reset()
            m = [env_metric(env)]
            for _ in range(int(steps)):
                action, _ = model.predict(obs, deterministic=True)
                obs, _r, term, trunc, _info = env.step(action)
                m.append(env_metric(env))
                if term or trunc:
                    break
            curves.append(m)
    finally:
        env.max_steps = previous_max
    n = max(len(m) for m in curves)
    curves = np.array([np.concatenate([m, np.full(n - len(m), m[-1])]) for m in curves])
    return (
        float(np.median(curves.min(axis=1))),
        float(np.median(curves[:, -1])),
        float(np.median(curves[:, 0])),
        curves,
    )


@hydra.main(version_base=None, config_path="conf", config_name="offline")
def main(config: DictConfig) -> None:
    d3rlpy.seed(int(config.seed))
    env = instantiate(config.env)
    env.reset(seed=int(config.seed))

    dataset = instantiate(config.dataset, env=env, env_factory=functools.partial(instantiate, config.env))
    is_image = dataset.data["observations"].ndim == 4
    history = int(OmegaConf.select(config, "model.history", default=1) or 1)
    mdp = _to_mdp(dataset.data, is_image, history)
    shape = tuple(mdp.episodes[0].observations.shape[1:]) if mdp.episodes else "?"
    print(f"observation window k={history}: policy input shape {shape}", flush=True)

    enc = make_encoder(is_image, config)
    print(f"encoder: {type(enc).__name__}", flush=True)
    algo_name = str(config.algo).lower()
    cfg = build_algo_config(algo_name, enc, config, is_image)

    # Fail loudly rather than silently becoming a CPU run. A GPU that fell off the bus makes cuInit fail for every process started afterwards: torch then reports
    # no CUDA and this trainer would quietly continue on the CPU at a fraction of the speed, with
    # nothing in the log but a device string. The model-based trainers have the same guard;
    # pass allow_cpu=true for the CPU smoke tests.
    if not torch.cuda.is_available() and not bool(OmegaConf.select(config, "allow_cpu", default=False)):
        raise RuntimeError(
            "CUDA is not available and allow_cpu is not set, so this would be a CPU run. "
            f"torch={torch.__version__} built for CUDA {torch.version.cuda}; check `nvidia-smi -L` "
            "(a card that has fallen off the bus breaks CUDA for every new process), or pass "
            "allow_cpu=true to proceed anyway."
        )
    algo = cfg.create(device="cuda:0" if torch.cuda.is_available() else "cpu:0")
    n_steps, per_epoch = int(config.n_steps), int(config.n_steps_per_epoch)
    eval_steps = int(config.eval.steps)
    curve_eps = int(OmegaConf.select(config, "eval.curve_episodes", default=10) or 10)
    n_actions = int(env.action_space.shape[0])
    # random probes at the start of each evaluated episode (_SB3Adapter): 0 = none; a window of k>1 wants k-1, the protocol AC-WM is evaluated under
    n_probe = int(OmegaConf.select(config, "eval.n_probe", default=0) or 0)
    probe_scale = float(OmegaConf.select(config, "eval.a_scale", default=1.0) or 1.0)
    stop = Plateau.from_config(config)
    out = os.getcwd()  # hydra.job.chdir=true: the run dir
    started = time.time()
    curve = []
    steps_done = 0
    stopped = None

    def write_progress(final=None, aborted=None):
        # progress.json in the trainers' shape, so the same readers pick these runs up;
        # rewritten after every epoch, so a killed run still leaves its curve
        payload = {
            "method": algo_name,
            "history": history,
            "seed": int(config.seed),
            "eval_steps": eval_steps,
            "curve_x": "gradient_steps",
            "curve": curve,
            "final": final,
            "cost": {"gradient_steps": steps_done, "wall_clock_minutes": (time.time() - started) / 60.0},
            "budget": {"n_steps": n_steps, **stop.describe()},
        }
        if stopped is not None:
            payload["stopped"] = stopped
        if aborted is not None:
            payload["aborted"] = aborted
        with open(os.path.join(out, "progress.json"), "w") as f:
            json.dump(payload, f, indent=2)

    # epoch by epoch (fitter is fit's generator): losses of the epoch, then a short
    # measurement -- the curve over gradient steps. NoopAdapterFactory: no d3rlpy_logs/
    # directory with a model checkpoint per epoch.
    model = None
    best_curve, best_step = float("inf"), None
    for epoch, metrics in algo.fitter(
        mdp,
        n_steps=n_steps,
        n_steps_per_epoch=per_epoch,
        logger_adapter=NoopAdapterFactory(),
        show_progress=False,
    ):
        if model is None:  # the impl exists after the first epoch
            model = _SB3Adapter(algo, is_image, history, n_actions, n_probe, probe_scale)
        losses = {k: float(v) for k, v in metrics.items() if not k.startswith("time_")}
        steps_done = min(epoch * per_epoch, n_steps)
        if diverged(losses):
            write_progress(aborted={"gradient_steps": steps_done, "losses": losses})
            print(f"ABORTED ({algo_name}) non-finite loss at step {steps_done}: {losses}", flush=True)
            print(f"done. output dir: {out}")
            return
        best, final, ediag = evaluate_policy(model, env, eval_steps, curve_eps)
        curve.append(
            {
                "gradient_steps": steps_done,
                "best": best,
                "final": final,
                "ref_no_action": ediag["eval/reference_no_action"],
                **losses,
            }
        )
        # Keep the best epoch as well as the last one. The offline-RL literature commonly reports
        # the checkpoint that evaluated best during training; our own method early-stops on a
        # held-out fifth, so reporting only the last epoch would give the baselines the weaker of
        # two conventions. The selection uses the short in-training measurement, so the CHOICE is
        # optimistic -- which is why the chosen checkpoint is measured again at the end on the full
        # seeded protocol, independently of the episodes that selected it.
        if final < best_curve:
            best_curve, best_step = final, steps_done
            try:
                algo.save(os.path.join(out, "model_best.d3"))
            except Exception as e:
                print(f"warn: best-checkpoint save failed: {e}", flush=True)
        shown = ", ".join(f"{k}={v:.3g}" for k, v in losses.items() if "loss" in k)
        print(
            f"[{algo_name} {steps_done:8d} grad steps] best={best:.6f} final={final:.6f}  {shown}  "
            f"{(time.time() - started) / 60:.1f} min",
            flush=True,
        )
        reason = stop.update(steps_done, final, (time.time() - started) / 60.0)
        if reason is not None:
            stopped = {"reason": reason, "gradient_steps": steps_done}
            print(f"STOP ({algo_name}) {reason} at {steps_done} grad steps", flush=True)
            write_progress()
            break
        write_progress()
    if stopped is None:
        stopped = {"reason": "n_steps", "gradient_steps": steps_done}

    best, final, ref, curves = evaluate(model, env, eval_steps, int(config.eval.episodes), int(config.seed))
    np.savez(os.path.join(out, "eval_curves.npz"), curves=curves)
    try:
        algo.save(os.path.join(out, "model.d3"))  # re-evaluate without retraining
    except Exception as e:  # saving is a convenience, never fail the run over it
        print(f"warn: model save failed: {e}", flush=True)
    payload = {"best": best, "final": final, "ref_no_action": ref, "episodes": int(config.eval.episodes)}

    # the best epoch, measured again on the same seeded protocol
    ckpt = os.path.join(out, "model_best.d3")
    if best_step is not None and os.path.exists(ckpt):
        import torch as _torch

        algo_b = d3rlpy.load_learnable(ckpt, device="cuda:0" if _torch.cuda.is_available() else "cpu:0")
        model_b = _SB3Adapter(algo_b, is_image, history, n_actions, n_probe, probe_scale)
        b_best, b_final, _ref, b_curves = evaluate(
            model_b, env, eval_steps, int(config.eval.episodes), int(config.seed)
        )
        np.savez(os.path.join(out, "eval_curves_best.npz"), curves=b_curves)
        payload["best_ckpt"] = {"best": b_best, "final": b_final, "gradient_steps": best_step}
        print(
            f"BEST-CKPT ({algo_name}) step={best_step}: best={b_best:.6f} final={b_final:.6f}",
            flush=True,
        )
    write_progress(final=payload)
    print(
        f"FINAL ({algo_name}) steps={eval_steps}: best={best:.6f} final={final:.6f} "
        f"(no-action {ref:.6f}, {int(config.eval.episodes)} episodes)",
        flush=True,
    )
    print(f"done. output dir: {out}")


if __name__ == "__main__":
    main()
