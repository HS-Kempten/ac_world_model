"""Offline training of the action-coordinate world model (AC-WM).

Learns an encoder whose latent follows linear additive dynamics ``z_{t+1} = z_t + B_W a_t``
with the goal at the origin (``ActionCoordinateWorldModel``), on the goal-anchored random
walks of ``OfflineDataset``. Training targets are the level ``O(x)`` from the dataset's
``infos/objective`` channel, not the step rewards (``level_targets``). At test time
``model.min_probes`` random steps identify the episode's ``B_W``, then the closed-form
one-step planner runs; ``B_W`` is context, not a weight.

``online.enabled=true`` adds the hybrid loop (``run_online``): the stored episodes seed the
buffer, then the controller collects the rest in rounds. ``online.random_seed_episodes>0``
is the pure online mode: no stored file, a random-walk seed, and the anchor comes from the
controller's own frames under ``online.anchor_tol``.

Writes ``ac_wm_model.pt``, ``eval_curves.npz`` and ``progress.json`` to the run dir::

    python train_ac_wm.py env=beam_alignment dataset.n_episodes=500 [online.enabled=true]
"""

import contextlib
import functools
import json
import warnings
import secrets
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from positioning_wms.data import env_metric
from positioning_wms.models import LatentRewardPredictor
from positioning_wms.world_model import (
    HistoryEncoder,
    ActionCoordinateWorldModel,
    PhaseStepEncoder,
    SharpnessEncoder,
    SpatialSoftmaxEncoder,
    SpectralEncoder,
    StateEncoder,
    get_device,
)

IMAGE_ENCODERS = {
    # soft-argmax keypoints: right when the thing to locate *moves* (bolt, cheetah)
    "keypoint": SpatialSoftmaxEncoder,
    # strided convs keeping a coarse spatial grid: for observations that encode the state
    # as blur rather than position
    "sharpness": SharpnessEncoder,
    # per-block radial power spectrum, i.e. a spatially resolved MTF -- the statistic blur
    # *is*. Measured on optiland images: the unsupervised latent reaches R^2 0.22 against
    # 0.06 for keypoints, which collapse there.
    "spectral": SpectralEncoder,
    # interferobot-only: per-pixel temporal DFT of the forward scan (contrast + local phase
    # gradient), see PhaseStepEncoder. Not a general image trunk -- obs_shape must be the
    # (n_frames, H, W) piezo-scan stack, not an (H, W, C)/(C, H, W) snapshot.
    "phase_step": PhaseStepEncoder,
}

# wandb-style 8-char run id, drawn at launch for the run dir name; main()
# reads it back from the dir and hands it to wandb.init(id=...), so folder
# name and wandb run id are the same. Hydra resolves run.dir exactly once.
# replace=True: load_run imports both trainers, which both register this.
OmegaConf.register_new_resolver(
    "rand_id",
    lambda: "".join(secrets.choice("0123456789abcdefghijklmnopqrstuvwxyz") for _ in range(8)),
    replace=True,
)


# The run dir's mode tag: "offline" (byte-identical to the old literal) or, for the hybrid,
# "online9x500" (rounds x episodes per round) or "online9r5000" (rounds, total episodes) when
# the round size is derived from online.total_episodes; the trailing <n_episodes>_<T> of the
# pattern then names the SEED data.
def _ac_wm_mode(enabled, rounds, per_round, total=None):
    if not bool(enabled):
        return "offline"
    if per_round is not None:
        return f"online{int(rounds)}x{int(per_round)}"
    return f"online{int(rounds)}r{int(total)}"


OmegaConf.register_new_resolver("ac_wm_mode", _ac_wm_mode, replace=True)


# The trailing "<n_episodes>_<T>" of the run dir names the seed data. Offline and hybrid runs
# keep the literal "<dataset.n_episodes>_<dataset.T>" (byte-identical dir names); the pure
# online mode (online.random_seed_episodes > 0) never opens the dataset store, so its tag
# names the random seed instead: "rnd<random_seed_episodes>_<T>".
def _ac_wm_seed_tag(enabled, random_seed, T_online, n_episodes, T):
    if bool(enabled) and random_seed is not None and int(random_seed) > 0:
        return f"rnd{int(random_seed)}_{int(T if T_online is None else T_online)}"
    return f"{n_episodes}_{T}"


OmegaConf.register_new_resolver("ac_wm_seed_tag", _ac_wm_seed_tag, replace=True)


def anchor_schedule(start, end, rounds, r):
    """Anchor tolerance of round ``r``: ``end`` throughout when no ``start`` is set, otherwise
    a geometric schedule from ``start`` at round 0 to ``end`` at the last round -- the
    tolerance that decides which controller frames L_tgt pins to the origin is wide while the
    controller is coarse and shrinks with the rounds (conf/ac_wm.yaml, online.anchor_tol_start)."""
    if start is None:
        return float(end)
    frac = r / max(int(rounds), 1)
    return float(start) * (float(end) / float(start)) ** frac


def build_model(config, obs_shape, n_actions, device):
    """Build the model for one observation shape: ``(o_dim,)`` selects the MLP state encoder,
    an image shape the encoder named by ``model.image_encoder``. The latent width is
    ``model.z_dim`` (default ``n_actions``); below the action dimension ``B`` is
    ``z_dim x n_actions`` and the planner takes the minimum-norm action. ``model.history`` is
    the window length ``k``: above 1 the encoder becomes the per-frame trunk of a
    :class:`HistoryEncoder`. Observations even in the position need ``k >= 3``."""
    obs_shape = (int(obs_shape),) if np.isscalar(obs_shape) else tuple(int(s) for s in obs_shape)
    n_actions = int(n_actions)
    z_dim = config.model.get("z_dim", None)
    d = n_actions if z_dim is None else int(z_dim)
    history = int(config.model.history)
    frame_width = int(config.model.frame_features) if history > 1 else d
    if len(obs_shape) >= 3:
        encoder = IMAGE_ENCODERS[str(config.model.image_encoder)](obs_shape, frame_width)
    else:
        encoder = StateEncoder(obs_shape, frame_width, hidden=tuple(config.model.encoder_hidden))
    if history > 1:
        encoder = HistoryEncoder(
            encoder,
            n_actions=n_actions,
            history=history,
            d=d,
            hidden=int(config.model.history_hidden),
        )
    model = ActionCoordinateWorldModel(
        encoder,
        n_actions=n_actions,
        reward=LatentRewardPredictor(hidden_dim=int(config.model.reward_hidden)),
        ridge=float(config.model.ridge),
        fit_b=bool(config.model.get("fit_b", True)),
        shared_b=bool(config.model.shared_b),
    ).to(device)
    model.reward(torch.zeros(1, d, device=device))  # materialize the LazyLinear
    return model


@torch.no_grad()
def controller_episode(
    env,
    model,
    rng,
    steps,
    n_probe,
    a_scale,
    device,
    seed=None,
    plan_clip=None,
    explore_std=0.0,
    explore_eps=0.0,
    plan_reg=None,
    policy="closed",
):
    """One control episode: random probes only as long as the model needs, then planning.

    ``n_probe=None`` takes exactly ``model.min_probes`` random steps: ``k-1`` to fill the
    encoder's window plus ``n_actions`` to identify a fitted ``B``, none for ``k=1`` with
    ``B=I``; an integer forces at least that many. ``B`` is refitted every step on the full
    episode history. Returns a dict: ``obs`` ``(steps+1, *o)``, ``acts`` ``(steps, n_a)``,
    ``metric`` ``(steps+1,)``, ``objective`` ``(steps+1,)`` (the level ``O(x)``, NaN without
    ``compute_objective``) and ``position``.

    ``plan_clip`` bounds the planned step separately from the probing magnitude ``a_scale``.
    ``explore_std`` adds Gaussian noise to the planned actions, ``explore_eps`` replaces a
    planned step by a random one with that probability (the rng is only consumed when they
    are positive). ``plan_reg`` overrides the closed-form damping; ``policy="lp"`` uses the
    exact step-optimal action for the box action set (a linear program).
    """
    o, _info = env.reset(seed=seed)
    d = env.action_space.shape[0]
    has_obj = hasattr(env, "compute_objective")
    objective = [float(env.compute_objective()) if has_obj else float("nan")]
    obs, acts, metrics = [np.asarray(o, np.float32)], [], [env_metric(env)]
    positions = [np.asarray(getattr(env, "r", np.nan), dtype=np.float64)]
    first_plan = model.min_probes if n_probe is None else max(int(n_probe), model.min_probes)
    clip = a_scale if plan_clip is None else float(plan_clip)
    for t in range(int(steps)):
        if t < first_plan:
            a = (rng.uniform(-1, 1, size=d) * a_scale).astype(np.float32)
        else:
            o_hist = torch.as_tensor(np.array(obs))[None].to(device)
            a_hist = torch.as_tensor(np.array(acts, dtype=np.float32))[None].to(device)
            z = model.encode(o_hist, a_hist)
            B = model.fit_B(z, model.aligned_actions(a_hist))
            if policy == "lp":
                a = model.plan_action_lp(z[:, -1], B, action_clip=clip)[0].cpu().numpy()
            elif plan_reg is None:
                a = model.plan_action(z[:, -1], B, action_clip=clip)[0].cpu().numpy()
            else:
                a = model.plan_action(z[:, -1], B, action_clip=clip, reg=float(plan_reg))[0]
                a = a.cpu().numpy()
            if explore_std > 0:
                a = np.clip(a + rng.normal(0.0, explore_std, size=d), -clip, clip)
            if explore_eps > 0 and rng.uniform() < explore_eps:
                a = rng.uniform(-1, 1, size=d) * a_scale
            a = a.astype(np.float32)
        o, _r, _term, _trunc, _info = env.step(a)
        obs.append(np.asarray(o, np.float32)), acts.append(a)
        metrics.append(env_metric(env))
        positions.append(np.asarray(getattr(env, "r", np.nan), dtype=np.float64))
        objective.append(float(env.compute_objective()) if has_obj else float("nan"))
    return {
        "obs": np.array(obs, dtype=np.float32),
        "acts": np.array(acts, dtype=np.float32).reshape(int(steps), d),
        "metric": np.array(metrics),
        "objective": np.array(objective),
        # the measured quantity itself, not only its distance to the optimum: a target set
        # of more than one point is a question about *where* an episode stopped
        "position": np.array(positions),
    }


@torch.no_grad()
def run_episode(
    env,
    model,
    rng,
    steps,
    n_probe,
    a_scale,
    device,
    seed=None,
    plan_clip=None,
    plan_reg=None,
    policy="closed",
):
    """The metric curve of one control episode (see :func:`controller_episode`)."""
    return controller_episode(
        env,
        model,
        rng,
        steps,
        n_probe,
        a_scale,
        device,
        seed,
        plan_clip,
        plan_reg=plan_reg,
        policy=policy,
    )["metric"]


@torch.no_grad()
def anchor_report(model, obs, a, at_goal):
    """Is the anchor at the latent origin, and would the planner stay there? ``L_tgt`` pins
    ``z = 0`` at the anchor frames and the plan drives ``z`` to ``0``, so a misplaced anchor
    misplaces the planner's target. On held-out episodes: ``anchor_norm`` median ||z|| over
    anchor frames; ``rel`` that over the median ||z|| of all frames; ``is_min`` fraction of
    episodes whose anchor frame has the smallest ||z||; ``hold`` median action the planner
    commands *at* the anchor, in action units (1.0 = a full step), before the clip.
    """
    was_training = model.training
    model.eval()
    at_goal = at_goal[:, model.warmup :]
    if not bool(at_goal.any()):
        # nothing is flagged (pure online mode before the controller has earned an anchor, a
        # random hold-out): there is no anchor to report on, and torch.median of an empty
        # tensor raises rather than returning NaN
        model.train(was_training)
        return {k: float("nan") for k in ("anchor_norm", "rel", "is_min", "hold")}
    z = model.encode(obs, a)
    B = model.fit_B(z, model.aligned_actions(a))
    norms = z.norm(dim=-1)
    has_anchor = at_goal.any(dim=1)
    # one plan per anchor frame, with that episode's own B
    B_frames = B.unsqueeze(1).expand(-1, z.shape[1], -1, -1)
    hold = model.plan_action(z[at_goal], B_frames[at_goal], action_clip=float("inf"))
    out = {
        "anchor_norm": float(norms[at_goal].median()),
        "rel": float(norms[at_goal].median() / norms.median().clamp_min(1e-8)),
        "is_min": float((norms[has_anchor].argmin(dim=1) == at_goal[has_anchor].float().argmax(dim=1)).float().mean()),
        "hold": float(hold.abs().amax(dim=-1).median()),
    }
    model.train(was_training)
    return out


def evaluate(env, model, cfg, device, seed):
    """Median (best, final) metric over planned eval episodes. Returns ``(summary, curves)``:
    the medians that go into progress.json, and the raw ``(episodes, steps+1)`` metric array
    persisted to ``eval_curves.npz``; column 0 is the no-action reference after reset."""
    model.eval()
    if int(cfg.episodes) == 0:
        # Explicitly no evaluation: the run trains and checkpoints, and the control result is
        # reported as missing rather than as a number nothing measured. Used to train on
        # stored hardware data without the robot -- evaluate the checkpoint later, at the
        # bench, with positioning_wms.data.load_run.
        print("[plan] evaluation skipped (eval.episodes=0)", flush=True)
        out = {"best": None, "final": None, "ref_no_action": None, "skipped": True}
        return out, np.empty((0, int(cfg.steps) + 1), dtype=np.float64)
    seeds = np.random.default_rng(seed).integers(1 << 30, size=int(cfg.episodes))
    rng = np.random.default_rng(seed + 1)
    curves = np.array(
        [
            run_episode(
                env,
                model,
                rng,
                cfg.steps,
                cfg.get("n_probe"),
                cfg.a_scale,
                device,
                seed=int(s),
                plan_clip=cfg.get("plan_clip"),
                plan_reg=cfg.get("plan_reg"),
            )
            for s in seeds
        ]
    )
    out = {
        "best": float(np.median(curves.min(axis=1))),
        "final": float(np.median(curves[:, -1])),
        "ref_no_action": float(np.median(curves[:, 0])),
    }
    print(
        f"[plan] final={out['final']:.6f}  best={out['best']:.6f}  "
        f"(start {out['ref_no_action']:.6f}, {cfg.episodes} episodes)",
        flush=True,
    )
    return out, curves


def level_targets(dataset, config, n_ep, T):
    """Training targets of a stored dataset: the reward level ``R`` ``(n, T)`` and the at-goal
    flags ``(n, T+1)``. With the objective channel the level is ``-O(x)`` (standardized by the
    caller) and a frame is at the goal when ``exp(O) < train.goal_tol``; without it the step
    rewards are the level and the flags are ``infos/metric < goal_tol`` (metric units).
    Episodes are stored goal-ward: the anchor is the last frame; frame 0 has no stored level,
    so its flag is False."""
    objective = dataset.data["infos/objective"].reshape(n_ep, T)
    if not np.isnan(objective).any():
        R = torch.as_tensor(-objective, dtype=torch.float32)
        near = np.exp(objective) - 1.0e-12 < float(config.train.goal_tol)
    else:
        _, _, step_rewards, metric = dataset.episodes
        R = torch.as_tensor(step_rewards, dtype=torch.float32)
        near = metric < float(config.train.goal_tol)
    if str(config.train.at_goal_source) == "terminals":
        # The collector knows which frame is the anchor and marks it; use that instead of a
        # threshold. Needed wherever the metric has no env-independent scale -- optiland's
        # is an absolute MTF gap whose size is set by the episode's defects, so no fixed
        # goal_tol means "at the optimum" there.
        if not bool(dataset.params["anchor_start"]):
            raise ValueError("at_goal_source='terminals' needs an anchored dataset")
        near = dataset.data["terminals"].reshape(n_ep, T).astype(bool)
    if str(config.train.at_goal_source) == "nearest":
        # The train.anchor_frames frames of the whole dataset closest to the target, ranked on
        # the same quantity the threshold reads (the objective, else the metric) -- the anchor
        # rule of the pure online loop ("the 50 goal-nearest frames of the buffer") for a stored dataset. It is what makes random-regime data trainable at all:
        # a random walk from reset rarely comes within the paper's tolerance (0 frames on every
        # env), and a rank needs no env-specific scale. It reads only the
        # level already in the data, which the offline-RL baselines see as their reward.
        score = np.array(objective if not np.isnan(objective).any() else metric, dtype=float)
        # only frames the encoder can see: a window of k needs k-1 frames before it, and a random
        # walk from reset is nearest the target at its start (beam_alignment_image, k=3: all 50 nearest
        # frames fell inside the warmup and L_tgt was inactive). Column j is stored frame j+1.
        history = int(OmegaConf.select(config, "model.history", default=1) or 1)
        score[:, : max(0, history - 2)] = np.inf
        k = int(OmegaConf.select(config, "train.anchor_frames", default=50))
        flat = score.ravel()
        near = np.zeros(flat.size, dtype=bool)
        near[np.argsort(flat, kind="stable")[: min(k, flat.size)]] = True
        near = near.reshape(n_ep, T)
    at_goal = np.concatenate([np.full((n_ep, 1), False), near], axis=1)
    frac = float(np.mean(near))
    if frac > 0.5:
        warnings.warn(
            f"{frac:.0%} of the frames are flagged 'at the target' (train.goal_tol="
            f"{config.train.goal_tol}); the anchor loss L_tgt then pins most of the latent to zero. "
            "On envs with an objective channel goal_tol is a threshold on exp(O), not on the metric "
            "-- see level_targets.",
            stacklevel=2,
        )
    return R, at_goal


def init_wandb(config, output_dir):
    if not config.logging.wandb:
        return None
    import wandb

    return wandb.init(
        id=output_dir.name.split("_")[0],  # run dir prefix == wandb run id
        project=config.logging.project,
        group=config.logging.group,
        job_type="ac_wm",
        name=f"{config.logging.run_name}_seed{config.seed}",
        config=OmegaConf.to_container(config, resolve=True),
    )


def save_checkpoint(model, n_actions, config, output_dir):
    torch.save(
        # d is the latent width, n_actions the action width; older checkpoints carry only
        # d, from when the two were the same number
        {
            "model": model.state_dict(),
            "d": model.d,
            "n_actions": n_actions,
            "config": OmegaConf.to_container(config),
        },
        output_dir / "ac_wm_model.pt",
    )


class EpisodeBuffer:
    """Seed episodes plus everything the controller collects online. Seed rows are goal-ward
    (the anchor is the last frame), online rows forward as executed; both obey the same
    additive latent dynamics, so they mix in one batch. ``R_raw`` is the unstandardized level
    at frames ``1..T`` (``tensors`` standardizes it over the whole buffer); ``level`` the
    measured ``exp(objective)`` per frame of an online episode (NaN for seed rows), so
    :meth:`reflag` can redraw the at-goal flags under a new tolerance."""

    def __init__(self, obs, acts, R_raw, at_goal):
        self.obs = np.asarray(obs, dtype=np.float32)
        self.acts = np.asarray(acts, dtype=np.float32)
        self.R_raw = np.asarray(R_raw, dtype=np.float32)
        self.at_goal = np.asarray(at_goal, dtype=bool)
        n = self.obs.shape[0]
        self.source = np.zeros(n, dtype=np.int8)  # 0 = seed, 1 = online
        self.round_id = np.full(n, -1, dtype=np.int16)
        self.level = np.full(self.at_goal.shape, np.nan, dtype=np.float32)

    def __len__(self):
        return int(self.obs.shape[0])

    def add_online(self, records, round_id, anchor_tol, goal_tol):
        """Append controller episodes; at-goal flags are ``exp(objective) < anchor_tol`` over
        all frames (``anchor_tol <= 0`` disables them; envs without the objective channel flag
        on ``metric < goal_tol``). Returns the number of flagged frames added."""
        obs = np.stack([r["obs"] for r in records]).astype(np.float32)
        acts = np.stack([r["acts"] for r in records]).astype(np.float32)
        obj = np.stack([r["objective"] for r in records])  # (n, T+1)
        if np.isnan(obj).any():
            metric = np.stack([r["metric"] for r in records])
            R = -metric[:, 1:]  # no level channel: the negated metric stands in for the level
            flags = metric < float(goal_tol)
            level = np.full(flags.shape, np.nan, dtype=np.float32)
        else:
            R = -obj[:, 1:]
            level = (np.exp(obj) - 1.0e-12).astype(np.float32)
            flags = level < float(anchor_tol)
        if float(anchor_tol) <= 0:
            flags = np.zeros_like(flags, dtype=bool)
        n = obs.shape[0]
        self.obs = np.concatenate([self.obs, obs])
        self.acts = np.concatenate([self.acts, acts])
        self.R_raw = np.concatenate([self.R_raw, R.astype(np.float32)])
        self.at_goal = np.concatenate([self.at_goal, flags])
        self.level = np.concatenate([self.level, level])
        self.source = np.concatenate([self.source, np.ones(n, dtype=np.int8)])
        self.round_id = np.concatenate([self.round_id, np.full(n, int(round_id), dtype=np.int16)])
        return int(flags.sum())

    def reflag(self, tol, min_frames=0, max_frames=0):
        """Redraw the at-goal flags of every frame with a measured level: ``level < tol``;
        seed rows keep their stored flags. ``min_frames > 0`` widens the tolerance to the
        level of the ``min_frames``-th best frame when fewer pass, so L_tgt always has
        anchors; ``max_frames > 0`` tightens it to the ``max_frames``-th best when more pass,
        keeping only the deepest anchors. Returns ``(effective tol, flagged frames)``."""
        has = np.isfinite(self.level)
        tol_eff = float(tol)
        lv = np.sort(self.level[has]) if int(min_frames) > 0 or int(max_frames) > 0 else None
        if int(min_frames) > 0 and lv is not None and lv.size >= int(min_frames):
            tol_eff = max(tol_eff, float(lv[int(min_frames) - 1]) * (1.0 + 1.0e-6))
        if int(max_frames) > 0 and lv is not None and lv.size > int(max_frames):
            tol_eff = min(tol_eff, float(lv[int(max_frames) - 1]) * (1.0 + 1.0e-6))
        self.at_goal[has] = self.level[has] < tol_eff
        return tol_eff, int(self.at_goal[has].sum())

    def quantile_level(self, q, of="episodes", skip=0):
        """The anchor tolerance that flags the share ``q`` of the buffer: ``of="episodes"`` the
        ``q``-quantile of the episodes' lowest measured level (that share of the episodes then
        carries at least one anchor frame), ``of="frames"`` the quantile over all measured
        frames. Rows ``[0, skip)`` (the hold-out) are left out. NaN when nothing is measured."""
        lv = self.level[int(skip) :]
        fin = np.isfinite(lv)
        if str(of) == "episodes":
            has = fin.any(axis=1)
            best = np.where(fin, lv, np.inf).min(axis=1)[has]
            return float(np.quantile(best, float(q))) if best.size else float("nan")
        if str(of) == "frames":
            vals = lv[fin]
            return float(np.quantile(vals, float(q))) if vals.size else float("nan")
        raise ValueError(f"unknown anchor_quantile_of {of!r} (episodes | frames)")

    def prune(self, keep, n_protect, rank="best"):
        """Bounded buffer: keep rows ``[0, n_protect)`` (the hold-out) plus the ``keep`` best of
        the rest, ranked by lowest measured level (``"best"``; seed rows without a level are
        always kept) or by insertion order (``"newest"``). Returns the rows evicted."""
        n = len(self)
        n_protect = int(n_protect)
        if n - n_protect <= int(keep):
            return 0
        rest = np.arange(n_protect, n)
        if str(rank) == "best":
            score = np.where(
                np.isfinite(self.level[rest]).any(axis=1),
                np.nanmin(np.where(np.isfinite(self.level[rest]), self.level[rest], np.inf), axis=1),
                -np.inf,
            )
            order = rest[np.argsort(score, kind="stable")[: int(keep)]]
        elif str(rank) == "newest":
            order = rest[-int(keep) :]
        else:
            raise ValueError(f"unknown buffer_rank {rank!r} (best | newest)")
        idx = np.concatenate([np.arange(n_protect), np.sort(order)])
        for name in ("obs", "acts", "R_raw", "at_goal", "level", "source", "round_id"):
            setattr(self, name, getattr(self, name)[idx])
        return int(n - len(idx))

    def tensors(self, device):
        R = torch.as_tensor(self.R_raw)
        stats = {"reward_mean": float(R.mean()), "reward_std": float(R.std())}
        R = (R - R.mean()) / R.std().clamp_min(1e-8)
        return (
            torch.as_tensor(self.obs, device=device),
            torch.as_tensor(self.acts, device=device),
            R.to(device),
            torch.as_tensor(self.at_goal, device=device),
            stats,
        )

    def save(self, path):
        np.savez_compressed(
            path,
            obs=self.obs,
            acts=self.acts,
            R_raw=self.R_raw,
            at_goal=self.at_goal,
            level=self.level,
            source=self.source,
            round_id=self.round_id,
        )


@contextlib.contextmanager
def _max_steps(env, n):
    """Temporarily set the env's episode length (collection runs T steps, eval eval.steps)."""
    saved = env.max_steps
    env.max_steps = int(n)
    try:
        yield
    finally:
        env.max_steps = saved


def collect_round(env, model, rng, eval_cfg, T, n_episodes, explore_std, device, explore_eps=0.0):
    """``n_episodes`` controller episodes of ``T`` steps with the eval protocol's probing and
    clipping, from random resets (no teleport), with exploration noise on the planned steps
    (Gaussian ``explore_std`` and/or epsilon-random ``explore_eps``)."""
    was_training = model.training
    model.eval()
    records = []
    with _max_steps(env, T + 1):
        for _ in range(int(n_episodes)):
            records.append(
                controller_episode(
                    env,
                    model,
                    rng,
                    T,
                    eval_cfg.get("n_probe"),
                    eval_cfg.a_scale,
                    device,
                    seed=int(rng.integers(1 << 30)),
                    plan_clip=eval_cfg.get("plan_clip"),
                    explore_std=float(explore_std),
                    explore_eps=float(explore_eps),
                )
            )
    model.train(was_training)
    return records


def train_steps(model, opt, OBS, A, R, G, train_idx, n_steps, bs, lr, W, device):
    """``n_steps`` gradient steps over shuffled epochs of ``train_idx`` with a fresh cosine
    schedule from ``lr`` (warm restart per phase; the optimizer state persists). Returns the
    mean loss parts over the phase."""
    for g in opt.param_groups:
        g["lr"] = float(lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(n_steps), 1))
    train_idx = torch.as_tensor(np.asarray(train_idx), device=device)
    agg, n_b, done = {}, 0, 0
    while done < int(n_steps):
        perm = train_idx[torch.randperm(len(train_idx), device=device)]
        for i in range(0, len(perm), bs):
            if done >= int(n_steps):
                break
            idx = perm[i : i + bs]
            loss, parts, _, _ = model.loss(OBS[idx], A[idx], R[idx], G[idx], **W)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            n_b += 1
            done += 1
    return {k: v / max(n_b, 1) for k, v in agg.items()}


def train_until_plateau(model, opt, OBS, A, R, G, train_idx, val, max_epochs, patience, bs, lr, W, device):
    """Train in epochs over ``train_idx`` at a constant learning rate until the weighted loss on
    the held-out episodes ``val`` has not improved for ``patience`` epochs (cap ``max_epochs``),
    then restore the best weights. Returns the last epoch's loss parts, ``epochs``, ``best_val``."""
    for g in opt.param_groups:
        g["lr"] = float(lr)
    train_idx = torch.as_tensor(np.asarray(train_idx), device=device)
    best, best_state, since, parts = float("inf"), None, 0, {}
    n_epochs = 0
    for epoch in range(int(max_epochs)):
        perm = train_idx[torch.randperm(len(train_idx), device=device)]
        agg, n_b = {}, 0
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            loss, parts, _, _ = model.loss(OBS[idx], A[idx], R[idx], G[idx], **W)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            n_b += 1
        parts = {k: v / max(n_b, 1) for k, v in agg.items()}
        n_epochs = epoch + 1
        with torch.no_grad():
            val_loss, _, _, _ = model.loss(OBS[val], A[val], R[val], G[val], **W)
        val_loss = float(val_loss)
        if val_loss < best - 1e-6:
            best, since = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since += 1
            if since >= int(patience):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {**parts, "epochs": n_epochs, "best_val": best}


def split_budget(total, phases, warm_frac):
    """Gradient steps per training phase: equal shares, or ``warm_frac`` of the total for the
    seed-only phase 0 and equal shares of the rest for the rounds."""
    total, phases = int(total), int(phases)
    if warm_frac is None:
        base = [total // phases] * phases
    else:
        first = int(round(total * float(warm_frac)))
        rest = max(phases - 1, 1)
        base = [first] + [(total - first) // rest] * (phases - 1)
    base[-1] += total - sum(base)
    return base


def run_online_interleaved(
    config,
    env,
    obs,
    actions,
    R_raw,
    at_goal,
    n_actions,
    device,
    output_dir,
    model,
    opt,
    rng,
    coll_cfg,
    iter_eval,
    anchor_tol,
    goal_tol,
    total,
    run,
    tol_start=None,
    min_frames=0,
    seed_levels=None,
    seed_kind="stored",
):
    """Replay-buffer schedule: a warm-up on the seed episodes, then alternately one controller
    episode and ``online.updates_per_episode`` gradient steps on the whole buffer until
    ``total`` episodes, an eval every ``online.eval_every`` episodes. The seed's first fifth
    is held out. ``tol_start`` runs the geometric :func:`anchor_schedule` over the collected
    episodes and re-flags the buffer after each one (floor ``min_frames``); ``seed_levels``
    ``(n_seed, T+1)`` are the measured levels of a random-walk seed, None for a stored one."""
    oc = config.online
    W = OmegaConf.to_container(config.train.loss_weights, resolve=True)
    bs = int(config.train.batch_size)
    n_seed, T = actions.shape[:2]
    n_val = max(n_seed // 5, 1)
    val = slice(0, n_val)
    updates, eval_every = int(oc.updates_per_episode), int(oc.eval_every)
    # preallocated buffer on the device; rows [0, n) are filled
    OBS = torch.zeros((total, T + 1, *obs.shape[2:]), dtype=torch.float32, device=device)
    A = torch.zeros((total, T, n_actions), dtype=torch.float32, device=device)
    Rr = torch.zeros((total, T), dtype=torch.float32, device=device)
    G = torch.zeros((total, T + 1), dtype=torch.bool, device=device)
    LV = torch.full((total, T + 1), float("nan"), dtype=torch.float32, device=device)  # measured levels
    OBS[:n_seed] = torch.as_tensor(obs, dtype=torch.float32)
    A[:n_seed] = torch.as_tensor(actions, dtype=torch.float32)
    Rr[:n_seed] = R_raw.to(device)
    G[:n_seed] = torch.as_tensor(at_goal)
    if seed_levels is not None:
        LV[:n_seed] = torch.as_tensor(np.asarray(seed_levels, dtype=np.float32), device=device)
    n = n_seed
    records, n_anchor_online = [], 0
    curriculum = tol_start is not None or int(min_frames) > 0
    tol_eff = float(anchor_tol)

    def reflag(tol):
        """Re-flag every filled row with a measured level under ``tol`` (floor: min_frames)."""
        fin = torch.isfinite(LV[:n])
        t = float(tol)
        if int(min_frames) > 0 and int(fin.sum()) >= int(min_frames):
            kth = float(LV[:n][fin].kthvalue(int(min_frames)).values)
            t = max(t, kth * (1.0 + 1.0e-6))
        G[:n][fin] = LV[:n][fin] < t
        return t

    def standardized(idx):
        R = Rr[:n]
        return (Rr[idx] - R.mean()) / R.std().clamp_min(1e-8)

    def step(idx):
        loss, parts, _, _ = model.loss(OBS[idx], A[idx], standardized(idx), G[idx], **W)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return parts

    def report(block, grad_steps, agg, n_b, explore):
        with torch.no_grad():
            _, val_parts, _, _ = model.loss(
                OBS[val], A[val], standardized(torch.arange(n_val, device=device)), G[val], **W
            )
        anchor = anchor_report(model, OBS[val], A[val], G[val])
        results, curves = evaluate(env, model, iter_eval, device, seed=int(config.seed))
        model.train()
        parts = {k: v / max(n_b, 1) for k, v in agg.items()}
        online = torch.zeros(n, dtype=torch.bool, device=device)
        online[n_seed:] = True
        point = {
            "round": block,
            "episodes": n,
            "transitions": n * T,
            "grad_steps": grad_steps,
            "phase_epochs": None,
            "best_val": None,
            "best": results["best"],
            "final": results["final"],
            "ref_no_action": results["ref_no_action"],
            "explore_std": explore,
            "goal_frames_seed": float(G[:n_seed].float().mean()),
            "goal_frames_online": float(G[n_seed:n].float().mean()) if n > n_seed else 0.0,
            "n_anchor_new": n_anchor_online,
            "anchor_tol": float(tol_eff),
            "anchor_frames": int(G[:n].sum()),
            "reward_mean": float(Rr[:n].mean()),
            "reward_std": float(Rr[:n].std()),
            "anchor": anchor,
            "anchor_online": None,
            "train": parts,
            "val": val_parts,
        }
        print(
            f"block {block:2d} episodes={n:5d} steps={grad_steps:6d} "
            + " ".join(f"{k}={parts[k]:7.4f}" for k in parts)
            + " | val "
            + " ".join(f"{k}={v:7.4f}" for k, v in val_parts.items())
            + " | anchor |z|={anchor_norm:6.3f} rel={rel:5.2f} is_min={is_min:4.0%} hold={hold:5.3f}".format(**anchor)
            + f" | anchors online {n_anchor_online} (tol {tol_eff:.3g}, {int(G[:n].sum())} frames)"
            + f" | explore {explore:.3f}",
            flush=True,
        )
        if run:
            run.log(
                {
                    "round": block,
                    "transitions": point["transitions"],
                    **{f"train/{k}": v for k, v in parts.items()},
                    **{f"round/{k}": v for k, v in results.items()},
                }
            )
        save_checkpoint(model, n_actions, config, output_dir)
        return point, curves

    # warm-up: a few epochs on the seed episodes
    if curriculum:
        tol_eff = reflag(anchor_schedule(tol_start, anchor_tol, total - n_seed, 0))
    grad_steps, agg, n_b = 0, {}, 0
    train_rows = torch.arange(n_val, n, device=device)
    for _ in range(int(oc.warmup_epochs)):
        perm = train_rows[torch.randperm(len(train_rows), device=device)]
        for i in range(0, len(perm), bs):
            parts = step(perm[i : i + bs])
            grad_steps += 1
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            n_b += 1
    curve, round_curves = [], []
    point, curves = report(0, grad_steps, agg, n_b, 0.0)
    curve.append(point), round_curves.append(curves)

    n_online = total - n_seed
    sched_len = oc.get("anchor_schedule_episodes")
    sched_len = float(n_online) if sched_len is None else float(sched_len)
    agg, n_b, block = {}, 0, 0
    for k in range(n_online):
        if str(oc.get("explore_mode", "gaussian")) == "epsilon":
            explore = float(oc.explore_eps)
            recs = collect_round(env, model, rng, coll_cfg, T, 1, 0.0, device, explore_eps=explore)
        else:
            explore = float(oc.explore_std_start) + (k / max(n_online - 1, 1)) * (
                float(oc.explore_std_end) - float(oc.explore_std_start)
            )
            recs = collect_round(env, model, rng, coll_cfg, T, 1, explore, device)
        rec = recs[0]
        records.append(rec)
        OBS[n] = torch.as_tensor(rec["obs"], device=device)
        A[n] = torch.as_tensor(rec["acts"], device=device)
        obj = rec["objective"]
        tol_k = anchor_schedule(tol_start, anchor_tol, sched_len, min(float(k + 1), sched_len))  # by collected episodes
        if np.isnan(obj).any():
            Rr[n] = torch.as_tensor(-rec["metric"][1:], dtype=torch.float32, device=device)
            flags = rec["metric"] < goal_tol
        else:
            Rr[n] = torch.as_tensor(-obj[1:], dtype=torch.float32, device=device)
            level = np.exp(obj) - 1.0e-12
            LV[n] = torch.as_tensor(level, dtype=torch.float32, device=device)
            flags = level < tol_k
        if anchor_tol <= 0:
            flags = np.zeros_like(flags, dtype=bool)
        G[n] = torch.as_tensor(flags, device=device)
        n += 1
        if curriculum:
            tol_eff = reflag(tol_k)
            n_anchor_online = int(G[n_seed:n].sum())
        else:
            n_anchor_online += int(flags.sum())
        for _ in range(updates):
            idx = torch.randint(n_val, n, (min(bs, n - n_val),), device=device)
            parts = step(idx)
            grad_steps += 1
            for kk, v in parts.items():
                agg[kk] = agg.get(kk, 0.0) + v
            n_b += 1
        if (k + 1) % eval_every == 0 or k + 1 == n_online:
            block += 1
            point, curves = report(block, grad_steps, agg, n_b, explore)
            curve.append(point), round_curves.append(curves)
            agg, n_b = {}, 0

    anchor = anchor_report(model, OBS[val], A[val], G[val])
    print("anchor (held out): " + " ".join(f"{k}={v:.4f}" for k, v in anchor.items()), flush=True)
    results, curves = evaluate(env, model, config.eval, device, seed=int(config.seed))
    np.savez(output_dir / "eval_curves.npz", curves=curves)
    np.savez(output_dir / "online_round_curves.npz", curves=np.array(round_curves))
    buf = EpisodeBuffer(obs, actions, R_raw.numpy(), at_goal)
    if records:
        buf.add_online(records, 1, anchor_tol, goal_tol)
    buf.save(output_dir / "online_buffer.npz")  # the run dir only, never the shared store
    (output_dir / "progress.json").write_text(
        json.dumps(
            {
                "method": "ac_wm",
                "mode": "online",
                "seed": int(config.seed),
                "eval_steps": int(config.eval.steps),
                "curve": curve,
                "final": results,
                "anchor": anchor,
                "budget": {
                    "seed_episodes": int(n_seed),
                    "schedule": "interleave",
                    "total_episodes": int(total),
                    "warmup_epochs": int(oc.warmup_epochs),
                    "updates_per_episode": updates,
                    "eval_every": eval_every,
                    "grad_steps": grad_steps,
                    "anchor_tol": anchor_tol,
                    "anchor_tol_start": tol_start,
                    "anchor_min_frames": int(min_frames),
                    "anchor_schedule_episodes": oc.get("anchor_schedule_episodes"),
                    "explore_mode": str(oc.get("explore_mode", "gaussian")),
                    "explore_eps": float(oc.get("explore_eps", 0.0) or 0.0),
                    "seed_kind": seed_kind,
                    "T": int(T),
                },
            },
            indent=2,
        )
    )
    if run:
        run.log({f"final/{k}": v for k, v in results.items()})
        run.finish()
    print(f"done. output dir: {output_dir}")


def run_online(config, env, dataset, obs, actions, R_raw, at_goal, n_actions, device, output_dir):
    """Hybrid offline-seed + online loop: the stored episodes seed the buffer and carry the
    anchor; then ``online.rounds`` rounds of: the controller collects
    ``online.episodes_per_round`` episodes from random resets, the model trains for its share
    of ``online.grad_steps_total``, a small eval marks the round. The seed's first fifth stays
    held out. Nothing here writes to the shared dataset store."""
    oc = config.online
    rounds = int(oc.rounds)
    # Pure online mode: no stored file at all. The "seed" is online.random_seed_episodes
    # random-walk episodes from random resets (every step a probe), collected in phase 0 by
    # the same collector; the anchor then has to come from frames the controller itself
    # brings under online.anchor_tol (or the schedule from online.anchor_tol_start).
    pure = int(oc.get("random_seed_episodes") or 0) > 0
    if pure:
        n_seed = int(oc.random_seed_episodes)
        T = int(config.dataset.T) if oc.get("T") is None else int(oc.T)
        if actions.shape[0]:
            raise ValueError("online.random_seed_episodes > 0 collects its own seed; no stored episodes expected")
    else:
        n_seed, T = actions.shape[:2]
    # the real-env budget is exact: total_episodes = seed + rounds * per_round -- or, with
    # online.round_growth, seed + the geometric round sizes that multiply the buffer by that
    # factor each round (500, 500, 1000, 2000, ... for a doubling), the last round taking the
    # remainder; the number of rounds is then derived and online.rounds ignored
    growth = oc.get("round_growth")
    growth = None if growth is None else float(growth)
    if growth is not None:
        total = int(oc.total_episodes)
        sizes, b = [], n_seed
        while b < total:
            step = max(1, min(int(round((growth - 1.0) * b)), total - b))
            sizes.append(step)
            b += step
        rounds = len(sizes)
        per_round = sizes[0] if sizes else 0
    elif oc.get("episodes_per_round") is not None:
        per_round = int(oc.episodes_per_round)
        sizes = [per_round] * rounds
    else:
        total = int(oc.total_episodes)
        if (total - n_seed) % rounds:
            raise ValueError(
                f"online.total_episodes={total} minus {n_seed} seed episodes is not divisible by online.rounds={rounds}"
            )
        per_round = (total - n_seed) // rounds
        sizes = [per_round] * rounds
    reinit = bool(oc.get("reinit_per_round", False))
    early_stop = bool(oc.get("early_stop", False))
    epochs_per_phase = oc.get("epochs_per_phase")
    goal_tol = float(config.train.goal_tol)
    anchor_tol = oc.get("anchor_tol")
    anchor_tol = goal_tol if anchor_tol is None else float(anchor_tol)
    tol_start = oc.get("anchor_tol_start")
    tol_start = None if tol_start is None else float(tol_start)
    min_frames = int(oc.get("anchor_min_frames") or 0)
    max_frames = int(oc.get("anchor_max_frames") or 0)
    if pure and anchor_tol <= 0:
        raise ValueError(
            "pure online mode has no seed anchors: online.anchor_tol must be > 0 (or null = train.goal_tol)"
        )
    if tol_start is not None and tol_start < anchor_tol:
        raise ValueError(f"online.anchor_tol_start={tol_start:g} must not be below the final anchor_tol={anchor_tol:g}")
    anchor_q = oc.get("anchor_quantile")
    anchor_q = None if anchor_q is None else float(anchor_q)
    buffer_keep = oc.get("buffer_keep")
    buffer_keep = None if buffer_keep is None else int(buffer_keep)
    curriculum = tol_start is not None or min_frames > 0 or max_frames > 0 or anchor_q is not None
    if (anchor_q is not None or buffer_keep is not None) and str(oc.get("schedule", "rounds")) == "interleave":
        raise ValueError("anchor_quantile and buffer_keep need online.schedule=rounds")
    epsilon_mode = str(oc.get("explore_mode", "gaussian")) == "epsilon"
    if str(oc.get("explore_mode", "gaussian")) not in ("gaussian", "epsilon"):
        raise ValueError(f"online.explore_mode must be gaussian or epsilon, got {oc.get('explore_mode')!r}")
    budget = split_budget(oc.grad_steps_total, rounds + 1, oc.get("warm_frac"))
    if early_stop:
        schedule = f"early stopping per phase (patience {int(oc.patience)}, at most {int(oc.max_epochs)} epochs)"
    elif epochs_per_phase is not None:
        schedule = f"{int(epochs_per_phase)} epochs per phase (cosine schedule per phase)"
    else:
        schedule = f"{sum(budget)} gradient steps in {rounds + 1} phases (first {budget[0]}, then {budget[-1]})"
    seed_kind = "RANDOM-WALK seed (pure online, no stored data)" if pure else "seed"
    anchor_desc = f"controller anchor_tol={anchor_tol:g}"
    if tol_start is not None:
        anchor_desc = f"controller anchor_tol {tol_start:g} -> {anchor_tol:g} (geometric over the rounds)"
    if anchor_q is not None:
        q_of = str(oc.get("anchor_quantile_of", "episodes"))
        anchor_desc = f"controller anchor_tol = {anchor_q:.0%} quantile of the buffer's {q_of[:-1]} levels"
        anchor_desc += f", capped at {tol_start:g}, never rising" if tol_start is not None else ", never rising"
    if min_frames > 0:
        anchor_desc += f", at least {min_frames} anchor frames"
    if buffer_keep is not None:
        anchor_desc += f"; buffer bounded to the {buffer_keep} {oc.get('buffer_rank', 'best')} training episodes"
    rounds_desc = (
        f"{rounds} x {per_round}" if growth is None else f"{rounds} rounds of {sizes} (buffer x{growth:g} per round)"
    )
    print(
        f"mode=online: {n_seed} {seed_kind} + {rounds_desc} controller episodes = "
        f"{n_seed + sum(sizes)} episodes of T={T}; {schedule}; train.epochs ignored; "
        + ("fresh model every round; " if reinit else "")
        + f"{anchor_desc}, collection a_scale={float(oc.a_scale):g}, exploration "
        + (
            f"epsilon-random steps with p={float(oc.explore_eps):g}"
            if epsilon_mode
            else f"Gaussian std {float(oc.explore_std_start):g} -> {float(oc.explore_std_end):g}"
        ),
        flush=True,
    )
    buf = EpisodeBuffer(obs, actions, R_raw.numpy(), at_goal)
    n_val = max(n_seed // 5, 1)
    val = slice(0, n_val)
    rng = np.random.default_rng(int(config.seed))
    model = build_model(config, tuple(obs.shape[2:]), n_actions, device)
    opt = torch.optim.Adam(model.parameters(), lr=float(config.train.lr))
    W = OmegaConf.to_container(config.train.loss_weights, resolve=True)
    bs = int(config.train.batch_size)
    iter_eval = OmegaConf.merge(config.eval, {"episodes": int(oc.eval_episodes)})
    # the collector's protocol: eval.n_probe probes and the planner, but at the collection
    # step size -- probing at eval.a_scale (1.0) from random starts clips at the actuator
    # limits and the recorded action is not the executed one (measured: train dynamics loss 12 against 2.3 on the
    # seed hold-out)
    a_coll = float(oc.a_scale)
    coll_cfg = OmegaConf.merge(
        config.eval,
        {
            "a_scale": a_coll,
            "plan_clip": a_coll if oc.get("plan_clip") is None else float(oc.plan_clip),
        },
    )
    run = init_wandb(config, output_dir)
    if str(oc.get("schedule", "rounds")) == "interleave":
        seed_levels = None
        if pure:
            # the random-walk seed of the pure mode, collected here and handed over as the
            # replay schedule's seed rows (flags under the schedule's first tolerance)
            records = collect_round(env, model, rng, OmegaConf.merge(coll_cfg, {"n_probe": T}), T, n_seed, 0.0, device)
            seed_buf = EpisodeBuffer(obs, actions, R_raw.numpy(), at_goal)
            seed_buf.add_online(records, 0, anchor_schedule(tol_start, anchor_tol, rounds * per_round, 0), goal_tol)
            obs, actions, at_goal, seed_levels = seed_buf.obs, seed_buf.acts, seed_buf.at_goal, seed_buf.level
            R_raw = torch.as_tensor(seed_buf.R_raw)
        print(
            f"schedule=interleave: {int(oc.warmup_epochs)} warm-up epochs on the seed, then per "
            f"collected "
            f"episode {int(oc.updates_per_episode)} gradient step(s), eval every "
            f"{int(oc.eval_every)} episodes"
        )
        return run_online_interleaved(
            config,
            env,
            obs,
            actions,
            R_raw,
            at_goal,
            n_actions,
            device,
            output_dir,
            model,
            opt,
            rng,
            coll_cfg,
            iter_eval,
            anchor_tol,
            goal_tol,
            n_seed + rounds * per_round,
            run,
            tol_start=tol_start,
            min_frames=min_frames,
            seed_levels=seed_levels,
            seed_kind="random" if pure else "stored",
        )

    curve, round_curves, grad_steps = [], [], 0
    collected = n_seed if not pure else 0  # env episodes consumed so far (the x axis; the buffer may be bounded)
    tol_prev = float("inf")
    # Resume: take the buffer of an earlier run up to (and including) round online.resume_rounds and
    # redo only the rounds after it -- with the reinit schedule the model of that round is a fresh fit
    # on that buffer, so nothing is lost by not having its checkpoint. The
    # remaining round sizes are recomputed from the resumed buffer so the total budget is kept.
    start_round = 0
    resume = oc.get("resume_buffer")
    if resume is not None:
        if not pure:
            raise ValueError("online.resume_buffer is for the pure online mode")
        z = np.load(str(resume))
        upto = int(oc.resume_rounds)
        keep = z["round_id"] <= upto
        buf = EpisodeBuffer(z["obs"][keep], z["acts"][keep], z["R_raw"][keep], z["at_goal"][keep])
        buf.level, buf.source, buf.round_id = z["level"][keep], z["source"][keep], z["round_id"][keep]
        if int((buf.round_id == 0).sum()) != n_seed:
            raise ValueError(
                f"resumed buffer has {int((buf.round_id == 0).sum())} round-0 episodes, config says {n_seed}"
            )
        collected = len(buf)
        start_round = upto
        done_sizes = [int((buf.round_id == k).sum()) for k in range(1, upto + 1)]
        total = int(oc.total_episodes)
        rest, b = [], len(buf)
        if growth is not None:
            while b < total:
                step = max(1, min(int(round((growth - 1.0) * b)), total - b))
                rest.append(step)
                b += step
        else:
            rest = sizes[upto:]
        sizes = done_sizes + rest
        rounds = len(sizes)
        print(
            f"resume: {len(buf)} episodes from {resume} up to round {upto} (rounds {done_sizes}); "
            f"{len(rest)} rounds to go {rest}; the model of round {upto} is refitted on the resumed buffer",
            flush=True,
        )
    # the schedule runs over online.anchor_schedule_episodes controller episodes (null = the whole
    # budget) and then holds anchor_tol; measured in collected episodes, so it does not depend on
    # how the budget is cut into rounds
    sched_len = oc.get("anchor_schedule_episodes")
    sched_len = float(sum(sizes)) if sched_len is None else float(sched_len)
    for r in range(start_round, rounds + 1):
        explore, n_new_anchor = 0.0, 0
        online_so_far = float(sum(sizes[:r]))
        tol_r = anchor_schedule(tol_start, anchor_tol, sched_len, min(online_so_far, sched_len))
        if r == 0 and pure and resume is None:
            # phase-0 data of the pure mode: random walks from random resets -- every step of
            # the T is a probe (n_probe=T), the untrained model never plans
            records = collect_round(env, model, rng, OmegaConf.merge(coll_cfg, {"n_probe": T}), T, n_seed, 0.0, device)
            n_new_anchor = buf.add_online(records, 0, tol_r, goal_tol)
            collected += n_seed
        if r > start_round:
            frac = (r - 1) / max(rounds - 1, 1)
            n_r = int(sizes[r - 1])
            if epsilon_mode:
                explore = float(oc.explore_eps)  # logged in the explore field; constant
                records = collect_round(env, model, rng, coll_cfg, T, n_r, 0.0, device, explore_eps=explore)
            else:
                explore = float(oc.explore_std_start) + frac * (float(oc.explore_std_end) - float(oc.explore_std_start))
                records = collect_round(env, model, rng, coll_cfg, T, n_r, explore, device)
            n_new_anchor = buf.add_online(records, r, tol_r, goal_tol)
            collected += n_r
        n_evicted = 0
        if buffer_keep is not None:
            n_evicted = buf.prune(buffer_keep, n_val, oc.get("buffer_rank", "best"))
        if anchor_q is not None:
            # the tolerance that anchors the requested share of the buffer, capped at the start
            # value in round 0 and never rising afterwards
            q_level = buf.quantile_level(anchor_q, str(oc.get("anchor_quantile_of", "episodes")), skip=n_val)
            tol_r = min(tol_prev, q_level if np.isfinite(q_level) else tol_prev)
            if tol_start is not None:
                tol_r = min(tol_r, tol_start)
            tol_prev = tol_r
        tol_eff, n_anchor_frames = tol_r, int(buf.at_goal.sum())
        if curriculum:
            # the whole buffer under this round's tolerance: frames flagged under the wider
            # tolerance of an earlier round lose their flag, the floor keeps L_tgt occupied
            tol_eff, n_anchor_frames = buf.reflag(tol_r, min_frames, max_frames)
            if tol_eff > tol_r * (1.0 + 1.0e-5):
                print(f"round {r:2d}: anchor floor active, tol {tol_r:.3g} -> {tol_eff:.3g}", flush=True)
        OBS, A, R, G, stats = buf.tensors(device)
        train_idx = np.arange(n_val, len(buf))
        if reinit and r > start_round:  # at start_round the model is the fresh one built above
            # the offline recipe applied to the buffer: a fresh model and optimizer every round,
            # so no round inherits what an earlier, wider anchor taught (the
            # continued model loses a factor 6-30 against a fresh one on the same data)
            model = build_model(config, tuple(obs.shape[2:]), n_actions, device)
            opt = torch.optim.Adam(model.parameters(), lr=float(config.train.lr))
        if early_stop:
            parts = train_until_plateau(
                model,
                opt,
                OBS,
                A,
                R,
                G,
                train_idx,
                val,
                oc.max_epochs,
                oc.patience,
                bs,
                config.train.lr,
                W,
                device,
            )
            phase_epochs = int(parts.pop("epochs"))
            grad_steps += phase_epochs * int(np.ceil(len(train_idx) / bs))
            best_val = parts.pop("best_val")
        else:
            n_steps = budget[r]
            phase_epochs = None
            if epochs_per_phase is not None:
                # sized by the data: a fixed number of passes over the current buffer
                phase_epochs = int(epochs_per_phase)
                n_steps = phase_epochs * int(np.ceil(len(train_idx) / bs))
            parts = train_steps(model, opt, OBS, A, R, G, train_idx, n_steps, bs, config.train.lr, W, device)
            grad_steps += n_steps
            best_val = None
        with torch.no_grad():
            _, val_parts, _, _ = model.loss(OBS[val], A[val], R[val], G[val], **W)
        anchor = anchor_report(model, OBS[val], A[val], G[val])
        # do the anchors the controller earned this round agree with the seed origin?
        anchor_online = None
        online_rows = np.flatnonzero((buf.round_id == r) & buf.at_goal.any(axis=1))
        if len(online_rows):
            idx = torch.as_tensor(online_rows, device=device)
            anchor_online = anchor_report(model, OBS[idx], A[idx], G[idx])
        results, curves = evaluate(env, model, iter_eval, device, seed=int(config.seed))
        model.train()
        round_curves.append(curves)
        online = buf.source == 1
        point = {
            "round": r,
            "episodes": int(collected),
            "transitions": int(collected) * T,
            "buffer_episodes": len(buf),
            "evicted": int(n_evicted),
            "grad_steps": grad_steps,
            "phase_epochs": phase_epochs,
            "best_val": best_val,
            "best": results["best"],
            "final": results["final"],
            "ref_no_action": results["ref_no_action"],
            "explore_std": explore,
            "goal_frames_seed": float(buf.at_goal[~online].mean()) if (~online).any() else 0.0,
            "goal_frames_online": float(buf.at_goal[online].mean()) if online.any() else 0.0,
            "n_anchor_new": n_new_anchor,
            "anchor_tol": float(tol_eff),
            "anchor_frames": int(n_anchor_frames),
            **stats,
            "anchor": anchor,
            "anchor_online": anchor_online,
            "train": parts,
            "val": val_parts,
        }
        curve.append(point)
        print(
            f"round {r:2d} episodes={collected:5d} buffer={len(buf):5d} steps={grad_steps:6d} epochs={phase_epochs} "
            + " ".join(f"{k}={parts[k]:7.4f}" for k in parts)
            + " | val "
            + " ".join(f"{k}={v:7.4f}" for k, v in val_parts.items())
            + " | anchor |z|={anchor_norm:6.3f} rel={rel:5.2f} is_min={is_min:4.0%} hold={hold:5.3f}".format(**anchor)
            + f" | anchors online +{n_new_anchor} (tol {tol_eff:.3g}, {n_anchor_frames} frames)"
            + f" | explore {explore:.3f}",
            flush=True,
        )
        if run:
            run.log(
                {
                    "round": r,
                    "transitions": point["transitions"],
                    **{f"train/{k}": v for k, v in parts.items()},
                    **{f"round/{k}": v for k, v in results.items()},
                }
            )
        save_checkpoint(model, n_actions, config, output_dir)

    anchor = anchor_report(model, OBS[val], A[val], G[val])
    print("anchor (held out): " + " ".join(f"{k}={v:.4f}" for k, v in anchor.items()), flush=True)
    results, curves = evaluate(env, model, config.eval, device, seed=int(config.seed))
    np.savez(output_dir / "eval_curves.npz", curves=curves)
    np.savez(output_dir / "online_round_curves.npz", curves=np.array(round_curves))
    buf.save(output_dir / "online_buffer.npz")  # the run dir only, never the shared store
    (output_dir / "progress.json").write_text(
        json.dumps(
            {
                "method": "ac_wm",
                "mode": "online",
                "seed": int(config.seed),
                "eval_steps": int(config.eval.steps),
                "curve": curve,
                "final": results,
                "anchor": anchor,
                "budget": {
                    "seed_episodes": int(n_seed),
                    "seed_kind": "random" if pure else "stored",
                    "T": int(T),
                    "rounds": rounds,
                    "episodes_per_round": per_round,
                    "round_sizes": [int(x) for x in sizes],
                    "round_growth": growth,
                    "reinit_per_round": reinit,
                    "resume_buffer": None if resume is None else str(resume),
                    "resume_rounds": None if resume is None else int(oc.resume_rounds),
                    "grad_steps": budget if (not early_stop and epochs_per_phase is None) else None,
                    "early_stop": early_stop,
                    "epochs_per_phase": None if epochs_per_phase is None else int(epochs_per_phase),
                    "anchor_tol": anchor_tol,
                    "anchor_tol_start": tol_start,
                    "anchor_min_frames": min_frames,
                    "anchor_max_frames": max_frames,
                    "anchor_schedule_episodes": oc.get("anchor_schedule_episodes"),
                    "explore_mode": str(oc.get("explore_mode", "gaussian")),
                    "explore_eps": float(oc.get("explore_eps", 0.0) or 0.0),
                    "anchor_quantile": anchor_q,
                    "anchor_quantile_of": None if anchor_q is None else str(oc.get("anchor_quantile_of", "episodes")),
                    "buffer_keep": buffer_keep,
                    "buffer_rank": None if buffer_keep is None else str(oc.get("buffer_rank", "best")),
                },
            },
            indent=2,
        )
    )
    if run:
        run.log({f"final/{k}": v for k, v in results.items()})
        run.finish()
    print(f"done. output dir: {output_dir}")


@hydra.main(version_base=None, config_path="conf", config_name="ac_wm")
def main(config: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    print(OmegaConf.to_yaml(config))

    device = torch.device(config.device) if config.device else get_device()
    torch.manual_seed(int(config.seed))

    env = instantiate(config.env)
    # Only when something will actually drive the env. The reset is a hardware transaction on
    # the real bolt (it attaches the robot and scatters it), so demanding it here would make
    # eval.episodes=0 -- a training run on stored data, deliberately without hardware --
    # impossible for exactly the runs that need it most. See conf/env/sphero_real.yaml.
    if int(config.eval.episodes) > 0:
        env.reset(seed=int(config.seed))
        env.max_steps = int(config.eval.steps) + 1  # never truncate mid-eval

    n_actions = int(env.action_space.shape[0])
    if (
        bool(OmegaConf.select(config, "online.enabled", default=False))
        and int(OmegaConf.select(config, "online.random_seed_episodes", default=0) or 0) > 0
    ):
        # Pure online mode: the dataset store is never opened. The buffer starts empty and
        # run_online collects its own random-walk seed; the shapes below only type the
        # (empty) seed arrays.
        T = int(config.dataset.T) if config.online.get("T") is None else int(config.online.T)
        obs = np.zeros((0, T + 1, *env.observation_space.shape), dtype=np.float32)
        actions = np.zeros((0, T, n_actions), dtype=np.float32)
        R = torch.zeros((0, T), dtype=torch.float32)
        at_goal = np.zeros((0, T + 1), dtype=bool)
        run_online(config, env, None, obs, actions, R, at_goal, n_actions, device, output_dir)
        return

    # The factory lets the dataset collect episodes in worker processes (dataset.n_workers)
    # -- gym envs are generally not picklable, so a worker builds its own.
    dataset = instantiate(config.dataset, env=env, env_factory=functools.partial(instantiate, config.env))
    obs, actions, _step_rewards, _metric = dataset.episodes
    if obs.ndim not in (3, 5):
        raise ValueError(f"expected (n, T+1, o_dim) or (n, T+1, C, H, W) observations, got {obs.shape}")
    n_ep, T = actions.shape[:2]
    n_actions = int(env.action_space.shape[0])

    # Training targets (see level_targets): reward level and at-goal flags of the stored,
    # goal-ward episodes; the level is standardized here.
    R, at_goal = level_targets(dataset, config, n_ep, T)
    if bool(OmegaConf.select(config, "online.enabled", default=False)):
        run_online(config, env, dataset, obs, actions, R, at_goal, n_actions, device, output_dir)
        return
    R = (R - R.mean()) / R.std().clamp_min(1e-8)
    OBS = torch.as_tensor(obs, dtype=torch.float32, device=device)
    A = torch.as_tensor(actions, dtype=torch.float32, device=device)
    R = R.to(device)
    G = torch.as_tensor(at_goal, device=device)
    print(
        f"device={device}  dataset: {tuple(OBS.shape)} obs, {n_ep * T} transitions, "
        f"{G.float().mean():.1%} frames at the target"
    )

    model = build_model(config, tuple(OBS.shape[2:]), n_actions, device)
    opt = torch.optim.Adam(model.parameters(), lr=float(config.train.lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, int(config.train.epochs))
    W = OmegaConf.to_container(config.train.loss_weights, resolve=True)

    run = init_wandb(config, output_dir)

    n_val = n_ep // 5
    tr_lo, bs = n_val, int(config.train.batch_size)
    n_tr = n_ep - n_val
    # train.patience: stop when the weighted loss on the held-out fifth has not improved for
    # that many epochs and restore the best weights; train.epochs is then the cap. null keeps
    # the fixed-epoch schedule (which over-trains the history encoders: their held-out
    # dynamics error bottoms out at 100-250 epochs).
    patience = OmegaConf.select(config, "train.patience")
    best_val, best_state, since, epochs_run = float("inf"), None, 0, 0
    for epoch in range(int(config.train.epochs)):
        perm = torch.randperm(n_tr, device=device) + tr_lo
        agg, n_b = {}, 0
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs]
            loss, parts, _, _ = model.loss(OBS[idx], A[idx], R[idx], G[idx], **W)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            n_b += 1
        sched.step()
        train_parts = {k: v / n_b for k, v in agg.items()}
        epochs_run = epoch + 1
        if patience is not None:
            with torch.no_grad():
                val_loss, _, _, _ = model.loss(OBS[:n_val], A[:n_val], R[:n_val], G[:n_val], **W)
            val_loss = float(val_loss)
            if val_loss < best_val - 1e-6:
                best_val, since = val_loss, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                since += 1
                if since >= int(patience):
                    print(
                        f"early stop at epoch {epoch}: held-out loss {val_loss:.4f} has not "
                        f"improved "
                        f"on {best_val:.4f} for {int(patience)} epochs; restoring the best weights",
                        flush=True,
                    )
                    break
        if epoch % 50 == 0 or epoch == int(config.train.epochs) - 1:
            with torch.no_grad():
                _, val_parts, _, _ = model.loss(OBS[:n_val], A[:n_val], R[:n_val], G[:n_val], **W)
            anchor = anchor_report(model, OBS[:n_val], A[:n_val], G[:n_val])
            print(
                f"ep {epoch:3d} "
                + " ".join(f"{k}={train_parts[k]:7.4f}" for k in train_parts)
                + " | val "
                + " ".join(f"{k}={v:7.4f}" for k, v in val_parts.items())
                + " | anchor |z|={anchor_norm:6.3f} rel={rel:5.2f} is_min={is_min:4.0%} hold={hold:5.3f}".format(
                    **anchor
                ),
                flush=True,
            )
        if run:
            run.log({"epoch": epoch, **{f"train/{k}": v for k, v in train_parts.items()}})

    if best_state is not None:
        model.load_state_dict(best_state)
    training = {
        "epochs_run": int(epochs_run),
        "patience": None if patience is None else int(patience),
        "best_val_loss": None if best_state is None else float(best_val),
    }
    print(f"training: {training}", flush=True)
    save_checkpoint(model, n_actions, config, output_dir)

    # the held-out anchor diagnostics of the final model, next to the control result: a run
    # whose planning target is misplaced is diagnosable from these without re-evaluating
    anchor = anchor_report(model, OBS[:n_val], A[:n_val], G[:n_val])
    print("anchor (held out): " + " ".join(f"{k}={v:.4f}" for k, v in anchor.items()), flush=True)

    results, curves = evaluate(env, model, config.eval, device, seed=int(config.seed))
    np.savez(output_dir / "eval_curves.npz", curves=curves)
    (output_dir / "progress.json").write_text(
        json.dumps(
            {
                "method": "ac_wm",
                "seed": int(config.seed),
                "eval_steps": int(config.eval.steps),
                "curve": [
                    {
                        "transitions": n_ep * T,
                        "best": results["best"],
                        "final": results["final"],
                    }
                ],
                "final": results,
                "anchor": anchor,
                "training": training,
            },
            indent=2,
        )
    )
    if run:
        run.log({f"final/{k}": v for k, v in results.items()})
        run.finish()
    print(f"done. output dir: {output_dir}")


if __name__ == "__main__":
    main()
