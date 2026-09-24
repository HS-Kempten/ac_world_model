"""Offline datasets: one object that collects or loads, and serves both training views::

    dataset = OfflineDataset(env, n_episodes=1500, T=10, seed=0, look_back=4)
    obs, act, rew, metric = dataset.episodes            # AC-WM trainer: (n, T+1, ...)
    for o_win, a_win, o_next, r in dataset.batches(256, rng):  # vanilla WM: one epoch

With ``anchor_start`` every episode is teleported to the optimum first
(``env.move_to_optimum()``, the privileged calibration assumption), random-walks away for
``T`` steps and is stored goal-ward (``_collect``). Storage is the D4RL layout -- flat
``observations / actions / rewards / next_observations / terminals / timeouts``, plus
``infos/metric`` (the evaluation metric per step) and ``infos/objective`` (the level ``O(x)``,
NaN where the env has none) -- in one HDF5 file under ``$WORKING_DIR/positioning_wms/datasets``.

The constructor loads a stored file whose identity parameters (``_KEY_FIELDS``, checked
against the metadata inside the file) match and whose episode count is >= the request (the
first n episodes of a larger same-seed file are the same episodes); otherwise it collects
and saves atomically.
"""

import json
import multiprocessing as mp
import os
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path

import h5py
import numpy as np

from positioning_wms.errors import BallNotDetected

# parameters that define a dataset's identity; checked on load, stored as attrs.
# "version" is the collection semantics -- bump it whenever collect() changes
# what the same parameters produce, so stale files are ignored, not mixed in.
_KEY_FIELDS = (
    "env",
    "n_episodes",
    "T",
    "seed",
    "action_scale",
    "anchor_start",
    "version",
    "drift",
    "segment",
    "parallel",
)
# Fields added after files were already stored: read a missing attribute as the value that
# reproduces those files, so they keep matching instead of being silently re-collected.
_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
_KEY_DEFAULTS = {"drift": 0.0, "segment": 5, "parallel": False}
# 3: anchored episodes stored goal-ward (reversed walks, negated actions)
# 4: cheetah's reward became the level -O(x) -- the rewards channel of v3
#    files holds potential differences and must not be mixed in
_VERSION = 4


def env_metric(env):
    """Evaluation metric: mean absolute error between the env's measured and optimal quantity
    (``r``/``r_optimal``); positive, lower is better. Read through
    ``get_position_diff_to_optimum()`` where the env defines it: where the optimum is a *set*
    (``LightTunnelFocusEnv``) it is the smallest displacement onto that set, so a policy is
    not charged for drifting along directions no observation can see."""
    if hasattr(env, "get_position_diff_to_optimum"):
        return float(np.mean(np.abs(np.asarray(env.get_position_diff_to_optimum()))))
    return float(np.mean(np.abs(np.asarray(env.r) - np.asarray(env.r_optimal))))


def _drift_direction(env, rng):
    """A unit direction in action space, resampled every ``segment`` steps."""
    v = rng.normal(size=env.action_space.shape)
    return v / max(np.linalg.norm(v), 1e-12)


def _walk_action(env, rng, params, direction=None):
    """One action of the exploration walk, scaled and made exactly reversible. ``drift`` spends
    that fraction of the action on a direction held for ``segment`` steps (a pure random walk
    covers only ``sqrt(T)`` steps of ground); the resampling keeps one episode's actions
    spanning action space, which identifying ``B_W`` needs. ``clamp_action`` (if the env
    defines it) shrinks the action so the actuator is never clipped, keeping the anchored
    mode's reversal exact (``_collect``)."""
    if direction is None:
        action = np.asarray(env.action_space.sample(), dtype=np.float64)
    else:
        drift = float(params["drift"])
        noise = rng.uniform(-1.0, 1.0, size=env.action_space.shape)
        action = np.clip(drift * direction + (1.0 - drift) * noise, -1.0, 1.0)
    action = (action * np.float32(params["action_scale"])).astype(np.float32)
    return np.asarray(getattr(env, "clamp_action", lambda a: a)(action), dtype=np.float32)


def _episode_records(env, params, rng, reset_seed, has_objective, actions=None):
    """Walk one episode; returns the per-frame records and what was played. Frame 0 is the
    start (the anchor when ``anchor_start``), so ``obs`` has ``T + 1`` entries and
    ``acts``/``rews`` have ``T``. With ``actions`` given, the walk replays that sequence."""

    def frame_stats():
        obj = float(env.compute_objective()) if has_objective else np.nan
        return env_metric(env), obj

    obs, _info = env.reset(seed=int(reset_seed))
    if params["anchor_start"]:
        obs = env.move_to_optimum()
    f_obs, (m0, o0) = [obs], frame_stats()
    f_metric, f_obj = [m0], [o0]
    f_term = [bool(params["anchor_start"])]  # the anchor sits at the optimum
    acts, rews = [], []
    direction = _drift_direction(env, rng) if params["drift"] and actions is None else None
    for t in range(params["T"]):
        if actions is not None:
            action = np.asarray(actions[t], dtype=np.float32)
        else:
            if params["drift"] and t and t % params["segment"] == 0:
                direction = _drift_direction(env, rng)
            action = _walk_action(env, rng, params, direction)
        next_obs, reward, terminated, _truncated, _info = env.step(action)
        acts.append(action), rews.append(float(reward))
        f_obs.append(next_obs), f_term.append(bool(terminated))
        m, o = frame_stats()
        f_metric.append(m), f_obj.append(o)
    return {
        "obs": f_obs,
        "term": f_term,
        "metric": f_metric,
        "obj": f_obj,
        "acts": acts,
        "rews": rews,
    }


# A hardware env can lose sight of its measured quantity mid-episode; no simulated env
# here can. Three redraws is enough to ride out a transient (a glare, one bad frame) while
# still failing loudly on a genuinely broken setup.
_EPISODE_RETRIES = 3


def _episode_records_retrying(env, params, rng, reset_seed, has_objective, actions=None):
    """``_episode_records``, redrawing the episode if the env lost track of the state: one
    unknown frame corrupts the whole walk, so nothing of it is stored. Only ``BallNotDetected``
    is caught; a transport or hardware failure still stops the run."""
    for attempt in range(_EPISODE_RETRIES + 1):
        try:
            return _episode_records(env, params, rng, reset_seed, has_objective, actions)
        except BallNotDetected as exc:
            if attempt == _EPISODE_RETRIES:
                raise
            print(f"dataset: episode dropped ({exc}); redrawing {attempt + 1}/{_EPISODE_RETRIES}")
            # A fresh reset seed gives the redraw a different goal and walk. Not on the
            # exact-parallel path, where ``actions`` is the pre-drawn walk that has to be
            # replayed verbatim for the run to stay reproducible.
            if actions is None and rng is not None:
                reset_seed = int(rng.integers(1 << 30))


def _append_episode(cols, params, rec, has_objective):
    """Turn one episode's records into stored ``(src frame, dst frame, action, reward)``
    transitions -- reversed toward the anchor, or forward as executed. The reversed reward
    follows the env's convention, checked at runtime: a level reward (``r == -O(next)``) is
    the destination frame's level; a potential difference flips sign exactly."""
    T = params["T"]
    f_obs, f_term, f_metric, f_obj = rec["obs"], rec["term"], rec["metric"], rec["obj"]
    acts, rews = rec["acts"], rec["rews"]
    if params["anchor_start"]:
        level = has_objective and np.allclose(rews, [-o for o in f_obj[1:]], atol=1e-6)
        if level:
            steps = [(t + 1, t, -acts[t], -f_obj[t]) for t in reversed(range(T))]
        else:
            steps = [(t + 1, t, -acts[t], -rews[t]) for t in reversed(range(T))]
    else:
        steps = [(t, t + 1, acts[t], rews[t]) for t in range(T)]
    for k, (src, dst, action, reward) in enumerate(steps):
        cols["obs"].append(f_obs[src]), cols["act"].append(action)
        cols["rew"].append(reward), cols["next"].append(f_obs[dst])
        # success is recorded but never cuts the walk short; goal-ward episodes
        # therefore END with terminals=True at the anchor
        cols["term"].append(f_term[dst])
        cols["timeout"].append(k == T - 1)
        cols["metric"].append(f_metric[dst])
        cols["objective"].append(f_obj[dst])


class _PartialWriter:
    """Append episodes to an HDF5 file as they are collected, so an interrupted hardware
    session keeps what it collected. The file carries the episodes actually written in its
    ``n_episodes`` attribute, so a run aimed at 1000 that died at 800 is a valid dataset of
    800 under the store's nested-prefix rule; datasets are resizable along the first axis and
    flushed after every append, so what is on disk is always a complete prefix."""

    def __init__(self, path, params):
        self.path = Path(path)
        self.params = dict(params)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = None
        self._rows = 0  # transitions already on disk

    def _create(self, arrays):
        self._f = h5py.File(self.path, "w")
        for key, arr in arrays.items():
            self._f.create_dataset(
                key,
                data=arr,
                maxshape=(None,) + arr.shape[1:],
                chunks=True,  # required for a resizable dataset, and by gzip
                compression="gzip" if arr.ndim > 2 else None,
            )
        self._f.attrs["created"] = datetime.now(timezone.utc).isoformat()
        for key, value in self.params.items():
            self._f.attrs[key] = value if np.isscalar(value) else json.dumps(value)

    def append(self, cols, n_episodes):
        """Write the transitions added to ``cols`` since the last call."""
        new = {k: v[self._rows :] for k, v in cols.items()}
        if not new["obs"]:
            return
        arrays = OfflineDataset._pack(new)
        if self._f is None:
            self._create(arrays)
        else:
            for key, arr in arrays.items():
                dset = self._f[key]
                n = dset.shape[0]
                dset.resize(n + arr.shape[0], axis=0)
                dset[n:] = arr
        self._rows = len(cols["obs"])
        self._f.attrs["n_episodes"] = int(n_episodes)
        self._f.flush()
        print(
            f"dataset: {n_episodes}/{self.params['n_episodes']} episodes on disk "
            f"({self.path.name})",
            flush=True,
        )

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None


_WORKER = {}


def _init_worker(counter, n_gpus):
    """One GPU per worker, round-robin, for envs whose observation is rendered -- via
    ``torch.cuda.set_device``, since a spawned worker has already initialized CUDA by the time
    this runs. BLAS threads are pinned in the parent (``_collect_parallel``)."""
    if not n_gpus:
        return
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        with counter.get_lock():
            gpu = counter.value % n_gpus
            counter.value += 1
        torch.cuda.set_device(gpu)


def _episode_job(args):
    """One episode in a worker: build the env once per process, then walk. ``actions`` is None
    on the legacy parallel path (the worker draws the walk from ``action_seed``) and the
    pre-drawn walk on the exact path."""
    factory, params, reset_seed, action_seed, actions = args
    env = _WORKER.get("env")
    if env is None:
        env = _WORKER["env"] = factory()
        _WORKER["has_objective"] = hasattr(env, "compute_objective")
    if actions is None:
        env.action_space.seed(int(action_seed))
    rng = np.random.default_rng(action_seed) if action_seed is not None else None
    rec = _episode_records_retrying(env, params, rng, reset_seed, _WORKER["has_objective"], actions)
    return rec, _WORKER["has_objective"]


class OfflineDataset:
    def __init__(
        self,
        env,
        n_episodes,
        T,
        seed,
        look_back=4,
        action_scale=0.3,
        anchor_start=True,
        root=None,
        level_rewards=None,
        reward_clip=None,
        drift=0.0,
        segment=5,
        n_workers=1,
        env_factory=None,
        pool_seeds=None,
        mix_anchored=None,
        pad_window=True,
        checkpoint_every=0,
    ):
        self.look_back = int(look_back)
        # Write the episodes collected so far to disk every N of them, so an interrupted
        # collection leaves a usable dataset instead of nothing (see _PartialWriter). 0 is
        # off, which is right wherever an episode costs milliseconds and re-collecting is
        # cheaper than the repeated writes. An operational knob, deliberately NOT in
        # _KEY_FIELDS: it changes when the same data is written, never what the data is.
        self.checkpoint_every = int(checkpoint_every)
        # False: windows hold real frames only -- the first look_back-1 transitions of every
        # episode are dropped from the WM trainer's batches instead of being padded with the
        # first frame and zero actions (the controller then probes those
        # look_back-1 steps at test time, like the AC-WM encoder's window). Load-time view,
        # not part of the file identity.
        self.pad_window = bool(pad_window)
        # Pool the datasets of several seeds into one: ``n_episodes`` is the total, each
        # seed contributes n_episodes / len(pool_seeds) episodes (its own stored file, or a
        # prefix of it), concatenated in the given order. A load-time composition, not a
        # stored file -- nothing new is collected beyond the per-seed parts. The point is
        # to test "more data" beyond the largest collected file without another collection
        # (3 x 5000 -> 15000).
        self.pool_seeds = None if pool_seeds is None else [int(x) for x in pool_seeds]
        # Mix the two collection regimes: that fraction of the episodes comes from the
        # ANCHORED file of this (env, n, T, a, seed) and the rest from the RANDOM one, both
        # of which the regime arms use on their own. Like pool_seeds a load-time
        # composition -- nothing new is stored, and each part is a prefix of its own file.
        # The point is the cell where the anchored episodes pin the latent origin while the
        # random ones cover the region the controller starts in.
        # ``anchor_start`` is ignored when this is set, since both regimes are read.
        self.mix_anchored = None if mix_anchored is None else float(mix_anchored)
        if self.mix_anchored is not None and not 0.0 <= self.mix_anchored <= 1.0:
            raise ValueError(f"mix_anchored must lie in [0, 1], got {self.mix_anchored}")
        if self.mix_anchored is not None and pool_seeds:
            raise ValueError("mix_anchored and pool_seeds cannot be combined")
        # Load-time view, not part of the file identity: replace the step
        # rewards with the level -O(x) from infos/objective. Reward heads that
        # read a single (predicted) state cannot represent a potential-
        # difference reward r = O_src - O_dst (it fits well and plans badly --
        # measured: 0.9mm final vs 0.185mm no-action), so such rewards must
        # never reach them. None (default) = automatic: substitute whenever the
        # objective channel exists; True = require it; False = never.
        self.level_rewards = level_rewards
        # Load-time view as well, and not part of the file identity: raise the lowest
        # ``reward_clip`` quantile of the level to that quantile's value. For a reward with
        # an unbounded penalty this is what keeps the far field from taking over the loss.
        # ``ActionCoordinateWorldModel.rank_loss`` weights each pair by ``|R_i - R_j|`` and
        # ``reward_loss`` is an MSE, so a level reaching -55 where the optimum is +1 puts
        # most of both terms into a handful of frames: measured on the light tunnel, the
        # worst 1% of frames carried 69% of the reward MSE and the worst 5% carried 85%,
        # while the pairs near the optimum -- the ordering the planner actually needs --
        # were weighted ~500x less than pairs against the far field. Clipping costs nothing
        # that matters, because past the fall-off the reward no longer says where the
        # optimum is; it only says "far". None (default) = no clipping, which is right for
        # every bounded reward here.
        self.reward_clip = reward_clip
        self.roots = dataset_roots(root)
        self.root = self.roots[0]
        # the observation mode is part of the dataset identity: CheetahEnv in
        # image mode must not match (and silently load) a stored vector-mode
        # file. The vector mode "features" maps to the bare class name so
        # existing files keep matching; envs without the attribute have one
        # fixed observation.
        obs_mode = getattr(env, "observation_mode", "features")
        # a frozen actuator changes action dim and transition structure, so it
        # is part of the identity too; None (or absent) keeps the bare name
        frozen = getattr(env, "frozen_actuator", None)
        # An env may add to the identity anything that changes the data but is invisible
        # in the class name -- optiland's MTF azimuth set changes both observation and
        # reward, and a stale file would be loaded silently without this.
        extra = getattr(env, "dataset_key", None)
        # store_name lets an env report a DIFFERENT class name for the store identity.
        # The one user is positioning_wms/envs/sphero_standin.py, where the simulated bolt stands in
        # for the physical one so a run can train on recorded hardware data with the bench
        # switched off; it has to resolve to the recorded env's name or the file is missed
        # and an hour of robot time gets collected again. Absent everywhere else.
        self.params = {
            "env": getattr(env, "store_name", type(env).__name__)
            + ("" if obs_mode == "features" else f"_{obs_mode}")
            + ("" if frozen is None else f"_f{frozen}")
            + ("" if not extra else f"_{extra}"),
            "n_episodes": int(n_episodes),
            "T": int(T),
            "seed": int(seed),
            "action_scale": float(action_scale),
            "anchor_start": bool(anchor_start),
            "version": _VERSION,
            # Walk shape and collection mode. Both default to the values that reproduce
            # the pre-existing files bit-for-bit, and `_load_or_collect` defaults them the
            # same way when reading older metadata, so no stored dataset is invalidated.
            # `parallel` is a flag rather than the worker count. It marks the LEGACY parallel
            # path, which draws one reset/action seed pair per episode up front and therefore
            # differs from the serial path (one continuous action-space rng stream). That path
            # is only needed where the walk depends on the env -- ``clamp_action`` reads the
            # actuator state (optiland). Everywhere else ``n_workers > 1`` now replays the
            # serial draw order in the parent (reset seeds and actions need no env) and hands
            # the finished walks to the workers, so the file is bit-identical to a serial
            # collection and keeps the serial identity.
            "drift": float(drift),
            "segment": int(segment),
            "parallel": bool(int(n_workers) > 1 and hasattr(env, "clamp_action")),
        }
        self.n_workers = int(n_workers)
        self.env_factory = env_factory
        if self.mix_anchored is not None:
            n_anc = int(round(int(n_episodes) * self.mix_anchored))
            split = [(n_anc, True), (int(n_episodes) - n_anc, False)]
            parts = [
                OfflineDataset(
                    env,
                    n_i,
                    T,
                    seed,
                    look_back=look_back,
                    action_scale=action_scale,
                    anchor_start=flag,
                    root=root,
                    level_rewards=False,
                    drift=drift,
                    segment=segment,
                    n_workers=n_workers,
                    env_factory=env_factory,
                    checkpoint_every=checkpoint_every,
                )
                for n_i, flag in split
                if n_i
            ]
            self.data = {k: np.concatenate([q.data[k] for q in parts]) for k in parts[0].data}
            self.meta = dict(parts[0].meta, mix_anchored=self.mix_anchored)
            print(f"dataset: mixed {n_anc} anchored + {int(n_episodes) - n_anc} random episodes")
        elif self.pool_seeds:
            n_part, rem = divmod(int(n_episodes), len(self.pool_seeds))
            if rem:
                raise ValueError(
                    f"n_episodes={n_episodes} not divisible by {len(self.pool_seeds)} pooled seeds"
                )
            parts = [
                OfflineDataset(
                    env,
                    n_part,
                    T,
                    s,
                    look_back=look_back,
                    action_scale=action_scale,
                    anchor_start=anchor_start,
                    root=root,
                    level_rewards=False,
                    drift=drift,
                    segment=segment,
                    n_workers=n_workers,
                    env_factory=env_factory,
                    checkpoint_every=checkpoint_every,
                )
                for s in self.pool_seeds
            ]
            self.data = {k: np.concatenate([q.data[k] for q in parts]) for k in parts[0].data}
            self.meta = dict(parts[0].meta, pooled_seeds=list(self.pool_seeds))
            print(f"dataset: pooled seeds {self.pool_seeds}, {n_part} episodes each")
        else:
            self.data, self.meta = self._load_or_collect(env)
        if self.level_rewards is not False:
            objective = self.data["infos/objective"]
            has_objective = not np.isnan(objective).any()
            if self.level_rewards and not has_objective:
                raise ValueError("level_rewards=True needs the infos/objective channel")
            if has_objective:
                self.data["rewards"] = (-objective).astype(np.float32)
        if self.reward_clip is not None:
            q = float(self.reward_clip)
            floor = float(np.quantile(self.data["rewards"], q))
            clipped = float((self.data["rewards"] < floor).mean())
            self.data["rewards"] = np.maximum(self.data["rewards"], floor).astype(np.float32)
            print(
                f"dataset: reward clipped below its q{q:g} of {floor:.3f} "
                f"({clipped:.2%} of frames raised)"
            )

    def __len__(self):
        return self.params["n_episodes"] * self.params["T"]  # transitions

    # -- training views ------------------------------------------------------ #

    @cached_property
    def episodes(self):
        """``(obs, actions, rewards, metric)`` with shapes ``(n, T+1, ...)``,
        ``(n, T, d)``, ``(n, T)``, ``(n, T)`` -- the AC-WM trainer's view."""
        n, T = self.params["n_episodes"], self.params["T"]

        def ep(key):
            return self.data[key].reshape(n, T, *self.data[key].shape[1:])

        obs = np.concatenate([ep("observations"), ep("next_observations")[:, -1:]], axis=1)
        return obs, ep("actions"), ep("rewards"), ep("infos/metric")

    def batches(self, batch_size, rng, device=None):
        """One shuffled epoch of look-back window minibatches ``(o_win, a_win, o_next, rewards)``
        -- numpy arrays, or torch tensors on ``device`` if given, which (with ``all_rewards``)
        is the buffer interface of train_vanilla_wm's ``WindowBuffer``."""
        if device is not None:
            import torch  # keep the module importable without torch

        o_win, a_win, o_next, rew = self._windows
        order = rng.permutation(len(rew))
        for lo in range(0, len(order), int(batch_size)):
            idx = order[lo : lo + int(batch_size)]
            batch = (o_win[idx], a_win[idx], o_next[idx], rew[idx])
            if device is None:
                yield batch
            else:
                yield tuple(torch.as_tensor(x, dtype=torch.float32, device=device) for x in batch)

    def all_rewards(self):
        return self.data["rewards"]

    @cached_property
    def _windows(self):
        """Look-back windows, padded at the episode start (first observation repeated, zero
        actions) -- or, with ``pad_window=False``, only the ``T - look_back + 1`` windows per
        episode made of real frames. Materialized once."""
        obs, actions, rewards, _metric = self.episodes
        lb = self.look_back
        n, T = actions.shape[:2]

        if self.pad_window:
            obs_p = np.concatenate([np.repeat(obs[:, :1], lb - 1, axis=1), obs], axis=1)
            act_p = np.concatenate(
                [np.zeros((n, lb - 1) + actions.shape[2:], actions.dtype), actions], axis=1
            )
            starts = range(T)
        else:
            obs_p, act_p = obs, actions
            starts = range(T - lb + 1)  # window t..t+lb-1 predicts frame t+lb
        o_win = np.stack([obs_p[:, t : t + lb] for t in starts], axis=1)
        a_win = np.stack([act_p[:, t : t + lb] for t in starts], axis=1)
        o_next = obs[:, 1:] if self.pad_window else obs[:, lb:]
        rew = rewards if self.pad_window else rewards[:, lb - 1 :]

        def flat(x):
            return x.reshape(x.shape[0] * x.shape[1], *x.shape[2:])

        return flat(o_win), flat(a_win), flat(o_next), rew.reshape(-1)

    # -- load-or-collect ------------------------------------------------------ #

    def _load_or_collect(self, env):
        candidates = []
        for path in sorted(q for r in self.roots for q in r.glob("*.h5")):
            try:
                with h5py.File(path, "r") as f:
                    meta = dict(f.attrs)
            except OSError:
                continue  # foreign or half-written file
            same = all(
                meta.get(k, _KEY_DEFAULTS.get(k)) == self.params[k]
                for k in _KEY_FIELDS
                if k != "n_episodes"
            )
            if same and int(meta.get("n_episodes", -1)) >= self.params["n_episodes"]:
                candidates.append((int(meta["n_episodes"]), path))

        if candidates:
            n_stored, path = min(candidates)  # smallest sufficient file
            data, meta = load_dataset(path)
            if n_stored > self.params["n_episodes"]:
                data = {k: v[: len(self)] for k, v in data.items()}
            print(f"dataset: loaded {path.name} ({self.params['n_episodes']}/{n_stored} episodes)")
            # The identity key is a set of names and numbers, so it can only catch what
            # somebody thought to put in it. The action dimension is checkable against the
            # env itself, and a mismatch means the file was collected from a different
            # system whatever its name says -- the one failure mode that costs a whole
            # experiment and leaves no trace in the logs.
            stored = int(np.asarray(data["actions"]).shape[-1])
            expected = int(env.action_space.shape[0])
            if stored != expected:
                raise RuntimeError(
                    f"{path.name} stores {stored}-dimensional actions but "
                    f"{type(env).__name__} has {expected}: the file predates a change to the "
                    f"environment. Move it aside, or give the env a `dataset_key` that "
                    f"distinguishes them."
                )
            self._check_anchored_levels(env, data, path)
            return data, meta

        if self.params["anchor_start"] and not hasattr(env, "compute_objective"):
            # Reversing an episode negates its rewards, which is exact for a potential
            # difference and wrong for a level: a level reward would then grow *away* from
            # the anchor. Telling them apart needs the level per frame, i.e. the objective.
            print(
                f"dataset: {type(env).__name__} has no compute_objective(), so anchored "
                f"episodes store negated rewards -- correct only if this env's reward is a "
                f"potential difference, not a level"
            )
        # Resolved before collecting, not after: a store we cannot write to has to fail
        # now. The old order discovered it once the data existed only in RAM, which on the
        # hardware envs is hours of robot time with nowhere to put the result.
        name = self._file_name()
        root = writable_root(self.roots)
        if root != self.root:
            print(f"dataset: {self.root} is not writable, storing in {root} instead")
        partial = root / f"{name[:-3]}.partial.h5"
        data = self._collect(env, partial if self.checkpoint_every else None)
        path = self._save(root / name, data)
        # only now: until the complete file exists, the partial is the only copy
        partial.unlink(missing_ok=True)
        print(f"dataset: collected and saved {path}")
        return data, dict(self.params)

    def _file_name(self):
        p = self.params
        return (
            f"{p['env']}_{'anchored' if p['anchor_start'] else 'random'}"
            f"_n{p['n_episodes']}_T{p['T']}_a{p['action_scale']:g}"
            + (f"_d{p['drift']:g}k{p['segment']}" if p["drift"] else "")
            + ("_par" if p["parallel"] else "")
            + f"_s{p['seed']}.h5"
        )

    def _check_anchored_levels(self, env, data, path):
        """Refuse a stored anchored dataset without the level objective the env reports: its
        reward column is then the negated level of the *source* frame and the anchor's own
        level is missing, so it cannot be repaired offline."""
        if not self.params["anchor_start"] or not hasattr(env, "compute_objective"):
            return
        if np.isnan(data["infos/objective"]).all():
            raise ValueError(
                f"{path.name} was collected before {type(env).__name__} reported its level "
                f"objective, so its rewards are negated levels (higher away from the "
                f"optimum) and its anchor frame's level is missing. Delete the file and "
                f"re-collect (python collect_dataset.py env=... dataset=...)."
            )

    @staticmethod
    def _pack(cols):
        """Columns -> the stored arrays, shared by the serial and parallel paths."""
        # uint8 image observations are stored uint8 (exact, 4x smaller on disk
        # and in RAM); everything else keeps the float32 convention
        obs_arr, next_arr = np.asarray(cols["obs"]), np.asarray(cols["next"])
        if obs_arr.dtype != np.uint8:
            obs_arr = obs_arr.astype(np.float32)
            next_arr = next_arr.astype(np.float32)
        return {
            "observations": obs_arr,
            "actions": np.asarray(cols["act"], dtype=np.float32),
            "rewards": np.asarray(cols["rew"], dtype=np.float32),
            "next_observations": next_arr,
            "terminals": np.asarray(cols["term"], dtype=bool),
            "timeouts": np.asarray(cols["timeout"], dtype=bool),
            "infos/metric": np.asarray(cols["metric"], dtype=np.float64),
            "infos/objective": np.asarray(cols["objective"], dtype=np.float64),
        }

    def _collect_parallel(self, env, partial_path=None):
        """Collect the same episodes across processes (``n_workers > 1``). Exact path (default):
        the parent replays the serial draw order without stepping the env and ships
        ``(reset_seed, actions)``, so the file equals the serial one bit for bit. Legacy path
        (``params["parallel"]``, envs with ``clamp_action`` whose walk reads the actuator
        state): one reset/action seed pair per episode, drawn up front. ``env_factory`` must
        be picklable (``functools.partial(instantiate, cfg.env)``): each worker builds its
        own env."""
        if self.env_factory is None:
            raise ValueError(
                "n_workers > 1 needs env_factory=<picklable zero-arg callable returning a "
                "fresh env>; the env instance itself cannot be shipped to a worker"
            )
        p = self.params
        rng = np.random.default_rng(p["seed"])
        if p["parallel"]:
            jobs = [
                (self.env_factory, p, int(rng.integers(1 << 30)), int(rng.integers(1 << 30)), None)
                for _ in range(p["n_episodes"])
            ]
        else:
            # the serial draw order of _collect / _episode_records, env-free
            env.action_space.seed(int(rng.integers(1 << 30)))
            jobs = []
            for _ in range(p["n_episodes"]):
                reset_seed = int(rng.integers(1 << 30))
                direction = _drift_direction(env, rng) if p["drift"] else None
                acts = []
                for t in range(p["T"]):
                    if p["drift"] and t and t % p["segment"] == 0:
                        direction = _drift_direction(env, rng)
                    acts.append(_walk_action(env, rng, p, direction))
                jobs.append((self.env_factory, p, reset_seed, None, np.stack(acts)))
        keys = ("obs", "act", "rew", "next", "term", "timeout", "metric", "objective")
        cols = {k: [] for k in keys}
        ctx = mp.get_context("spawn")  # fork + an initialized CUDA context deadlocks
        counter = ctx.Value("i", 0)
        n_gpus = 0
        try:
            import torch

            n_gpus = torch.cuda.device_count()
        except ImportError:
            pass
        # BLAS threads: a spawned child sizes its thread pool when it imports numpy, which
        # happens while unpickling the job, i.e. before any initializer of ours runs. So it
        # has to be in the environment beforehand; 20 workers each opening a 22-thread pool
        # was measured ~3x slower than one thread each.
        saved = {v: os.environ.get(v) for v in _THREAD_VARS}
        os.environ.update({v: "1" for v in _THREAD_VARS})
        has_objective = False
        writer = _PartialWriter(partial_path, p) if partial_path is not None else None
        try:
            with ctx.Pool(
                self.n_workers, initializer=_init_worker, initargs=(counter, n_gpus)
            ) as pool:
                for i, (rec, has_objective) in enumerate(pool.imap(_episode_job, jobs)):
                    _append_episode(cols, p, rec, has_objective)
                    if writer is not None and (
                        (i + 1) % self.checkpoint_every == 0 or i + 1 == len(jobs)
                    ):
                        writer.append(cols, i + 1)
                    elif (i + 1) % max(1, len(jobs) // 20) == 0:
                        print(f"dataset: {i + 1}/{len(jobs)} episodes", flush=True)
        finally:
            if writer is not None:
                writer.close()
            for var, val in saved.items():
                os.environ.pop(var, None) if val is None else os.environ.__setitem__(var, val)
        return self._pack(cols)

    def _collect(self, env, partial_path=None):
        """Anchored episodes are *executed* from the optimum outward but *stored* goal-ward:
        reversed, with actions negated. For additive actuator dynamics ``(o_{t+1}, -a_t) ->
        o_t`` is an exact transition (given no actuator clipping during the walk), so the
        stored trajectories end at the optimum; rewards follow ``_append_episode``.
        Unanchored collection is stored forward as executed."""
        p, rng = self.params, np.random.default_rng(self.params["seed"])
        # the action space has its own hidden rng; seed it from ours so the
        # whole dataset is a function of one seed ("same seed => same file" is
        # what the nested-subset reuse relies on)
        env.action_space.seed(int(rng.integers(1 << 30)))
        keys = ("obs", "act", "rew", "next", "term", "timeout", "metric", "objective")
        cols = {k: [] for k in keys}
        if self.n_workers > 1:
            return self._collect_parallel(env, partial_path)
        # the level objective O(x) alongside the step reward: on envs whose
        # reward is a potential difference, training targets that need the
        # *level* (e.g. the AC-WM losses) cannot be recovered from
        # the rewards alone
        has_objective = hasattr(env, "compute_objective")

        writer = _PartialWriter(partial_path, p) if partial_path is not None else None
        try:
            for i in range(p["n_episodes"]):
                seed = int(rng.integers(1 << 30))
                rec = _episode_records_retrying(env, p, rng, seed, has_objective)
                _append_episode(cols, p, rec, has_objective)
                if writer is not None and (
                    (i + 1) % self.checkpoint_every == 0 or i + 1 == p["n_episodes"]
                ):
                    writer.append(cols, i + 1)
        finally:
            if writer is not None:
                writer.close()

        return self._pack(cols)

    def _save(self, path, data):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with h5py.File(tmp, "w") as f:
            for key, arr in data.items():
                # gzip pays off for image arrays; negligible for vectors
                f.create_dataset(key, data=arr, compression="gzip" if arr.ndim > 2 else None)
            f.attrs["created"] = datetime.now(timezone.utc).isoformat()
            for key, value in self.params.items():
                f.attrs[key] = value if np.isscalar(value) else json.dumps(value)
        os.replace(tmp, path)
        return path


def load_run(run_dir, with_dataset=True, device=None):
    """Rebuild ``(env, model, dataset, eval_result)`` from a run directory: env and dataset
    from ``.hydra/config.yaml`` (``with_dataset=False`` skips the dataset), the model from
    the owning trainer's builder plus ``ac_wm_model.pt`` or ``world_model_best.pt``, and
    ``eval_result`` with ``progress.json`` under ``"summary"`` and the ``(episodes, steps+1)``
    curves of ``eval_curves.npz`` under ``"curves"`` (``None`` if absent)."""
    import sys

    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from positioning_wms.world_model import get_device

    # the trainer entry points (train_ac_wm.py, train_vanilla_wm.py) live at the
    # repo root, not in the package -- make them importable regardless of the
    # caller's cwd
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    run_dir = Path(run_dir)
    config = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    dev = torch.device(device) if device else get_device()
    env = instantiate(config.env)

    model = None
    if (run_dir / "ac_wm_model.pt").exists():
        from train_ac_wm import build_model

        obs0, _ = env.reset(seed=int(config.seed))
        ckpt = torch.load(run_dir / "ac_wm_model.pt", map_location=dev)
        model = build_model(
            config, np.asarray(obs0).shape, int(ckpt.get("n_actions", ckpt["d"])), dev
        )
        model.load_state_dict(ckpt["model"])
        model.eval()
    elif (run_dir / "world_model_best.pt").exists():
        from train_vanilla_wm import build_world_model

        model = build_world_model(config, env, dev)
        model.load(run_dir / "world_model_best.pt", dev)
        model.eval()

    dataset = None
    if with_dataset and "dataset" in config:
        dataset = instantiate(config.dataset, env=env)

    eval_result = {"summary": json.loads((run_dir / "progress.json").read_text()), "curves": None}
    curves_path = run_dir / "eval_curves.npz"
    if curves_path.exists():
        with np.load(curves_path) as f:
            # trainers store one array under "curves"; runs from before that
            # convention keep their dict of named arrays
            eval_result["curves"] = (
                f["curves"] if list(f.files) == ["curves"] else {k: f[k] for k in f.files}
            )
    return env, model, dataset, eval_result


def dataset_root(root=None):
    """Shared dataset directory, next to the run dirs."""
    if root is not None:
        return Path(root)
    return Path(os.environ.get("WORKING_DIR", "outputs")) / "positioning_wms" / "datasets"


def dataset_roots(root=None):
    """Directories to *read* datasets from: the shared store first, then the repo-local
    fallback ``outputs/positioning_wms/datasets``; collection writes to the first writable one."""
    roots = [dataset_root(root)]
    if root is None:
        local = Path(__file__).resolve().parents[1] / "outputs" / "positioning_wms" / "datasets"
        if local not in roots:
            roots.append(local)
    return roots


def writable_root(roots):
    """First directory in ``roots`` we can create files in; raises if none."""
    for candidate in roots:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".writable"
            probe.touch()
            probe.unlink()
            return candidate
        except OSError:
            continue
    raise OSError(f"no writable dataset directory among {[str(r) for r in roots]}")


def load_dataset(path):
    """Read a stored dataset file; returns ``(data, metadata)``."""

    def keys(f, prefix=""):
        for key, item in f.items():
            name = f"{prefix}{key}"
            if isinstance(item, h5py.Group):
                yield from keys(item, prefix=f"{name}/")
            else:
                yield name

    with h5py.File(path, "r") as f:
        return {key: f[key][()] for key in keys(f)}, dict(f.attrs)


if __name__ == "__main__":
    from positioning_wms.envs.beam_alignment import CheetahEnv

    env = CheetahEnv(observation_mode="features", start_spread=0.25)
    dataset = OfflineDataset(env, n_episodes=50, T=10, seed=0, look_back=4)
    obs, actions, rewards, metric = dataset.episodes
    print(f"episodes: obs {obs.shape}  actions {actions.shape}")
    o_win, a_win, o_next, r = next(dataset.batches(256, np.random.default_rng(0)))
    print(f"batch (look_back={dataset.look_back}): o_win {o_win.shape}  o_next {o_next.shape}")
    print(f"anchored starts: median first-step metric {np.median(metric[:, 0]):.2e} m")
