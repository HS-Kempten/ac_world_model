"""Vanilla world model with a planner: the RG-WM, S-WM and MPC-WM baselines.

Encoder, latent dynamics and reward head trained jointly to predict (``world_model_loss``),
and a planner that maximises the model's own one-step reward estimate
``J(a) = r(g(e(h_t), a)) - rho |a|_1`` over the action box:

* ``planner.optimizer=gradient`` -- projected gradient ascent (RG-WM)
* ``planner.optimizer=cem``      -- cross-entropy sampling (S-WM)
* ``planner.optimizer=cem planner.cem_horizon=5`` -- the sampler over a horizon (MPC-WM)

``train.offline=true`` trains once on the stored datasets AC-WM uses; the default is the
Dyna-style online loop (random warmup, then rollout with planner -> aggregate -> train).
Writes ``world_model_best.pt``, ``eval_curves.npz`` and ``progress.json`` to the run dir::

    python train_vanilla_wm.py env=beam_alignment train.offline=true planner.optimizer=cem
"""

import json
import secrets
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from positioning_wms.data import env_metric
from positioning_wms.models import (
    AEEmbedding,
    IdentityEmbedding,
    LatentRewardPredictor,
    KeypointEmbedding,
    PhaseStepContrastEmbedding,
    PhaseStepEmbedding,
    SpectralEmbedding,
)
from positioning_wms.world_model import WorldModel, get_device

# wandb-style 8-char run id, drawn at launch for the run dir name; main()
# reads it back from the dir and hands it to wandb.init(id=...), so folder
# name and wandb run id are the same. Hydra resolves run.dir exactly once.
# replace=True: load_run imports both trainers, which both register this.
OmegaConf.register_new_resolver(
    "rand_id",
    lambda: "".join(secrets.choice("0123456789abcdefghijklmnopqrstuvwxyz") for _ in range(8)),
    replace=True,
)


class WindowBuffer:
    """Episodes stored once, sampled as look-back windows: ``add`` pads each episode at the
    front (first obs repeated, zero actions), so a window is a plain slice gathered by index."""

    def __init__(self, look_back, pad_window=True):
        self.look_back = int(look_back)
        # False: no padding -- windows hold real frames only, so an episode's first
        # look_back-1 transitions are not trained on (the controller probes them at test
        # time instead)
        self.pad_window = bool(pad_window)
        self._episodes = []
        self._index = []  # (episode, t) with t indexing the transition

    def add(self, obs, act, rew):
        obs, act = np.asarray(obs, np.float32), np.asarray(act, np.float32)
        rew = np.asarray(rew, np.float32)
        n = min(len(obs) - 1, len(act), len(rew))
        if n < 1:
            return
        lb = self.look_back
        e = len(self._episodes)
        if self.pad_window:
            pad_o = np.repeat(obs[:1], lb - 1, axis=0)
            pad_a = np.zeros((lb - 1,) + act.shape[1:], np.float32)
            self._episodes.append((np.concatenate([pad_o, obs]), np.concatenate([pad_a, act]), rew))
            self._index.extend((e, t) for t in range(n))
        else:
            # window t..t+lb-1 (real frames) predicts frame t+lb, earns rew[t+lb-1]
            self._episodes.append((obs, act, rew[lb - 1 :]))
            self._index.extend((e, t) for t in range(n - lb + 1))

    def __len__(self):
        return len(self._index)

    @property
    def episodes(self):
        return len(self._episodes)

    def all_rewards(self):
        return np.concatenate([r for _o, _a, r in self._episodes])

    def batches(self, batch_size, rng, device):
        """Yield ``(o_win, a_win, o_next, r)`` tensors, one epoch's worth."""
        lb, order = self.look_back, rng.permutation(len(self._index))
        for lo in range(0, len(order), int(batch_size)):
            rows = [self._index[j] for j in order[lo : lo + int(batch_size)]]
            o = np.stack([self._episodes[e][0][t : t + lb] for e, t in rows])
            a = np.stack([self._episodes[e][1][t : t + lb] for e, t in rows])
            o2 = np.stack([self._episodes[e][0][t + lb] for e, t in rows])
            r = np.array([self._episodes[e][2][t] for e, t in rows], np.float32)
            yield tuple(
                torch.as_tensor(x, dtype=torch.float32, device=device) for x in (o, a, o2, r)
            )


def world_model_loss(wm, o_win, a_win, o_next, r, dim_weights=None, reward_mode="pred"):
    """Joint loss ``total = rec + dyn + rew``: the embedding's own loss (reconstruction +
    variance floor, zero for the identity), the one-step latent prediction error against a
    *stop-gradient* target (the dynamics chases the encoder, so the encoder cannot collapse
    its targets), and the reward head's standardized MSE on the *predicted* next latent, which
    is what the planner feeds it. ``reward_mode="encoded"`` trains the head on the encoded
    latent instead and runs the ``pred`` branch with the head frozen."""
    b, lb = o_win.shape[0], o_win.shape[1]
    z_win = wm.embedding.encode(o_win.reshape(b * lb, *o_win.shape[2:])).reshape(b, lb, -1)
    z_next = wm.embedding.encode(o_next)
    pred = wm.predict(z_win, a_win)

    sq = (pred - z_next.detach()) ** 2
    if dim_weights is not None:
        sq = sq * dim_weights
    dyn = sq.mean()
    if reward_mode == "encoded":
        # The head learns from the CLEAN encoded latent (on images, training it
        # on ``pred`` caps at ~0.95 standardized MSE -- the dynamics error
        # swamps the signal). The pred branch keeps running
        # with the head's parameters frozen, so the dynamics is still shaped
        # to produce latents the head scores correctly -- pred is what the
        # planner feeds at plan time.
        from torch.func import functional_call

        frozen = {k: v.detach() for k, v in wm.reward.named_parameters()}
        rew = wm.reward.loss(wm.reward(z_next), r) + wm.reward.loss(
            functional_call(wm.reward, frozen, (pred,)), r
        )
    else:  # "pred" -- the original composition
        rew = wm.reward.loss(wm.reward(pred), r)
    rec = wm.embedding.loss(o_next, z_next)
    return {
        "total": rec + dyn + rew,
        "dyn": float(dyn.detach()),
        "rew": float(rew.detach()),
        "rec": float(rec.detach()),
        "z_var": float(z_next.detach().var(dim=0).mean()),
    }


def _objective_setup(objective, goal_dims, target, device):
    """Validate the planner objective and build its tensors (None where unused)."""
    if objective not in ("maximize_reward", "match_target", "maximize_sum"):
        raise ValueError(f"unknown objective {objective!r}")
    if objective == "maximize_reward":
        return None, None
    if goal_dims is None or not len(goal_dims):
        raise ValueError(f"objective={objective!r} needs goal_dims")
    dims = torch.as_tensor(np.asarray(goal_dims), dtype=torch.long, device=device)
    tgt = None
    if objective == "match_target":
        if target is None:
            raise ValueError("objective='match_target' needs a target")
        tgt = torch.as_tensor(np.asarray(target), dtype=torch.float32, device=device).reshape(1, -1)
    return dims, tgt


def plan_action(
    wm,
    z,
    a_hist,
    goal_dims=None,
    objective="maximize_reward",
    target=None,
    opt_steps=80,
    lr=0.05,
    action_reg=0.01,
    action_reg_l2=0.0,
    action_clip=1.0,
    project=True,
    optimizer="gradient",
    cem_horizon=1,
    cem_samples=512,
    cem_elites=64,
    cem_iters=5,
    cem_init_std=0.5,
):
    """Optimize the next action on the model's prediction. ``optimizer``: ``gradient`` is Adam
    through the differentiable model, ``cem`` sampling-based MPC on the same model; at
    ``cem_horizon=1`` the two objectives are identical. ``objective``: ``maximize_reward``
    (the reward head on the predicted next latent), or the ablation objectives
    ``match_target`` / ``maximize_sum``, which read known state dimensions (state envs only)."""
    # planning optimizes the action only; z may arrive carrying the encoder's
    # autograd graph, which the second backward() would kill
    z = z.detach()
    a_hist = a_hist.detach()
    if optimizer == "cem":
        return _plan_cem(
            wm,
            z,
            a_hist,
            goal_dims,
            objective,
            target,
            horizon=cem_horizon,
            samples=cem_samples,
            elites=cem_elites,
            iters=cem_iters,
            init_std=cem_init_std,
            action_reg=action_reg,
            action_reg_l2=action_reg_l2,
            action_clip=action_clip,
        )
    if optimizer != "gradient":
        raise ValueError(f"unknown optimizer {optimizer!r}")
    return _plan_gradient(
        wm,
        z,
        a_hist,
        goal_dims,
        objective,
        target,
        opt_steps=opt_steps,
        lr=lr,
        action_reg=action_reg,
        action_reg_l2=action_reg_l2,
        action_clip=action_clip,
        project=project,
    )


def _plan_gradient(
    wm,
    z,
    a_hist,
    goal_dims=None,
    objective="maximize_reward",
    target=None,
    opt_steps=80,
    lr=0.05,
    action_reg=0.01,
    action_reg_l2=0.0,
    action_clip=1.0,
    project=True,
):
    """Adam on the action through the model; one step of lookahead.

    ``project`` clamps the action into the box after every optimizer step
    (projected gradient descent), so every iterate stays feasible.
    """
    a = torch.zeros(1, 1, wm.n_actions, device=wm.device, requires_grad=True)
    opt = torch.optim.Adam([a], lr=lr)
    dims, tgt = _objective_setup(objective, goal_dims, target, wm.device)

    # cuDNN refuses RNN backward outside train mode; safe to flip since no
    # dynamics net has dropout/batchnorm and only `a` is optimized.
    was_training = wm.dynamics.training
    wm.dynamics.train()
    try:
        for _ in range(int(opt_steps)):
            opt.zero_grad()
            a_in = torch.cat([a_hist, a], dim=1)
            nxt = wm.predict(z, a_in)
            if objective == "maximize_reward":
                loss = -wm.predict_reward(nxt).mean()
            else:
                goal = nxt[:, dims]
                loss = (
                    ((tgt - goal) ** 2).mean()
                    if objective == "match_target"
                    else -goal.sum(dim=1).mean()
                )
            # L1 is a constant pull to zero (a dead zone where the reward is flat); L2 makes
            # the one-step optimum a* = grad_a r / (2 lambda) -- an action proportional to the
            # reward slope that shrinks by itself near the optimum, the planner's counterpart
            # of the AC-WM's closed-form proportional control
            (loss + action_reg * a.abs().mean() + action_reg_l2 * a.pow(2).mean()).backward()
            opt.step()
            if project:
                with torch.no_grad():
                    a.clamp_(-action_clip, action_clip)
    finally:
        wm.dynamics.train(was_training)

    return np.clip(a.detach()[0, 0].cpu().numpy(), -action_clip, action_clip).astype(np.float32)


@torch.no_grad()
def _plan_cem(
    wm,
    z,
    a_hist,
    goal_dims=None,
    objective="maximize_reward",
    target=None,
    horizon=1,
    samples=512,
    elites=64,
    iters=5,
    init_std=0.5,
    action_reg=0.01,
    action_reg_l2=0.0,
    action_clip=1.0,
):
    """Cross-entropy method over action sequences (PETS-style sampling MPC); the cost is summed
    over the horizon and at ``horizon=1`` reduces exactly to the gradient planner's objective."""
    dims, tgt = _objective_setup(objective, goal_dims, target, wm.device)

    n, h, k = int(samples), int(horizon), min(int(elites), int(samples))
    mu = torch.zeros(h, wm.n_actions, device=wm.device)
    std = torch.full((h, wm.n_actions), float(init_std), device=wm.device)

    for _ in range(int(iters)):
        seq = (mu + std * torch.randn(n, h, wm.n_actions, device=wm.device)).clamp(
            -action_clip, action_clip
        )
        z_cur = z.expand(n, -1, -1).contiguous()
        a_cur = a_hist.expand(n, -1, -1).contiguous()
        cost = torch.zeros(n, device=wm.device)
        for t in range(h):
            a_t = seq[:, t].unsqueeze(1)  # (n, 1, n_actions)
            nxt = wm.predict(z_cur, torch.cat([a_cur, a_t], dim=1))
            if objective == "maximize_reward":
                cost = cost - wm.predict_reward(nxt)
            else:
                goal = nxt[:, dims]
                cost = cost + (
                    ((tgt - goal) ** 2).mean(dim=1)
                    if objective == "match_target"
                    else -goal.sum(dim=1)
                )
            cost = (
                cost
                + action_reg * seq[:, t].abs().mean(dim=1)
                + action_reg_l2 * seq[:, t].pow(2).mean(dim=1)
            )
            # slide both windows; history becomes partly model-predicted
            z_cur = torch.cat([z_cur[:, 1:], nxt.unsqueeze(1)], dim=1)
            if wm.look_back > 1:
                a_cur = torch.cat([a_cur[:, 1:], a_t], dim=1)

        idx = torch.topk(cost, k, largest=False).indices
        elite_seq = seq[idx]
        mu, std = elite_seq.mean(dim=0), elite_seq.std(dim=0).clamp_min(1e-6)

    # receding horizon: execute the first action, discard the rest
    return np.clip(mu[0].cpu().numpy(), -action_clip, action_clip).astype(np.float32)


def rollout(
    wm,
    env,
    look_back,
    device,
    planner_cfg,
    rng,
    explore_std=0.0,
    random_actions=False,
    seed=None,
    pad_window=True,
):
    """One real-env episode driven by the planner (or random actions). Returns ``(obs, actions,
    rewards, metrics)``; ``obs`` and ``metrics`` have one more entry than the others and
    ``rewards[t]`` is earned by ``obs[t + 1]``. With ``pad_window=False`` the first
    ``look_back-1`` actions are random probes, as for the AC-WM history encoder."""
    o, info = env.reset(seed=seed)
    o = np.asarray(o, dtype=np.float32)
    window = [o] * look_back
    n_actions = int(np.prod(env.action_space.shape))
    a_hist = torch.zeros(1, look_back - 1, n_actions, device=device)
    clip = float(np.max(np.abs(env.action_space.high)))
    probes = 0 if pad_window else look_back - 1

    obs, actions, rewards = [o], [], []
    metrics = [env_metric(env)]

    while True:
        if random_actions or len(actions) < probes:
            action = rng.uniform(-clip, clip, n_actions).astype(np.float32)
        else:
            action = plan_action(
                wm, wm.encode_window(window), a_hist, action_clip=clip, **planner_cfg
            )
            if explore_std > 0:
                action = action + rng.normal(0, explore_std, n_actions)
        action = np.clip(action, -clip, clip).astype(np.float32)

        o, reward, terminated, truncated, info = env.step(action)
        o = np.asarray(o, dtype=np.float32)
        actions.append(action)
        obs.append(o)
        rewards.append(float(reward))
        metrics.append(env_metric(env))

        window = window[1:] + [o]
        if look_back > 1:
            a_t = torch.as_tensor(action, dtype=torch.float32, device=device).reshape(1, 1, -1)
            a_hist = torch.cat([a_hist[:, 1:], a_t], dim=1)
        if terminated or truncated:
            break

    return (
        np.asarray(obs, dtype=np.float32),
        np.asarray(actions, dtype=np.float32),
        np.asarray(rewards, dtype=np.float32),
        np.asarray(metrics, dtype=np.float64),
    )


def train_world_model(
    wm, buffer, opt, epochs, batch_size, device, dim_weights, rng, reward_mode="pred"
):
    """Joint training of embedding + dynamics + reward head (``world_model_loss``). Returns the
    last epoch's mean loss parts plus ``dyn_nmse``, the dynamics MSE over latent variance
    (``1 - R^2`` of the one-step prediction); ``rew`` is in standardized units."""
    wm.train()
    wm.reward.fit_normalizer(torch.as_tensor(buffer.all_rewards(), device=device))
    stats = {}
    for _ in range(int(epochs)):
        sums, n = {}, 0
        for o_win, a_win, o_next, r in buffer.batches(batch_size, rng, device):
            parts = world_model_loss(wm, o_win, a_win, o_next, r, dim_weights, reward_mode)
            opt.zero_grad()
            parts["total"].backward()
            opt.step()
            n += 1
            for k in ("dyn", "rew", "rec", "z_var"):
                sums[k] = sums.get(k, 0.0) + parts[k]
        stats = {k: v / max(n, 1) for k, v in sums.items()}
    stats["dyn_nmse"] = stats["dyn"] / max(stats.pop("z_var"), 1e-12)
    return stats


def evaluate(wm, env, look_back, device, steps, episodes, planner_cfg, rng, pad_window=True):
    """Planner-only episodes, not recorded into the buffer. Returns the median (best, final)
    metric, a diagnostics dict with the no-action reference (the metric right after reset) and
    the raw ``(episodes, steps+1)`` metric curves (persisted to ``eval_curves.npz``)."""
    wm.eval()
    if int(episodes) == 0:
        # Explicitly no evaluation: the run trains and checkpoints, and the control result is
        # reported as missing rather than as a number nothing measured. Used to train on
        # stored hardware data without the robot; evaluate the checkpoint afterwards at the
        # bench.
        print("[plan] evaluation skipped (episodes=0)", flush=True)
        return None, None, {}, np.empty((0, int(steps) + 1), dtype=np.float64)
    curves = []
    previous_max = env.max_steps
    env.max_steps = int(steps)
    try:
        for _ in range(int(episodes)):
            _o, _a, _r, m = rollout(
                wm, env, look_back, device, planner_cfg, rng, pad_window=pad_window
            )
            curves.append(m)
    finally:
        env.max_steps = previous_max
    # pad episodes that ended early with their last value, so the raw curves
    # stack into one (episodes, steps+1) array for plotting
    n_max = max(len(m) for m in curves)
    curves = np.array([np.concatenate([m, np.full(n_max - len(m), m[-1])]) for m in curves])
    bests, finals, refs = curves.min(axis=1), curves[:, -1], curves[:, 0]
    ref = float(np.median(refs))
    diag = {
        "eval/reference_no_action": ref,
        "eval/gain_over_no_action": ref - float(np.median(finals)),
    }
    return float(np.median(bests)), float(np.median(finals)), diag, curves


def build_world_model(config, env, device):
    """Build the (untrained) WorldModel for this config: identity embedding for vector
    observations, ``world_model.image_encoder`` for images. Shared by ``main`` and ``load_run``
    so a reloaded model cannot drift from the trained one."""
    look_back = int(config.world_model.look_back)
    n_actions = int(np.prod(env.action_space.shape))
    # From the declared space rather than from a reset. Every env here emits exactly its
    # observation_space (every env keeps that contract), and on the
    # real bolt a reset is a hardware transaction: it attaches the robot and scatters it. An
    # offline run that only reads a stored dataset would otherwise be impossible without the
    # BOLT+ awake -- see conf/env/sphero_real.yaml. Envs that do not declare a shape fall back.
    space = getattr(env, "observation_space", None)
    if space is not None and getattr(space, "shape", None):
        obs_shape = tuple(space.shape)
    else:
        obs0, _info = env.reset(seed=int(config.seed))
        obs_shape = np.asarray(obs0).shape
    if len(obs_shape) == 3:
        # AEEmbedding range-normalizes 0..255 frames internally (like
        # SpatialSoftmaxEncoder), so both pre-scaled ([0, 1], bolt) and raw
        # uint8 image envs (cheetah image mode) are fine here.
        z_dim = int(config.world_model.latent_dim)
        which = str(config.world_model.get("image_encoder", "ae"))
        if which == "spectral":
            # the reconstruction objective of the autoencoder need not preserve local
            # sharpness, which on optiland is the whole signal; see SpectralEmbedding
            embedding = SpectralEmbedding(o_dim=obs_shape, z_dim=z_dim).to(device)
        elif which == "keypoint":
            # soft-argmax keypoints (the AC-WM's trunk): positions by construction -- the AE
            # latent does not hold the ball position on bolt (readout ~ mean), so the
            # dynamics had nothing to predict; see KeypointEmbedding
            embedding = KeypointEmbedding(o_dim=obs_shape, z_dim=z_dim).to(device)
        elif which == "phase_step":
            # interferobot-only: temporal phase-stepping demodulation instead of treating the
            # (n_frames, H, W) scan as a multi-channel snapshot; see PhaseStepEmbedding
            embedding = PhaseStepEmbedding(o_dim=obs_shape, z_dim=z_dim).to(device)
        elif which == "phase_step_contrast":
            # phase_step plus one explicit fringe-contrast dimension the dynamics/reward
            # head can read directly; see PhaseStepContrastEmbedding. z_dim below is
            # reset to the embedding's own (latent_dim + 1), not config.world_model.latent_dim.
            embedding = PhaseStepContrastEmbedding(o_dim=obs_shape, learned_dim=z_dim).to(device)
        elif which == "ae":
            embedding = AEEmbedding(
                o_dim=obs_shape,
                z_dim=z_dim,
                with_decoder=bool(config.world_model.get("with_decoder", True)),
            ).to(device)
        else:
            raise ValueError(f"unknown world_model.image_encoder {which!r}")
        z_dim = embedding.z_dim
    else:
        z_dim = int(np.prod(obs_shape))
        embedding = IdentityEmbedding(obs_shape).to(device)
    reward_head = LatentRewardPredictor().to(device)
    reward_head(torch.zeros(1, z_dim, device=device))  # materialize the LazyLinear
    dynamics = instantiate(config.dynamics, look_back=look_back, z_dim=z_dim, n_actions=n_actions)
    return WorldModel(
        dynamics=dynamics,
        look_back=look_back,
        z_dim=z_dim,
        n_actions=n_actions,
        device=device,
        embedding=embedding,
        reward=reward_head,
    )


def planner_config(config):
    """Planner kwargs from the hydra config; null objective -> maximize_reward."""
    cfg = OmegaConf.to_container(config.planner, resolve=True)
    cfg["objective"] = cfg.get("objective") or "maximize_reward"
    return cfg


def load_run(run_dir, device=None):
    """Rebuild ``(wm, env, planner_cfg, config)`` from a run directory's ``.hydra/config.yaml``
    and ``world_model_best.pt``, so a trained planner can be evaluated elsewhere::

        wm, env, planner_cfg, config = load_run("<run_dir>")
        obs, actions, rewards, metrics = rollout(
            wm, env, wm.look_back, wm.device, planner_cfg, np.random.default_rng(0),
            pad_window=config.world_model.get("pad_window", True),
        )
    """
    run_dir = Path(run_dir)
    config = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    device = torch.device(device) if device else get_device()
    env = instantiate(config.env)
    wm = build_world_model(config, env, device)
    wm.load(run_dir / "world_model_best.pt", device)
    wm.eval()
    return wm, env, planner_config(config), config


@hydra.main(version_base=None, config_path="conf", config_name="vanilla_wm")
def main(config: DictConfig) -> None:
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    print(OmegaConf.to_yaml(config))

    device = torch.device(config.device) if config.device else get_device()
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(int(config.seed))

    env = instantiate(config.env)
    wm = build_world_model(config, env, device)
    image_mode = not isinstance(wm.embedding, IdentityEmbedding)
    z_dim, look_back = wm.z_dim, wm.look_back

    # one optimizer over everything -- embedding, dynamics and reward head
    # train jointly (see world_model_loss)
    opt = torch.optim.Adam(wm.parameters(), lr=float(config.train.lr))

    # optional per-dim up-weighting of the dynamics loss (state envs only;
    # a learned latent has no dims to name)
    dim_weights = None
    if config.train.sigma_dims and not image_mode:
        dim_weights = torch.ones(z_dim, device=device)
        for d in config.train.sigma_dims:
            dim_weights[int(d)] = float(config.train.sigma_weight)

    planner_cfg = planner_config(config)
    print(
        f"device={device}  z_dim={z_dim}  n_actions={wm.n_actions}  look_back={wm.look_back}  "
        f"optimizer={planner_cfg['optimizer']}  objective={planner_cfg['objective']}  "
        # name the embedding actually built, not a hardcoded "AE": image runs can be on
        # any of ae/sharpness/keypoint/spectral, and this line is the only place the
        # choice shows up in a run's log
        f"{f'image obs -> {type(wm.embedding).__name__}' if image_mode else 'state obs'}"
    )

    run = None
    if config.logging.wandb:
        import wandb

        run = wandb.init(
            id=output_dir.name.split("_")[0],  # run dir prefix == wandb run id
            project=config.logging.project,
            group=config.logging.group,
            job_type="vanilla_wm",
            name=f"{config.logging.run_name}_seed{config.seed}",
            config=OmegaConf.to_container(config, resolve=True),
        )
        # real env transitions as the shared x-axis of the online baselines
        run.define_metric("transitions")
        run.define_metric("eval/*", step_metric="transitions")
        run.define_metric("train/*", step_metric="transitions")

    pad_window = bool(config.world_model.get("pad_window", True))
    buffer = WindowBuffer(look_back, pad_window=pad_window)
    best_metric, best_state, best_iter = float("inf"), None, -1
    ckpt_path = output_dir / "world_model_best.pt"
    n_iters = int(config.train.n_iters)
    progress = []  # (transitions, metric) curve; eval episodes excluded

    if bool(config.train.offline):
        # Offline mode: train once on the shared dataset instead of the Dyna
        # loop -- the same data every other method trains on (OfflineDataset
        # speaks WindowBuffer's interface, so train_world_model is unchanged).
        dataset = instantiate(config.dataset, env=env, look_back=look_back, pad_window=pad_window)
        if isinstance(wm.embedding, (SpectralEmbedding, PhaseStepEmbedding, PhaseStepContrastEmbedding)):
            # the fixed front end's features need a scale; freeze it from the training split
            # before the first gradient step, the way an inference-mode BatchNorm would
            sample = dataset.data["observations"][: min(256, len(dataset.data["observations"]))]
            wm.embedding.calibrate(torch.as_tensor(np.asarray(sample), device=device).float())
            print(f"{type(wm.embedding).__name__} calibrated on", len(sample), "frames", flush=True)
        stats = train_world_model(
            wm,
            dataset,
            opt,
            config.train.offline_epochs,
            config.train.batch_size,
            device,
            dim_weights,
            rng,
            reward_mode=str(config.train.get("reward_mode", "pred")),
        )
        n_trans = len(dataset)
        wm.save(ckpt_path)
        print(
            f"[offline] {n_trans:6d} trans  dyn={stats['dyn']:.5f}  "
            f"rew_mse={stats['rew']:.4g} dyn_nmse={stats['dyn_nmse']:.4g}",
            flush=True,
        )
        best, final, diag, _curves = evaluate(
            wm,
            env,
            look_back,
            device,
            config.eval.steps,
            config.eval.episodes,
            planner_cfg,
            rng,
            pad_window=pad_window,
        )
        progress.append({"transitions": int(n_trans), "best": best, "final": final})
        if run:
            run.log(
                {
                    "transitions": n_trans,
                    "train/dyn_loss": stats["dyn"],
                    "train/dyn_nmse": stats["dyn_nmse"],
                    "train/reward_mse": stats["rew"],
                    "train/recon_loss": stats["rec"],
                    "eval/best_metric": best,
                    "eval/final_metric": final,
                    **diag,
                }
            )
        n_iters = 0  # skip the Dyna loop; the shared final eval below still runs

    for it in range(n_iters):
        frac = it / max(1, n_iters - 1)
        explore = config.train.explore_std_start + frac * (
            config.train.explore_std_end - config.train.explore_std_start
        )
        random_warmup = it == 0  # an untrained WM plans nonsense

        env.max_steps = int(config.train.max_steps)
        wm.eval()
        for _ in range(int(config.train.episodes_per_iter)):
            obs, actions, rewards, _m = rollout(
                wm,
                env,
                look_back,
                device,
                planner_cfg,
                rng,
                explore_std=0.0 if random_warmup else explore,
                random_actions=random_warmup,
            )
            buffer.add(obs, actions, rewards)
        n_trans = len(buffer)

        stats = train_world_model(
            wm,
            buffer,
            opt,
            config.train.epochs_per_iter,
            config.train.batch_size,
            device,
            dim_weights,
            rng,
            reward_mode=str(config.train.get("reward_mode", "pred")),
        )

        tag = "random warmup" if random_warmup else f"explore={explore:.3f}"
        metrics = {
            "iter": it,
            "transitions": n_trans,
            "train/dyn_loss": stats["dyn"],
            "train/dyn_nmse": stats["dyn_nmse"],
            "train/reward_mse": stats["rew"],
            "train/recon_loss": stats["rec"],
            "train/explore_std": 0.0 if random_warmup else float(explore),
            "train/episodes": buffer.episodes,
        }
        if it % int(config.eval.every) == 0 or it == n_iters - 1:
            best, final, diag, _curves = evaluate(
                wm,
                env,
                look_back,
                device,
                config.eval.steps,
                config.eval.episodes,
                planner_cfg,
                rng,
                pad_window=pad_window,
            )
            if best < best_metric:  # snapshot + persist immediately, survives a kill
                best_metric, best_iter = best, it
                best_state = {k: v.detach().clone() for k, v in wm.state_dict().items()}
                wm.save(ckpt_path)
            metrics.update({"eval/best_metric": best, "eval/final_metric": final})
            metrics.update(diag)
            progress.append({"transitions": int(n_trans), "best": best, "final": final})
            print(
                f"[iter {it:2d}] buffer={n_trans:6d} trans  dyn={stats['dyn']:.5f}  "
                f"planner(s{config.eval.steps}) best={best:.6f} final={final:.6f}  "
                f"rew_mse={stats['rew']:.4g} dyn_nmse={stats['dyn_nmse']:.4g}  ({tag})",
                flush=True,
            )
        else:
            print(
                f"[iter {it:2d}] buffer={n_trans:6d} trans  dyn={stats['dyn']:.5f}  "
                f"({tag}, no eval)",
                flush=True,
            )
        if run:
            run.log(metrics)

    if best_state is not None:
        wm.load_state_dict(best_state)
        print(
            f"best model = iteration {best_iter} (metric {best_metric:.6f}), saved to {ckpt_path}"
        )

    best, final, fdiag, curves = evaluate(
        wm,
        env,
        look_back,
        device,
        config.eval.steps,
        config.eval.final_episodes,
        planner_cfg,
        rng,
        pad_window=pad_window,
    )
    final_results = {"best": best, "final": final, **fdiag}
    if best is None:
        print("FINAL: evaluation skipped (eval.final_episodes=0)", flush=True)
    else:
        print(
            f"FINAL (best model): best={best:.6f}  final={final:.6f}  "
            f"({config.eval.final_episodes} episodes)",
            flush=True,
        )
    if run:
        run.log(
            {
                "final/best_metric": best,
                "final/final_metric": final,
                **{f"final/{k.split('/', 1)[-1]}": v for k, v in fdiag.items()},
            }
        )

    np.savez(output_dir / "eval_curves.npz", curves=curves)
    (output_dir / "progress.json").write_text(
        json.dumps(
            {
                "method": "vanilla_wm",
                "seed": int(config.seed),
                "eval_steps": int(config.eval.steps),
                "curve": progress,
                "final": {"episodes": int(config.eval.final_episodes), **final_results},
            },
            indent=2,
        )
    )

    if run:
        run.finish()
    print(f"done. output dir: {output_dir}")


if __name__ == "__main__":
    main()
