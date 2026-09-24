"""COMBO baseline (Yu et al. 2021) on the shared offline datasets, from OfflineRL-Kit.

The second offline model-based baseline next to MOPO (``train_mopo.py``): the same probabilistic
ensemble and branched model rollouts, but instead of penalising the model's reward by its
uncertainty, COMBO regularises the critic conservatively -- CQL's penalty pushes Q down on
state-action pairs drawn from the model rollouts and up on the dataset's. The algorithm is the
reference implementation (``COMBOPolicy(CQLPolicy)``) vendored in
``positioning_wms/baselines/offlinerlkit``; networks, optimisers and the cosine schedule on the
actor's learning rate are built as the reference ``run_combo.py`` does. The trainer loop, the
dataset, the observation window ``k`` and the evaluation protocol are MOPO's
(``train_mopo.train_model_based``), so a COMBO row is comparable to a MOPO, CQL or AC-WM row on
the same data::

    python train_combo.py env=beam_alignment dataset.n_episodes=1500 dataset.seed=0 seed=0
"""

import functools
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
    COMBOPolicy,
    Critic,
    EnsembleDynamics,
    EnsembleDynamicsModel,
    ReplayBuffer,
    StandardScaler,
    TanhDiagGaussian,
)
from positioning_wms.world_model import get_device
from train_mopo import (
    REFERENCE_EPOCH,
    action_bound,
    bound_actions,
    checkpoint_path,
    never_terminates,
    normalise_rewards,
    policy_adapter,
    train_model_based,
    window_dataset,
)


def build_policy(obs_dim, act_dim, action_space, config, device):
    """Networks, optimisers, dynamics and policy exactly as OfflineRL-Kit's run_combo.py builds
    them (MLP actor and critics, tanh-Gaussian actor, automatic entropy coefficient with target
    -|A|, MOPO's Swish ensemble without a reward penalty, the CQL knobs of the reference script).
    Returns the policy and the actor's cosine LR schedule (None when ``combo.actor_lr_cosine``
    is off), stepped once per reference epoch by the trainer."""
    sac, ens, combo = config.sac, config.ensemble, config.combo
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
        max_mu=float(action_space.high[0]),
    )
    actor = ActorProb(actor_backbone, dist, dev)
    critic1 = Critic(critic1_backbone, dev)
    critic2 = Critic(critic2_backbone, dev)
    actor_optim = torch.optim.Adam(actor.parameters(), lr=float(sac.actor_lr))
    critic1_optim = torch.optim.Adam(critic1.parameters(), lr=float(sac.critic_lr))
    critic2_optim = torch.optim.Adam(critic2.parameters(), lr=float(sac.critic_lr))
    scheduler = None
    if bool(combo.actor_lr_cosine):
        # run_combo.py: CosineAnnealingLR(actor_optim, args.epoch), stepped once per epoch of
        # step_per_epoch=1000 gradient steps
        epochs = max(1, int(config.n_steps) // REFERENCE_EPOCH)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(actor_optim, epochs)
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
    # no penalty_coef: COMBO's conservatism sits in the critic, the model's reward is used as is
    dynamics = EnsembleDynamics(dynamics_model, dynamics_optim, StandardScaler(), never_terminates)
    policy = COMBOPolicy(
        dynamics,
        actor,
        critic1,
        critic2,
        actor_optim,
        critic1_optim,
        critic2_optim,
        action_space=action_space,
        tau=float(sac.tau),
        gamma=float(sac.gamma),
        alpha=alpha,
        cql_weight=float(combo.cql_weight),
        temperature=float(combo.temperature),
        max_q_backup=bool(combo.max_q_backup),
        deterministic_backup=bool(combo.deterministic_backup),
        with_lagrange=bool(combo.with_lagrange),
        lagrange_threshold=float(combo.lagrange_threshold),
        cql_alpha_lr=float(combo.cql_alpha_lr),
        num_repeart_actions=int(combo.num_repeat_actions),  # upstream's spelling of the kwarg
        uniform_rollout=bool(combo.uniform_rollout),
        rho_s=str(combo.rho_s),
    )
    return policy, scheduler


def load_policy(run_dir, device, env, ckpt="best"):
    """The trained policy of a run dir behind its window adapter: networks rebuilt from the
    run's config, weights from ``train_mopo.checkpoint_path(run_dir, ckpt)``."""
    run_dir = Path(run_dir)
    config = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    k = int(OmegaConf.select(config, "model.history", default=1) or 1)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    win_dim = k * obs_dim + (k - 1) * act_dim
    policy, _ = build_policy(win_dim, act_dim, env.action_space, config, device)
    policy.load_state_dict(torch.load(checkpoint_path(run_dir, ckpt), map_location=device))
    policy.eval()
    return policy_adapter(policy, k, act_dim, action_bound(config, "combo"))


@hydra.main(version_base=None, config_path="conf", config_name="combo")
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

    env = instantiate(config.env)  # measurement only: COMBO never steps the env for data
    env.reset(seed=seed)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    k = int(OmegaConf.select(config, "model.history", default=1) or 1)
    win_dim = k * obs_dim + (k - 1) * act_dim

    dataset = instantiate(config.dataset, env=env, env_factory=functools.partial(instantiate, config.env))
    bound = action_bound(config, "combo")
    data = window_dataset(bound_actions(dataset.data, bound), k)
    data = normalise_rewards(data, OmegaConf.select(config, "combo.reward_norm", default=None))
    if not bool(config.combo.dataset_terminals):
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
    combo = config.combo
    fake_buffer = ReplayBuffer(
        int(combo.rollout_batch_size) * int(combo.rollout_length) * int(combo.model_retain_epochs),
        (win_dim,),
        np.float32,
        act_dim,
        np.float32,
        str(device),
    )

    policy, scheduler = build_policy(win_dim, act_dim, env.action_space, config, device)
    adapter = policy_adapter(policy, k, act_dim, bound)

    train_model_based(
        config,
        combo,
        policy,
        adapter,
        env,
        real_buffer,
        fake_buffer,
        output_dir,
        "combo",
        started,
        k,
        seed,
        lr_scheduler=scheduler,
    )


if __name__ == "__main__":
    main()
