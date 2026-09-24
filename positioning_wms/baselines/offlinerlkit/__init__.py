"""MOPO and COMBO from OfflineRL-Kit (Sun et al.), vendored.

Source: https://github.com/yihaosun1124/OfflineRL-Kit, commit
3962aa8709887695a136349a3a86ab7242740668 (2026-08-09), MIT license (LICENSE next to this file).
Only the files MOPO and COMBO need are vendored; every change to them is listed in PATCHES.md.
The trainers around them (dataset, evaluation protocol, outputs) are ``train_mopo.py`` and
``train_combo.py`` at the repo root.
"""

from .buffer.buffer import ReplayBuffer
from .dynamics.ensemble_dynamics import EnsembleDynamics
from .modules.actor_module import ActorProb
from .modules.critic_module import Critic
from .modules.dist_module import TanhDiagGaussian
from .modules.dynamics_module import EnsembleDynamicsModel
from .nets.mlp import MLP
from .policy.model_based.combo import COMBOPolicy
from .policy.model_based.mopo import MOPOPolicy
from .policy.model_free.cql import CQLPolicy
from .policy.model_free.sac import SACPolicy
from .utils.scaler import StandardScaler

__all__ = [
    "ActorProb",
    "COMBOPolicy",
    "CQLPolicy",
    "Critic",
    "EnsembleDynamics",
    "EnsembleDynamicsModel",
    "MLP",
    "MOPOPolicy",
    "ReplayBuffer",
    "SACPolicy",
    "StandardScaler",
    "TanhDiagGaussian",
]
