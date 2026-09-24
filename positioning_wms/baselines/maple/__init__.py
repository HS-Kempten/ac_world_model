"""MAPLE (Chen et al., NeurIPS 2021) from polixir/OfflineRL, vendored.

Source: https://github.com/polixir/OfflineRL, commit ea1a446b210d3782e61e559b68306b15b349e9ef
(2024-11-26), Apache-2.0 (LICENSE next to this file) -- the PyTorch implementation the official
MAPLE repository (LAMDA-RL/MAPLE, TensorFlow) points to. The trainer is upstream's
``algo/modelbase/maple_new.py``, which builds on the OfflineRL-Kit ensemble already vendored in
``..offlinerlkit``. Every change is listed in PATCHES.md; the trainer around it (dataset,
evaluation protocol, outputs) is ``train_maple.py`` at the repo root.
"""

from . import loader
from .maple_new import AlgoTrainer, algo_init
from .model_GRU import GRU_Model
from .maple_actor import Maple_actor

__all__ = ["AlgoTrainer", "GRU_Model", "Maple_actor", "algo_init", "loader"]
