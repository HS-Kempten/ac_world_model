"""The three learned pieces of a world model, one per module.

``world_model.WorldModel`` composes them:

    observation --[embedding]--> z --[dynamics]--> z' --[reward]--> r

State-based envs use ``IdentityEmbedding`` and no reward head; image envs use a
learned embedding plus a ``LatentRewardPredictor``.
"""

from positioning_wms.models.dynamics import GRUDynamics, MLPDynamics
from positioning_wms.models.embeddings import (
    AEEmbedding,
    ConvDecoder,
    ConvEncoder,
    Embedding,
    IdentityEmbedding,
    KeypointEmbedding,
    PhaseStepContrastEmbedding,
    PhaseStepEmbedding,
    SpectralEmbedding,
)
from positioning_wms.models.reward import ImageRewardPredictor, LatentRewardPredictor

__all__ = [
    "AEEmbedding",
    "ConvDecoder",
    "ConvEncoder",
    "Embedding",
    "GRUDynamics",
    "IdentityEmbedding",
    "ImageRewardPredictor",
    "LatentRewardPredictor",
    "MLPDynamics",
    "KeypointEmbedding",
    "PhaseStepContrastEmbedding",
    "PhaseStepEmbedding",
    "SpectralEmbedding",
]
