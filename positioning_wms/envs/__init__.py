# Import order is load-bearing. lighttunnel and cheetah must be imported before bolt: they
# pull in torch/torchvision (causalchamber's decoder, cheetah's differentiable tracking), and
# initialising torch/triton after sapien (bolt) is already loaded segfaults the interpreter.
#
# torch._dynamo (and with it triton) is imported explicitly for the same reason: `import torch`
# alone does not load it, the first torch.optim.Optimizer does -- i.e. every trainer, long after
# this package is imported. Importing it here costs ~2 s once and makes the trainers independent
# of the shell's GL settings.
import torch._dynamo  # noqa: F401  (load order, see above)

from positioning_wms.envs.light_tunnel import (
    LightTunnelFocusEnv,
    lattice_modulation,
)
from positioning_wms.envs.beam_alignment import CheetahEnv
from positioning_wms.envs.sphero import BoltEnv
from positioning_wms.envs.interferobot import InterferobotEnv
from positioning_wms.envs.lens_alignment import OptilandEnv

# Pure numpy, no backend of its own, so it goes last and constrains nothing.
from positioning_wms.envs.synthetic import SyntheticEnv

__all__ = [
    "BoltEnv",
    "CheetahEnv",
    "InterferobotEnv",
    "LightTunnelFocusEnv",
    "lattice_modulation",
    "OptilandEnv",
    "SyntheticEnv",
]
