"""TD-MPC2 (Hansen, Su, Wang; ICLR 2024), the official implementation vendored.

Source: https://github.com/nicklashansen/tdmpc2, commit e9f59321933cbc8e11a002b842adc7d4ffae8ff1
(2026-07-13), MIT license (LICENSE next to this file). Vendored: ``tdmpc2.py`` (agent: MPPI
planning, losses, update) and ``common/{world_model,layers,math,scale,init}.py`` plus the
MODEL_SIZE presets; every change is listed in PATCHES.md (imports, the CUDA hardcodes, and the
tensordict plumbing replaced by torch.func). The torchrl replay buffer is not vendored --
``positioning_wms/baselines/tdmpc2_buffer.py`` reproduces its sampling -- and the trainer around
the agent is ``train_tdmpc2.py`` at the repo root.
"""

from .common import MODEL_SIZE
from .tdmpc2 import TDMPC2

__all__ = ["MODEL_SIZE", "TDMPC2"]
