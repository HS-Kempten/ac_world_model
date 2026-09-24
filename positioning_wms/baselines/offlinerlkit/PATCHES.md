# Patches to the vendored OfflineRL-Kit files

Upstream: https://github.com/yihaosun1124/OfflineRL-Kit at commit
`3962aa8709887695a136349a3a86ab7242740668` (2026-08-09, "update README"), MIT.

Fetched verbatim (`curl -sfL https://raw.githubusercontent.com/yihaosun1124/OfflineRL-Kit/3962aa8709887695a136349a3a86ab7242740668/<path>`):
`LICENSE`, `offlinerlkit/nets/{mlp,ensemble_linear}.py`,
`offlinerlkit/modules/{actor_module,critic_module,dist_module,dynamics_module}.py`,
`offlinerlkit/dynamics/{base_dynamics,ensemble_dynamics}.py`,
`offlinerlkit/policy/{base_policy,model_free/sac,model_free/cql,model_based/mopo,model_based/combo}.py`,
`offlinerlkit/buffer/buffer.py`, `offlinerlkit/utils/scaler.py`.

Not vendored: `policy_trainer/` (old gym 4-tuple evaluation and its own logger; replaced by
`train_mopo.py`, which reproduces `MBPolicyTrainer.train` with this repo's evaluation protocol),
`utils/logger.py` (tensorboard), `utils/termination_fns.py` (D4RL tasks only, raises otherwise;
the trainer passes its own `terminal_fn`), `utils/load_dataset.py` (d4rl), the other algorithms,
VAE/RNN nets, `EnsembleCritic`. The package `__init__.py` files are ours (upstream's import the
non-vendored modules).

Algorithmic code is untouched: `EnsembleDynamics.step/train/learn/validate/select_elites`,
`EnsembleDynamicsModel`, `EnsembleLinear`, `MOPOPolicy`, `SACPolicy`, `ActorProb`, `Critic`,
`TanhDiagGaussian`, `ReplayBuffer`, `StandardScaler`.

## Q1 relative imports (`offlinerlkit.` -> package-relative)

## Q2 `policy/model_based/mopo.py`: unused `import gym` removed (gym 0.x is not installed; the repo uses gymnasium)

## Q3 `dynamics/ensemble_dynamics.py`: the `Logger` import and type annotation removed

`train(data, logger, ...)` calls `logger.log`, `logger.logkv`, `logger.set_timestep`,
`logger.dumpkvs(exclude=...)` and `self.save(logger.model_dir)`; the trainer passes a small
duck-typed object (`train_mopo._DynamicsLog`) so the tensorboard logger is not needed.

## Q4 COMBO (19.09.2026): `policy/model_free/cql.py` and `policy/model_based/combo.py` added

Fetched verbatim from the same commit (`run_example/run_combo.py` is the reference the trainer
`train_combo.py` reproduces). Patches, the same two kinds as Q1/Q2: package-relative imports and
the `import gym` / `gym.spaces.Space` annotation of the `action_space` parameter removed (only
`.low[0]`, `.high[0]` and `.shape[0]` are read, which the gymnasium `Box` provides). Algorithmic
code untouched: `CQLPolicy.learn/calc_pi_values/calc_random_values`, `COMBOPolicy.rollout/learn`
(the `num_repeart_actions` kwarg spelling is upstream's).

## Diff against the pristine download

```diff
--- a/offlinerlkit/policy/model_free/sac.py	2026-09-16 14:55:19.093090163 +0200
+++ b/offlinerlkit/policy/model_free/sac.py	2026-09-16 14:56:02.373818199 +0200
@@ -4,7 +4,7 @@
 
 from copy import deepcopy
 from typing import Dict, Union, Tuple
-from offlinerlkit.policy import BasePolicy
+from ..base_policy import BasePolicy
 
 
 class SACPolicy(BasePolicy):
--- a/offlinerlkit/policy/model_based/mopo.py	2026-09-16 14:55:19.335094272 +0200
+++ b/offlinerlkit/policy/model_based/mopo.py	2026-09-16 14:56:02.376818249 +0200
@@ -1,13 +1,12 @@
 import numpy as np
 import torch
 import torch.nn as nn
-import gym
 
 from torch.nn import functional as F
 from typing import Dict, Union, Tuple
 from collections import defaultdict
-from offlinerlkit.policy import SACPolicy
-from offlinerlkit.dynamics import BaseDynamics
+from ..model_free.sac import SACPolicy
+from ...dynamics.base_dynamics import BaseDynamics
 
 
 class MOPOPolicy(SACPolicy):
--- a/offlinerlkit/modules/dynamics_module.py	2026-09-16 14:55:18.047072398 +0200
+++ b/offlinerlkit/modules/dynamics_module.py	2026-09-16 14:56:02.378818282 +0200
@@ -3,7 +3,7 @@
 import torch.nn as nn
 from torch.nn import functional as F
 from typing import Dict, List, Union, Tuple, Optional
-from offlinerlkit.nets import EnsembleLinear
+from ..nets.ensemble_linear import EnsembleLinear
 
 
 class Swish(nn.Module):
--- a/offlinerlkit/dynamics/ensemble_dynamics.py	2026-09-16 14:55:18.563081162 +0200
+++ b/offlinerlkit/dynamics/ensemble_dynamics.py	2026-09-16 14:56:02.381818332 +0200
@@ -4,9 +4,8 @@
 import torch.nn as nn
 
 from typing import Callable, List, Tuple, Dict, Optional
-from offlinerlkit.dynamics import BaseDynamics
-from offlinerlkit.utils.scaler import StandardScaler
-from offlinerlkit.utils.logger import Logger
+from .base_dynamics import BaseDynamics
+from ..utils.scaler import StandardScaler
 
 
 class EnsembleDynamics(BaseDynamics):
@@ -106,7 +105,7 @@
     def train(
         self,
         data: Dict,
-        logger: Logger,
+        logger,
         max_epochs: Optional[float] = None,
         max_epochs_since_update: int = 5,
         batch_size: int = 256,
```

## Diff of the COMBO files (Q4) against the pristine download

```diff
--- a/offlinerlkit/policy/model_free/cql.py
+++ b/offlinerlkit/policy/model_free/cql.py
@@ -1,11 +1,10 @@
 import numpy as np
 import torch
 import torch.nn as nn
-import gym
 
 from torch.nn import functional as F
 from typing import Dict, Union, Tuple
-from offlinerlkit.policy import SACPolicy
+from .sac import SACPolicy
 
 
 class CQLPolicy(SACPolicy):
@@ -21,7 +20,7 @@
         actor_optim: torch.optim.Optimizer,
         critic1_optim: torch.optim.Optimizer,
         critic2_optim: torch.optim.Optimizer,
-        action_space: gym.spaces.Space,
+        action_space,
         tau: float = 0.005,
         gamma: float  = 0.99,
         alpha: Union[float, Tuple[float, torch.Tensor, torch.optim.Optimizer]] = 0.2,
--- a/offlinerlkit/policy/model_based/combo.py
+++ b/offlinerlkit/policy/model_based/combo.py
@@ -1,13 +1,12 @@
 import numpy as np
 import torch
 import torch.nn as nn
-import gym
 
 from torch.nn import functional as F
 from typing import Dict, Union, Tuple
 from collections import defaultdict
-from offlinerlkit.policy import CQLPolicy
-from offlinerlkit.dynamics import BaseDynamics
+from ..model_free.cql import CQLPolicy
+from ...dynamics.base_dynamics import BaseDynamics
 
 
 class COMBOPolicy(CQLPolicy):
@@ -24,7 +23,7 @@
         actor_optim: torch.optim.Optimizer,
         critic1_optim: torch.optim.Optimizer,
         critic2_optim: torch.optim.Optimizer,
-        action_space: gym.spaces.Space,
+        action_space,
         tau: float = 0.005,
         gamma: float  = 0.99,
         alpha: Union[float, Tuple[float, torch.Tensor, torch.optim.Optimizer]] = 0.2,
```
