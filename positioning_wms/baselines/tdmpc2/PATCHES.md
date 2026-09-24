# Patches to the vendored TD-MPC2 files

Upstream: https://github.com/nicklashansen/tdmpc2 at commit
`e9f59321933cbc8e11a002b842adc7d4ffae8ff1` (2026-07-13, "fix q ensemble weight init"), MIT.

Fetched verbatim (`curl -sfL https://raw.githubusercontent.com/nicklashansen/tdmpc2/e9f59321933cbc8e11a002b842adc7d4ffae8ff1/<path>`):
`LICENSE`, `tdmpc2/tdmpc2.py`, `tdmpc2/common/{__init__,world_model,layers,math,scale,init}.py`.
Not vendored: `common/buffer.py` (torchrl; `positioning_wms/baselines/tdmpc2_buffer.py` reproduces
its slice sampling), `common/parser.py` and `envs/` (`train_tdmpc2.agent_cfg` derives the same
fields), `trainer/`, `common/logger.py`, `train.py`. `common/__init__.py` (MODEL_SIZE), `math.py`
and `init.py` are byte-identical to upstream. The `__init__.py` of this package is ours.

Untouched algorithmic code: `_plan`, `_estimate_value`, `_update`, `update_pi`, `_td_target`,
`math.py`, `init.py`, `RunningScale`, `save()`, the `torch.compile` branches (only when
`cfg.compile`), `cudagraph_mark_step_begin` (a no-op without CUDA graphs).

- **P1 imports**: `from common...` -> package-relative; the tensordict imports removed;
  `layers.py` imports `functional_call, stack_module_state` from `torch.func`.
- **P2 device**: the three hard-coded `cuda:0` (`tdmpc2.py` agent device and multitask
  discount, `scale.py` buffers) read `cfg.device`.
- **P3 optimizer**: `Adam(..., capturable=True)` only on CUDA -- torch 2.13 raises for
  capturable optimizers on CPU parameters (CPU is used for the smoke tests and unit tests).
- **P4a `layers.Ensemble`**: `tensordict.from_modules` replaced by
  `torch.func.stack_module_state` + `functional_call` under `torch.vmap(..., randomness="different")`;
  the stacked parameters live in an `nn.ParameterDict` (dots in names as `__`), the template
  module is unregistered (a registered meta-device module breaks `Module.to`) and gets its
  train/eval mode from the ensemble in `forward`. `param("2.weight")` replaces
  `params["2", "weight"]`. New `StackedBuffers` (target parameters as buffers with a leaf-wise
  `lerp_`, as `TensorDictParams.lerp_` did).
- **P4b/P5 `WorldModel`**: `init()` builds the target parameters as `StackedBuffers`; the
  `to()` and `train()` overrides are dropped (buffers move with `.to`; the target Qs are run
  with `training=False` on every call); `soft_update_target_Q` lerps the target buffers towards
  the live parameters; `Q()` dispatches `target` / `detach` through the one `Ensemble` with the
  respective parameter dict.
- **P6** `pi()` returns a plain dict instead of a `TensorDict` (callers only index it).
- **P7** `load()` no longer runs `api_model_conversion` (a converter for pre-2024 upstream
  checkpoints; only checkpoints written by this package are ever loaded). The function stays in
  `layers.py`, unused.

## Diff against the pristine download

```diff
--- a/tdmpc2/tdmpc2.py	2026-09-16 15:03:06.524405435 +0200
+++ b/tdmpc2/tdmpc2.py	2026-09-16 15:04:47.185867483 +0200
@@ -1,10 +1,9 @@
 import torch
 import torch.nn.functional as F
 
-from common import math
-from common.scale import RunningScale
-from common.world_model import WorldModel
-from common.layers import api_model_conversion
+from .common import math
+from .common.scale import RunningScale
+from .common.world_model import WorldModel
 
 
 class TDMPC2(torch.nn.Module):
@@ -17,7 +16,7 @@
 	def __init__(self, cfg):
 		super().__init__()
 		self.cfg = cfg
-		self.device = torch.device('cuda:0')
+		self.device = torch.device(cfg.device)  # PATCHES.md P2
 		self.model = WorldModel(cfg).to(self.device)
 		self.optim = torch.optim.Adam([
 			{'params': self.model._encoder.parameters(), 'lr': self.cfg.lr*self.cfg.enc_lr_scale},
@@ -27,13 +26,13 @@
 			{'params': self.model._Qs.parameters()},
 			{'params': self.model._task_emb.parameters() if self.cfg.multitask else []
 			 }
-		], lr=self.cfg.lr, capturable=True)
-		self.pi_optim = torch.optim.Adam(self.model._pi.parameters(), lr=self.cfg.lr, eps=1e-5, capturable=True)
+		], lr=self.cfg.lr, capturable=self.device.type == 'cuda')  # PATCHES.md P3
+		self.pi_optim = torch.optim.Adam(self.model._pi.parameters(), lr=self.cfg.lr, eps=1e-5, capturable=self.device.type == 'cuda')
 		self.model.eval()
 		self.scale = RunningScale(cfg)
 		self.cfg.iterations += 2*int(cfg.action_dim >= 20) # Heuristic for large action spaces
 		self.discount = torch.tensor(
-			[self._get_discount(ep_len) for ep_len in cfg.episode_lengths], device='cuda:0'
+			[self._get_discount(ep_len) for ep_len in cfg.episode_lengths], device=self.device
 		) if self.cfg.multitask else self._get_discount(cfg.episode_length)
 		print('Episode length:', cfg.episode_length)
 		print('Discount factor:', self.discount)
@@ -90,7 +89,6 @@
 		else:
 			state_dict = torch.load(fp, map_location=torch.get_default_device(), weights_only=False)
 		state_dict = state_dict["model"] if "model" in state_dict else state_dict
-		state_dict = api_model_conversion(self.model.state_dict(), state_dict)
 		self.model.load_state_dict(state_dict)
 		return
 
--- a/tdmpc2/common/world_model.py	2026-09-16 15:03:07.024412769 +0200
+++ b/tdmpc2/common/world_model.py	2026-09-16 15:04:47.184867469 +0200
@@ -1,11 +1,7 @@
-from copy import deepcopy
-
 import torch
 import torch.nn as nn
 
-from common import layers, math, init
-from tensordict import TensorDict
-from tensordict.nn import TensorDictParams
+from . import layers, math, init
 
 
 class WorldModel(nn.Module):
@@ -29,28 +25,17 @@
 		self._pi = layers.mlp(cfg.latent_dim + cfg.task_dim, 2*[cfg.mlp_dim], 2*cfg.action_dim)
 		self._Qs = layers.Ensemble([layers.mlp(cfg.latent_dim + cfg.action_dim + cfg.task_dim, 2*[cfg.mlp_dim], max(cfg.num_bins, 1), dropout=cfg.dropout).apply(init.weight_init) for _ in range(cfg.num_q)])
 		self.apply(init.weight_init)
-		init.zero_([self._reward[-1].weight, self._Qs.params["2", "weight"]])
+		init.zero_([self._reward[-1].weight, self._Qs.param("2.weight")])
 
 		self.register_buffer("log_std_min", torch.tensor(cfg.log_std_min))
 		self.register_buffer("log_std_dif", torch.tensor(cfg.log_std_max) - self.log_std_min)
 		self.init()
 
 	def init(self):
-		# Create params
-		self._detach_Qs_params = TensorDictParams(self._Qs.params.data, no_convert=True)
-		self._target_Qs_params = TensorDictParams(self._Qs.params.data.clone(), no_convert=True)
-
-		# Create modules
-		with self._detach_Qs_params.data.to("meta").to_module(self._Qs.module):
-			self._detach_Qs = deepcopy(self._Qs)
-			self._target_Qs = deepcopy(self._Qs)
-
-		# Assign params to modules
-		# We do this strange assignment to avoid having duplicated tensors in the state-dict -- working on a better API for this
-		delattr(self._detach_Qs, "params")
-		self._detach_Qs.__dict__["params"] = self._detach_Qs_params
-		delattr(self._target_Qs, "params")
-		self._target_Qs.__dict__["params"] = self._target_Qs_params
+		# Target Q-network parameters: a buffer copy of the live stacked parameters (PATCHES.md P5;
+		# the detached view of the live parameters is taken on the fly in Q())
+		self._target_Qs_params = layers.StackedBuffers(
+			{k: v.detach().clone() for k, v in self._Qs.params.items()})
 
 	def __repr__(self):
 		repr = 'TD-MPC2 World Model\n'
@@ -66,24 +51,11 @@
 	def total_params(self):
 		return sum(p.numel() for p in self.parameters() if p.requires_grad)
 
-	def to(self, *args, **kwargs):
-		super().to(*args, **kwargs)
-		self.init()
-		return self
-
-	def train(self, mode=True):
-		"""
-		Overriding `train` method to keep target Q-networks in eval mode.
-		"""
-		super().train(mode)
-		self._target_Qs.train(False)
-		return self
-
 	def soft_update_target_Q(self):
 		"""
 		Soft-update target Q-networks using Polyak averaging.
 		"""
-		self._target_Qs_params.lerp_(self._detach_Qs_params, self.cfg.tau)
+		self._target_Qs_params.lerp_(self._Qs.params, self.cfg.tau)
 
 	def task_emb(self, x, task):
 		"""
@@ -174,13 +146,13 @@
 		mean, action, log_prob = math.squash(mean, action, log_prob)
 
 		entropy_scale = scaled_log_prob / (log_prob + 1e-8)
-		info = TensorDict({
+		info = {  # PATCHES.md P6: plain dict instead of TensorDict
 			"mean": mean,
 			"log_std": log_std,
 			"action_prob": 1.,
 			"entropy": -log_prob,
 			"scaled_entropy": -log_prob * entropy_scale,
-		})
+		}
 		return action, info
 
 	def Q(self, z, a, task, return_type='min', target=False, detach=False):
@@ -198,13 +170,12 @@
 			z = self.task_emb(z, task)
 
 		z = torch.cat([z, a], dim=-1)
-		if target:
-			qnet = self._target_Qs
+		if target:  # target parameters, always in eval mode (PATCHES.md P5)
+			out = self._Qs(z, params=self._target_Qs_params.as_dict(), training=False)
 		elif detach:
-			qnet = self._detach_Qs
+			out = self._Qs(z, params={k: p.detach() for k, p in self._Qs.params.items()})
 		else:
-			qnet = self._Qs
-		out = qnet(z)
+			out = self._Qs(z)
 
 		if return_type == 'all':
 			return out
--- a/tdmpc2/common/layers.py	2026-09-16 15:03:07.450419016 +0200
+++ b/tdmpc2/common/layers.py	2026-09-16 15:04:47.183867454 +0200
@@ -1,38 +1,76 @@
 import torch
 import torch.nn as nn
 import torch.nn.functional as F
-from tensordict import from_modules
+from torch.func import functional_call, stack_module_state
 from copy import deepcopy
 
 
 class Ensemble(nn.Module):
 	"""
 	Vectorized ensemble of modules.
+	PATCHES.md P4a: tensordict.from_modules replaced by torch.func (stack_module_state +
+	functional_call under vmap); the member semantics are unchanged.
 	"""
 
 	def __init__(self, modules, **kwargs):
 		super().__init__()
-		# combine_state_for_ensemble causes graph breaks
-		self.params = from_modules(*modules, as_module=True)
-		with self.params[0].data.to("meta").to_module(modules[0]):
-			self.module = deepcopy(modules[0])
+		params, buffers = stack_module_state(modules)
+		assert not buffers, "Ensemble expects buffer-free members"
+		self.params = nn.ParameterDict({_flat(k): nn.Parameter(v) for k, v in params.items()})
+		# architecture-only template on the meta device; deliberately NOT registered as a
+		# submodule (a registered meta-device module breaks Module.to) and hence invisible to
+		# parameters(), apply() and train()/eval() -- forward() sets its mode explicitly
+		object.__setattr__(self, "module", deepcopy(modules[0]).to("meta"))
 		self._repr = str(modules[0])
 		self._n = len(modules)
 
 	def __len__(self):
 		return self._n
 
+	def param(self, name):
+		"""Stacked tensor of one member parameter, e.g. ``param("2.weight")``."""
+		return self.params[_flat(name)]
+
 	def _call(self, params, *args, **kwargs):
-		with params.to_module(self.module):
-			return self.module(*args, **kwargs)
+		return functional_call(self.module, params, args, kwargs)
 
-	def forward(self, *args, **kwargs):
-		return torch.vmap(self._call, (0, None), randomness="different")(self.params, *args, **kwargs)
+	def forward(self, *args, params=None, training=None, **kwargs):
+		params = {_unflat(k): v for k, v in (self.params if params is None else params).items()}
+		self.module.train(self.training if training is None else training)
+		return torch.vmap(self._call, (0, None), randomness="different")(params, *args, **kwargs)
 
 	def __repr__(self):
 		return f'Vectorized {len(self)}x ' + self._repr
 
 
+def _flat(name):
+	return name.replace(".", "__")  # ParameterDict / register_buffer forbid dots in names
+
+
+def _unflat(name):
+	return name.replace("__", ".")
+
+
+class StackedBuffers(nn.Module):
+	"""
+	A copy of an Ensemble's stacked parameters kept as buffers: the target Q-functions, saved
+	with the model and never optimized (PATCHES.md P5, replaces TensorDictParams).
+	"""
+
+	def __init__(self, tensors):
+		super().__init__()
+		for k, v in tensors.items():
+			setattr(self, k, nn.Buffer(v))
+
+	def as_dict(self):
+		return dict(self.named_buffers())
+
+	@torch.no_grad()
+	def lerp_(self, live, tau):
+		keys = list(self._buffers)
+		torch._foreach_lerp_([self._buffers[k] for k in keys], [live[k].detach() for k in keys], tau)
+
+
 class ShiftAug(nn.Module):
 	"""
 	Random shift image augmentation.
--- a/tdmpc2/common/scale.py	2026-09-16 15:03:08.129428973 +0200
+++ b/tdmpc2/common/scale.py	2026-09-16 15:04:47.185867483 +0200
@@ -8,8 +8,8 @@
 	def __init__(self, cfg):
 		super().__init__()
 		self.cfg = cfg
-		self.value = Buffer(torch.ones(1, dtype=torch.float32, device=torch.device('cuda:0')))
-		self._percentiles = Buffer(torch.tensor([5, 95], dtype=torch.float32, device=torch.device('cuda:0')))
+		self.value = Buffer(torch.ones(1, dtype=torch.float32, device=torch.device(cfg.device)))  # PATCHES.md P2
+		self._percentiles = Buffer(torch.tensor([5, 95], dtype=torch.float32, device=torch.device(cfg.device)))
 
 	def state_dict(self):
 		return dict(value=self.value, percentiles=self._percentiles)
```
