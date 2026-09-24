# Patches to the vendored polixir/OfflineRL files (MAPLE)

Upstream: https://github.com/polixir/OfflineRL at commit
`ea1a446b210d3782e61e559b68306b15b349e9ef` (2024-11-26), Apache-2.0 (`LICENSE`, verbatim).
MAPLE: Chen et al., "Offline Model-based Adaptable Policy Learning", NeurIPS 2021; the official
repository (LAMDA-RL/MAPLE, TensorFlow) points to this PyTorch implementation.

Fetched (`curl -sfL https://raw.githubusercontent.com/polixir/OfflineRL/ea1a446b210d3782e61e559b68306b15b349e9ef/<path>`),
upstream path -> file here:

| upstream | here | state |
|---|---|---|
| `offlinerl/algo/modelbase/maple_new.py` | `maple_new.py` | patched (M1, M2, M4) |
| `offlinerl/utils/net/model_GRU.py` | `model_GRU.py` | import only (M1) |
| `offlinerl/utils/net/maple_actor.py` | `maple_actor.py` | import only (M1) |
| `offlinerl/utils/net/model/maple_critic.py` | `maple_critic.py` | import only (M1) |
| `offlinerl/utils/net/common.py` | `common.py` | excerpt: `miniblock` only, verbatim |
| `offlinerl/utils/replay_pool.py` | `replay_pool.py` | verbatim |
| `offlinerl/utils/flexible_replay_pool.py` | `flexible_replay_pool.py` | M5 |
| `offlinerl/utils/simple_replay_pool.py` | `simple_replay_pool.py` | M1 (gymnasium spaces) |
| `offlinerl/utils/loader.py` | `loader.py` | excerpt + M3 |
| `offlinerl/outside_utils/dynamics/ensemble_dynamics.py` | `ensemble_dynamics.py` | import only (M1) |

Not vendored: `algo/base.py` (BaseAlgo: aim logger, model saving; the one method MAPLE calls,
`_sync_weight`, is copied verbatim into `AlgoTrainer`), `algo/modelbase/maple.py` (the older
variant on polixir's own `EnsembleTransition`), the NeoRL/D4RL data readers, the env and
termination-function registries, `outside_utils/{nets,modules,buffer}` and
`outside_utils/utils/scaler.py`: polixir's `outside_utils` are a port of OfflineRL-Kit, and the
pieces MAPLE uses -- `EnsembleDynamicsModel`, `BaseDynamics`, `StandardScaler` -- are taken from
the copy vendored in `../offlinerlkit` (commit 3962aa8). Checked against polixir's port: the
ensemble model differs by one `isinstance(np.ndarray)` guard before the same `torch.as_tensor`
call; the scaler by tensor input support and a filename suffix, neither of which MAPLE reaches
(`normalize_obs=False`, inputs are numpy, the trainer saves with `dynamics.save`).

Algorithmic code untouched: `algo_init` (networks, sizes, optimizers, alpha),
`AlgoTrainer.get_train_policy_batch / get_meta_action / train_transition / dynamics_learn /
validate / rollout_model / train_policy`, `EnsembleDynamics.step` (polixir's variant with
`transition_scaler` / `transition_clip` / `data_range`), `GRU_Model`, `Maple_actor`,
`Maple_critic`, `SimpleReplayTrajPool`, `loader.restore_pool_d4rl` and
`loader.reset_hidden_state` (identical to upstream up to the removal of commented-out lines).

## M1 imports

Package-relative imports; `gym.spaces` -> `gymnasium.spaces` in `simple_replay_pool.py` (the
repo's envs are gymnasium; only `isinstance(..., Dict)` is read) and its unused `import pdb`
dropped; the OfflineRL-Kit pieces from `..offlinerlkit`; loguru, ray and the offlinerl
env/data/logging helpers removed from `maple_new.py`.

## M2 `algo_init`: spaces and termination function from the caller

Upstream looks the task's shapes, spaces and termination function up by its D4RL/NeoRL name
and seeds the process. Here `args["obs_space"]`, `args["action_space"]` and
`args["terminal_fn"]` come from the trainer (`train_maple.maple_args`: the env's spaces and
`train_mopo.never_terminates`), and the trainer seeds `np.random` / `torch` itself.

## M3 `loader.data_loader_utils`: this repo's dataset instead of a task name

Upstream's `restore_pool_d4rl(pool, name, ...)` and `reset_hidden_state(pool, name, ...)` both
call `data_loader_utils(name)`, which reads a D4RL or NeoRL task. Both functions are kept
verbatim; `data_loader_utils` is replaced by ours, which takes the D4RL-layout dict of
`positioning_wms.data.OfflineDataset` (passed as `args["data_name"]`) and returns the same
`(data, traj_lens, traj_num, max_traj_len)` with upstream's flags (`last_actions` zero at a
trajectory start, `first_step`, `end_step`, `valid`) and its terminal rule (a terminal row's
`next_observation` becomes its `observation`). Trajectory boundaries come from the stored
`timeouts | terminals` instead of upstream's reconstruction from
`observations[i] != next_observations[i-1]`; `max_traj_len` is the maximum over all
trajectories. Kept from upstream: the last row of the dataset never gets `end_step`, so if the
final trajectory's length is not a multiple of `horizon` its last segment is not counted
(episodes of 10 or 20 steps with horizon 10 never hit this).

## M4 `AlgoTrainer`: no BaseAlgo, `train()` split for the caller's evaluation

- `class AlgoTrainer(BaseAlgo)` -> `class AlgoTrainer`, with `_sync_weight` copied from BaseAlgo.
- `set_data_buffer` dropped: its OfflineRL-Kit-port `ReplayBuffer` only fed `train_transition`
  (which now gets the arrays directly) and the observation statistics of `normalize_obs=True`, a
  mode upstream's config marks "should set to False"; `set_ensemble_dynamics` asserts it is off.
- `train(train_buffer, val_buffer, callback_fn)` -> `prepare(train_buffer)` (data ranges,
  ensemble, pools with their initial hidden states) and `train_epoch(i)` (one outer iteration:
  rollout, `in_train_epoch` policy steps, hidden states recomputed every 4th iteration). Cut:
  the dynamics-model cache on disk (`dynamics_path`, `index_path`), the per-iteration evaluation
  on the real env (`eval_policy`, `test_on_real_env`, `test_one_trail`,
  `eval_one_trajectory`; `train_maple.MapleAdapter` is `test_one_trail`'s stepping, evaluated by
  this repo's protocol) and `log_res`. `train_epoch` returns the losses averaged over the inner
  steps and the uncertainty statistics undivided (upstream divides them by `in_train_epoch` too,
  in its log only), plus the rollout's mean raw reward and alpha.
- `train_transition`: `self.log_res(...)` -> appended to `self.dynamics_log`.
- `rollout_model`: the two `print`s per rollout step -> the mean raw reward kept in
  `self.rollout_reward_mean`.
- The commented-out helpers of the older MAPLE variant at the end of the class are dropped.

## M5 `flexible_replay_pool.py`: `raise` instead of `pdb.set_trace()`

In `add_samples`' exception handler (a detached run would stop at a debugger prompt). MAPLE
never calls `add_samples` (the pools are written field by field).

## M6 change notices at the top of every modified file

Apache-2.0 section 4(b) asks that modified files carry a prominent notice that they were changed.
Every file listed above as patched, import-only or excerpt starts with a `# MODIFIED FILE.` comment
naming the upstream path, the commit, the licence and what was changed. `replay_pool.py` is
verbatim and has none. The diff below omits these comment lines, so its line numbers are
upstream's.

## Diff against the pristine download (all files but the excerpts `loader.py`, `common.py`)

```diff
--- a/maple_new.py
+++ b/maple_new.py
@@ -1,59 +1,28 @@
 import torch
 import numpy as np
 from copy import deepcopy
-from loguru import logger
-import ray
-import os
-
-from offlinerl.utils.env import get_env
-from offlinerl.algo.base import BaseAlgo
-from collections import OrderedDict
-from offlinerl.utils.data import Batch
-from offlinerl.utils.net.common import MLP, Net
-from offlinerl.utils.net.tanhpolicy import TanhGaussianPolicy
-from offlinerl.utils.exp import setup_seed
-import offlinerl.utils.loader as loader
-from offlinerl.utils.net.terminal_check import get_termination_fn
-from offlinerl.utils.env import get_env_obs_act_spaces
-from offlinerl.utils.io import create_dir
-
-from offlinerl.utils.data import ModelBuffer
-# from offlinerl.utils.net.model.ensemble import EnsembleTransition
-from offlinerl.utils.net.model_GRU import GRU_Model
-from offlinerl.utils.net.maple_actor import Maple_actor
-from offlinerl.utils.net.model.maple_critic import Maple_critic
-from offlinerl.utils.simple_replay_pool import SimpleReplayTrajPool
-from offlinerl.utils import loader
-
-from offlinerl.outside_utils.nets import MLP
-from offlinerl.outside_utils.modules import ActorProb, Critic, TanhDiagGaussian, EnsembleDynamicsModel
-from offlinerl.outside_utils.dynamics import EnsembleDynamics
-from offlinerl.outside_utils.utils.scaler import StandardScaler
-from offlinerl.outside_utils.utils.termination_fns import obs_unnormalization
-from offlinerl.outside_utils.buffer import ReplayBuffer
 
+# PATCH M1: package-relative imports of the vendored pieces; the OfflineRL-Kit ensemble model and
+# scaler are the copies already vendored in ..offlinerlkit (polixir's outside_utils are a port of
+# them). Dropped: loguru, ray, the offlinerl env/data/logging helpers and BaseAlgo.
+from . import loader
+from .model_GRU import GRU_Model
+from .maple_actor import Maple_actor
+from .maple_critic import Maple_critic
+from .simple_replay_pool import SimpleReplayTrajPool
+from .ensemble_dynamics import EnsembleDynamics
+from ..offlinerlkit.modules.dynamics_module import EnsembleDynamicsModel
+from ..offlinerlkit.utils.scaler import StandardScaler
 
-def algo_init(args):
-    logger.info('Run algo_init function')
-
-    setup_seed(args['seed'])
-
-    if args["obs_shape"] and args["action_shape"]:
-        obs_shape, action_shape = args["obs_shape"], args["action_shape"]
-    elif "task" in args.keys():
-        from offlinerl.utils.env import get_env_shape
-        obs_shape, action_shape = get_env_shape(args['task'])
-    else:
-        raise NotImplementedError
 
-    obs_space, action_space = get_env_obs_act_spaces(args['task'])
-    obs_shape, action_shape = (obs_shape,), (action_shape,)
+def algo_init(args):
+    # PATCH M2: spaces and termination function from the caller's env (args["obs_space"],
+    # args["action_space"], args["terminal_fn"]) instead of a task-name lookup; the caller seeds.
+    obs_space, action_space = args["obs_space"], args["action_space"]
+    obs_shape, action_shape = tuple(obs_space.shape), tuple(action_space.shape)
     args["obs_shape"], args["action_shape"] = obs_shape, action_shape
-    obs_dim = np.prod(obs_shape)
-    action_dim = np.prod(action_shape)
-
-    if 'data_name' not in args:
-        args['data_name'] = args['task'][5:]
+    obs_dim = int(np.prod(obs_shape))
+    action_dim = int(np.prod(action_shape))
 
     # create dynamics
     dynamics_model = EnsembleDynamicsModel(
@@ -88,7 +57,7 @@
         alpha_optim = None
 
     critic_optim = torch.optim.Adam([*value_gru.parameters(),*q1.parameters(), *q2.parameters()], lr=args['critic_lr'])
-    _termination_fn = get_termination_fn(task=args['task'])
+    _termination_fn = args["terminal_fn"]  # PATCH M2
 
     return {
         "task_info" : {"obs_shape" : obs_shape, "action_shape" : action_shape, "action_dim": action_dim,
@@ -101,9 +70,8 @@
     }
 
 
-class AlgoTrainer(BaseAlgo):
+class AlgoTrainer:  # PATCH M4: BaseAlgo (aim logger, model saving) dropped
     def __init__(self, algo_init, args):
-        super(AlgoTrainer, self).__init__(args)
         self.args = args
 
         self.obs_shape = algo_init['task_info']['obs_shape']
@@ -151,33 +119,10 @@
         # for rambo
         self.dynamics_update_freq = 0 if "dynamics_update_freq" not in self.args else self.args["dynamics_update_freq"]
 
-    def set_data_buffer(self, buffer):
-        real_buffer = ReplayBuffer(buffer_size=len(buffer["obs"]),
-                                   obs_shape=self.args['obs_shape'],
-                                   obs_dtype=np.float32,
-                                   action_dim=self.action_dim,
-                                   action_dtype=np.float32,
-                                   device=self.args['device']
-                                   )
-        real_buffer.load_dataset(buffer)
-        # self.obs_max = np.concatenate([real_buffer.observations, real_buffer.next_observations], axis=0).max(axis=0)
-        # self.obs_min = np.concatenate([real_buffer.observations, real_buffer.next_observations], axis=0).min(axis=0)
-        # self.rew_max = np.concatenate([real_buffer.rewards, real_buffer.rewards], axis=0).max(axis=0)
-        # self.rew_min = np.concatenate([real_buffer.rewards, real_buffer.rewards], axis=0).min(axis=0)
-
-        obs_mean, obs_std = real_buffer.normalize_obs(inplace=self.args['normalize_obs'])
-        # fake_buffer = ReplayBuffer(buffer_size=int(self.fake_buffer_size), 
-        #                            obs_shape=self.args['obs_shape'],
-        #                            obs_dtype=np.float32,
-        #                            action_dim=self.action_dim,
-        #                            action_dtype=np.float32,
-        #                            device=self.args['device']
-        #                            )
-        return real_buffer, obs_mean, obs_std
-
-    def set_ensemble_dynamics(self, obs_mean, obs_std):
-        termination_fn = obs_unnormalization(self._terminal_fn, obs_mean, obs_std) if self.args["normalize_obs"] else self._terminal_fn
-        policy_scaler = StandardScaler(mu=obs_mean, std=obs_std)
+    def set_ensemble_dynamics(self):
+        # PATCH M4: normalize_obs=False only (upstream's config default), so no observation scaler
+        assert not self.args["normalize_obs"]
+        termination_fn = self._terminal_fn
         dynamics = EnsembleDynamics(self.dynamics_model,
                                     self.dynamics_optim,
                                     self.dynamics_scaler,
@@ -186,54 +131,33 @@
                                     uncertainty_mode=self.uncertainty_mode,
                                     data_range=(self.obs_min, self.obs_max, self.rew_min, self.rew_max),
                                     )
-        return termination_fn, dynamics, policy_scaler
+        return termination_fn, dynamics
 
-    def train(self, train_buffer, val_buffer, callback_fn):
-        total_buffer = train_buffer
-        if val_buffer is not None:
-            for k, v in train_buffer.items():
-                total_buffer[k] = np.concatenate([total_buffer[k], val_buffer[k]], axis=0)
-
-        self.obs_max = train_buffer['obs'].max(axis=0)
-        self.obs_min = train_buffer['obs'].min(axis=0)
+    def _sync_weight(self, net_target, net, soft_target_tau = 5e-3):
+        # PATCH M4: from upstream's BaseAlgo, verbatim
+        for o, n in zip(net_target.parameters(), net.parameters()):
+            o.data.copy_(o.data * (1.0 - soft_target_tau) + n.data * soft_target_tau)
+
+    def prepare(self, train_buffer):
+        """PATCH M4: the first half of upstream's ``train`` -- data ranges, the ensemble trained
+        once, the trajectory pools with their initial hidden states. ``train_buffer`` is the dict
+        of ``loader.data_loader_utils`` (keys observations, actions, next_observations, rewards
+        (N, 1)); upstream reads the same arrays from its Batch (obs, rew) and its ReplayBuffer."""
+        self.obs_max = train_buffer['observations'].max(axis=0)
+        self.obs_min = train_buffer['observations'].min(axis=0)
         expert_range = self.obs_max - self.obs_min
         soft_expanding = expert_range * 0.05
         self.obs_max += soft_expanding
         self.obs_min -= soft_expanding
-        # self.obs_max = np.maximum(self.obs_max, 100)
-        # self.obs_min = np.minimum(self.obs_min, -100)
 
-        self.rew_max = train_buffer['rew'].max()
-        self.rew_min = train_buffer['rew'].min() - self.args['penalty_clip'] * self.args['penalty_coef']
+        self.rew_max = train_buffer['rewards'].max()
+        self.rew_min = train_buffer['rewards'].min() - self.args['penalty_clip'] * self.args['penalty_coef']
 
-        self.real_buffer, obs_mean, obs_std = self.set_data_buffer(total_buffer)
-        self.termination_fn, self.dynamics, self.policy_scaler = self.set_ensemble_dynamics(obs_mean, obs_std)
+        self.termination_fn, self.dynamics = self.set_ensemble_dynamics()
+        self.dynamics_log = []
+        self.train_transition(train_buffer)
 
-        if self.args['dynamics_path'] is not None:
-            if os.path.exists(self.args['dynamics_path']):
-                load_path = self.args['dynamics_path']
-            else:
-                common_dynamcis_dir = os.path.join(self.index_path, "dynamics_model")
-                load_path = os.path.join(common_dynamcis_dir, self.args['dynamics_path'])
-                print(f"load_path: {load_path}")
-            self.dynamics.model = torch.load(os.path.join(load_path, "dynamics_model.pt"), map_location='cpu').to(self.device)
-            self.dynamics.model.device = torch.device(self.device)
-            self.dynamics.scaler.load_scaler(load_path, surfix="dynamics_")
-        else:
-            self.train_transition(self.real_buffer.sample_all())
-            # create common directory for dynamics model
-            common_dynamcis_dir = os.path.join(self.index_path, "dynamics_model")
-            create_dir(common_dynamcis_dir)
-            # create specific directory for saving dynamics model
-            run_id = self.exp_run.name.split( )[-1]
-            dynamic_save_dir = os.path.join(common_dynamcis_dir, run_id)
-            if not os.path.exists(dynamic_save_dir):
-                os.makedirs(dynamic_save_dir)
-            # save dynamics model
-            torch.save(self.dynamics.model, os.path.join(dynamic_save_dir, "dynamics_model.pt"))
-            self.dynamics.scaler.save_scaler(dynamic_save_dir, surfix="dynamics_")
-
-        env_pool_size = int((train_buffer.shape[0]/self.args['horizon']) * 1.2)
+        env_pool_size = int((train_buffer['observations'].shape[0]/self.args['horizon']) * 1.2)
         self.env_pool = SimpleReplayTrajPool(self.obs_space, self.action_space, self.args['horizon'],\
                                              self.args['lstm_hidden_unit'], env_pool_size)
         self.model_pool = SimpleReplayTrajPool(self.obs_space, self.action_space, self.args['horizon'],\
@@ -243,47 +167,38 @@
                                  maxlen=self.args['horizon'],policy_hook=self.policy_gru,\
                                  value_hook=self.value_gru, device=self.device)
         torch.cuda.empty_cache()
-        # self.obs_max = train_buffer['obs'].max(axis=0)
-        # self.obs_min = train_buffer['obs'].min(axis=0)
-        # expert_range = self.obs_max - self.obs_min
-        # soft_expanding = expert_range * 0.05
-        # self.obs_max += soft_expanding
-        # self.obs_min -= soft_expanding
-        # # self.obs_max = np.maximum(self.obs_max, 100)
-        # # self.obs_min = np.minimum(self.obs_min, -100)
-
-        # self.rew_max = train_buffer['rew'].max()
-        # self.rew_min = train_buffer['rew'].min() - self.args['penalty_clip'] * self.args['lam']
-
-        for i in range(self.args['out_train_epoch']):
-            uncertainty_mean, uncertainty_max = self.rollout_model(self.args['rollout_batch_size'])
-            torch.cuda.empty_cache()
-
-            train_loss = {}
-            train_loss['policy_loss'] = 0
-            train_loss['q_loss'] = 0
-            train_loss['uncertainty_mean'] = uncertainty_mean
-            train_loss['uncertainty_max'] = uncertainty_max
-            for j in range(self.args['in_train_epoch']):
-                batch = self.get_train_policy_batch(self.args['train_batch_size'])
-                in_res = self.train_policy(batch)
-                for key in in_res:
-                    train_loss[key] = train_loss[key] + in_res[key]
-            for k in train_loss:
-                train_loss[k] = train_loss[k]/self.args['in_train_epoch']
-            
-            # evaluate in mujoco
-            eval_loss = self.eval_policy()
-            if i % 100 == 0 or i == self.args['out_train_epoch'] - 1:
-                self.eval_one_trajectory()
-            train_loss.update(eval_loss)
-            torch.cuda.empty_cache()
-            self.log_res(i, train_loss)
-            if i%4 == 0:
-                loader.reset_hidden_state(self.env_pool, self.args['data_name'],\
-                                 maxlen=self.args['horizon'],policy_hook=self.policy_gru,\
-                                 value_hook=self.value_gru, device=self.device)
-            torch.cuda.empty_cache()
+
+    def train_epoch(self, i):
+        """PATCH M4: one iteration of upstream's outer loop (``out_train_epoch``): a model rollout,
+        ``in_train_epoch`` policy/critic steps, the hidden states of the real data recomputed every
+        4th iteration. Upstream's per-iteration evaluation on the real env and its logger are cut
+        (the caller evaluates on its own protocol); the uncertainty statistics are returned
+        undivided (upstream divides them by in_train_epoch along with the losses, logging only)."""
+        uncertainty_mean, uncertainty_max = self.rollout_model(self.args['rollout_batch_size'])
+        torch.cuda.empty_cache()
+
+        train_loss = {}
+        train_loss['policy_loss'] = 0
+        train_loss['q_loss'] = 0
+        for j in range(self.args['in_train_epoch']):
+            batch = self.get_train_policy_batch(self.args['train_batch_size'])
+            in_res = self.train_policy(batch)
+            for key in in_res:
+                train_loss[key] = train_loss[key] + in_res[key]
+        for k in train_loss:
+            train_loss[k] = train_loss[k]/self.args['in_train_epoch']
+        train_loss['uncertainty_mean'] = uncertainty_mean
+        train_loss['uncertainty_max'] = uncertainty_max
+        train_loss['rollout_reward_mean'] = self.rollout_reward_mean
+        train_loss['alpha'] = float(self._alpha)
+
+        torch.cuda.empty_cache()
+        if i%4 == 0:
+            loader.reset_hidden_state(self.env_pool, self.args['data_name'],\
+                             maxlen=self.args['horizon'],policy_hook=self.policy_gru,\
+                             value_hook=self.value_gru, device=self.device)
+        torch.cuda.empty_cache()
+        return train_loss
 
     def get_train_policy_batch(self, batch_size = None):
         batch_size = batch_size or self.args['train_batch_size']
@@ -373,7 +288,7 @@
             print(f"epoch: {epoch}, val loss: {new_val_losses}")
 
             val_loss = (np.sort(new_val_losses)[:self.dynamics.model.num_elites]).mean().item()
-            self.log_res(epoch, {"loss/dynamics_train_loss": train_loss, "loss/dynamics_val_loss": val_loss})
+            self.dynamics_log.append({"epoch": epoch, "loss/dynamics_train_loss": train_loss, "loss/dynamics_val_loss": val_loss})  # PATCH M4
 
             # shuffle data for each base learner
             data_idxes = shuffle_rows(data_idxes)
@@ -461,6 +376,7 @@
 
         uncertainty_list = []
         uncertainty_max = []
+        raw_rewards = []  # PATCH M4
 
         current_nonterm = np.ones((len(obs)), dtype=bool)
         samples = None
@@ -478,8 +394,7 @@
                 uncertainty_list.append(info["penalty"].mean().item())
                 uncertainty_max.append(info["penalty"].max().item())
                 nonterm_mask = ~term.squeeze(-1)
-                print('average reward:', info["raw_reward"].mean().item())
-                print('average uncertainty:', info["penalty"].mean().item())
+                raw_rewards.append(info["raw_reward"].mean().item())  # PATCH M4: was two prints per step
 
                 #nonterm_mask: 1-not done, 0-done
                 samples = {'observations': obs, 'actions': act, 'next_observations': next_obs,
@@ -499,6 +414,7 @@
             self.model_pool._pointer += num_samples
             self.model_pool._pointer %= self.model_pool._max_size
             self.model_pool._size = min(self.model_pool._max_size, self.model_pool._size + num_samples)
+        self.rollout_reward_mean = float(np.mean(raw_rewards))  # PATCH M4
         return np.mean(uncertainty_list), np.max(uncertainty_max)
 
 
@@ -576,126 +492,3 @@
         res['policy_loss'] = policy_loss.cpu().detach().numpy()
         res['q_loss'] = q_loss.cpu().detach().numpy()
         return res
-
-    # def _select_best_indexes(self, metrics, n):
-    #     pairs = [(metric, index) for metric, index in zip(metrics, range(len(metrics)))]
-    #     pairs = sorted(pairs, key=lambda x: x[0])
-    #     selected_indexes = [pairs[i][1] for i in range(n)]
-    #     return selected_indexes
-
-    # def _train_transition(self, transition, data, optim):
-    #     data.to_torch(device=self.device)
-    #     ''' calculation in MOPO '''
-    #     dist = transition(torch.cat([data['obs'], data['act']], dim=-1))
-    #     loss = - dist.log_prob(torch.cat([data['obs_next'], data['rew']], dim=-1))
-    #     loss = loss.sum()
-    #     ''' calculation when not deterministic TODO: figure out the difference A: they are the same when Gaussian''' 
-    #     loss += 0.01 * (2. * transition.max_logstd).sum() - 0.01 * (2. * transition.min_logstd).sum()
-
-    #     optim.zero_grad()
-    #     loss.backward()
-    #     optim.step()
-
-    # def _eval_transition(self, transition, valdata, inc_var_loss=True):
-    #     with torch.no_grad():
-    #         valdata.to_torch(device=self.device)
-    #         dist = transition(torch.cat([valdata['obs'], valdata['act']], dim=-1))
-    #         if inc_var_loss:
-    #             mse_losses = ((dist.mean - torch.cat([valdata['obs_next'], valdata['rew']], dim=-1)) ** 2 / (dist.variance + 1e-8)).mean(dim=(1, 2))
-    #             logvar = 2 * transition.max_logstd - torch.nn.functional.softplus(2 * transition.max_logstd - torch.log(dist.variance))
-    #             logvar = 2 * transition.min_logstd + torch.nn.functional.softplus(logvar - 2 * transition.min_logstd)
-    #             var_losses = logvar.mean(dim=(1, 2))
-    #             loss = mse_losses + var_losses
-    #         else:
-    #             loss = ((dist.mean - torch.cat([valdata['obs_next'], valdata['rew']], dim=-1)) ** 2).mean(dim=(1, 2))
-    #         return loss
-
-    def eval_policy(self):
-        env = get_env(self.args['task'])
-        eval_res = OrderedDict()
-        res = self.test_on_real_env(self.args['number_runs_eval'], env)
-        return res
-
-    def test_on_real_env(self, number_runs, env):
-        results = ([self.test_one_trail(env) for _ in range(number_runs)])
-        rewards = [result[0] for result in results]
-        episode_lengths = [result[1] for result in results]
-
-        rew_mean = np.mean(rewards)
-        len_mean = np.mean(episode_lengths)
-
-        res = OrderedDict()
-        res["Reward_Mean_Env"] = rew_mean
-        try:
-            res["Score"] = env.get_normalized_score(rew_mean)
-        except AttributeError:
-            pass
-        res["Length_Mean_Env"] = len_mean
-
-        return res
-
-    def test_one_trail(self, env):
-        env = deepcopy(env)
-        with torch.no_grad():
-            state, done = env.reset(), False
-            if isinstance(state, tuple):
-                # neorl2 reset returns a tuple
-                state = state[0]
-            lst_action = torch.zeros((1,1,self.action_dim)).to(self.device)
-            hidden_policy = torch.zeros((1,1,self.args['lstm_hidden_unit'])).to(self.device)
-            rewards = 0
-            lengths = 0
-            while not done:
-                state = state[np.newaxis]  
-                state = torch.from_numpy(state).float().to(self.device)
-                hidden = (hidden_policy, lst_action)
-                action, hidden_policy = self.get_meta_action(state, hidden, deterministic=True)
-                use_action = action.cpu().numpy().reshape(-1)
-                result = env.step(use_action)
-                if len(result) == 4:
-                    state_next, reward, done, _ = result
-                else:
-                    state_next, reward, done, timeout,_ = result
-                    done = done or timeout
-                lst_action = action
-                state = state_next
-                rewards += reward
-                lengths += 1
-        return (rewards, lengths)
-
-    # to check the mean of actions
-    def eval_one_trajectory(self):
-        env = get_env(self.args['task'])
-        env = deepcopy(env)
-        with torch.no_grad():
-            state, done = env.reset(), False
-            if isinstance(state, tuple):
-                # neorl2 reset returns a tuple
-                state = state[0]
-            lst_action = torch.zeros((1,1,self.action_dim)).to(self.device)
-            hidden_policy = torch.zeros((1,1,self.args['lstm_hidden_unit'])).to(self.device)
-            rewards = 0
-            lengths = 0
-            mu_list = []
-            std_list = []
-            while not done:
-                state = state[np.newaxis]
-                state = torch.from_numpy(state).float().to(self.device)
-                hidden = (hidden_policy, lst_action)
-                mu, action, std, hidden_policy = self.get_meta_action(state, hidden, deterministic=True, out_mean_std=True)
-                mu_list.append(mu.cpu().numpy())
-                std_list.append(std.cpu().numpy())
-                use_action = action.cpu().numpy().reshape(-1)
-                result = env.step(use_action)
-                if len(result) == 4:
-                    state_next, reward, done, _ = result
-                else:
-                    state_next, reward, done, timeout,_ = result
-                    done = done or timeout
-                lst_action = action
-                state = state_next
-                rewards += reward
-                lengths += 1
-            print("======== Action Mean mean: {}, Action Std mean: {}, Reward: {}, Length: {} ========"\
-                .format(np.mean(np.array(mu_list), axis=0), np.mean(np.array(std_list), axis=0), reward, lengths))
-            
--- a/model_GRU.py
+++ b/model_GRU.py
@@ -2,7 +2,7 @@
 import torch.nn as nn
 import numpy as np
 import torch.nn.functional as F
-from offlinerl.utils.net.common import miniblock
+from .common import miniblock
 
 class GRU_Model(nn.Module):
     def __init__(self, obs_dim, action_dim,device=None, lstm_hidden_units=128):
--- a/maple_actor.py
+++ b/maple_actor.py
@@ -2,7 +2,7 @@
 import torch.nn as nn
 import numpy as np
 import torch.nn.functional as F
-from offlinerl.utils.net.common import miniblock
+from .common import miniblock
 
 
 class Maple_actor(nn.Module):
--- a/maple_critic.py
+++ b/maple_critic.py
@@ -2,7 +2,7 @@
 import torch.nn as nn
 import numpy as np
 import torch.nn.functional as F
-from offlinerl.utils.net.common import miniblock
+from .common import miniblock
 
 
 class Maple_critic(nn.Module):
--- a/simple_replay_pool.py
+++ b/simple_replay_pool.py
@@ -1,8 +1,7 @@
 from collections import defaultdict
 
 import numpy as np
-from gym.spaces import Box, Dict, Discrete
-import pdb
+from gymnasium.spaces import Box, Dict, Discrete
 
 from .flexible_replay_pool import FlexibleReplayPool
 
--- a/flexible_replay_pool.py
+++ b/flexible_replay_pool.py
@@ -81,7 +81,7 @@
                 traceback.print_exc(limit=10)
                 print('[ DEBUG ] errors occurs: {}'.format(e))
 
-                import pdb; pdb.set_trace()
+                raise
         self._advance(num_samples)
 
     def restore_samples(self, samples):
--- a/ensemble_dynamics.py
+++ b/ensemble_dynamics.py
@@ -4,9 +4,8 @@
 import torch.nn as nn
 
 from typing import Callable, List, Tuple, Dict, Optional
-from offlinerl.outside_utils.dynamics import BaseDynamics
-from offlinerl.outside_utils.utils.scaler import StandardScaler
-from offlinerl.outside_utils.utils.logger import Logger
+from ..offlinerlkit.dynamics.base_dynamics import BaseDynamics
+from ..offlinerlkit.utils.scaler import StandardScaler
 import warnings
 
 
```
