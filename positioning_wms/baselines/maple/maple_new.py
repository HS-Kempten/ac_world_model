# MODIFIED FILE. Origin: polixir/OfflineRL, commit ea1a446, offlinerl/algo/modelbase/maple_new.py,
# Apache-2.0 (LICENSE in this directory). Changed here: imports (PATCH M1), spaces and termination
# function taken from the caller (M2), `AlgoTrainer` without `BaseAlgo` and with `train()` split for
# the caller's evaluation (M4). Each change is marked `PATCH` below and described in PATCHES.md.
import torch
import numpy as np
from copy import deepcopy

# PATCH M1: package-relative imports of the vendored pieces; the OfflineRL-Kit ensemble model and
# scaler are the copies already vendored in ..offlinerlkit (polixir's outside_utils are a port of
# them). Dropped: loguru, ray, the offlinerl env/data/logging helpers and BaseAlgo.
from . import loader
from .model_GRU import GRU_Model
from .maple_actor import Maple_actor
from .maple_critic import Maple_critic
from .simple_replay_pool import SimpleReplayTrajPool
from .ensemble_dynamics import EnsembleDynamics
from ..offlinerlkit.modules.dynamics_module import EnsembleDynamicsModel
from ..offlinerlkit.utils.scaler import StandardScaler


def algo_init(args):
    # PATCH M2: spaces and termination function from the caller's env (args["obs_space"],
    # args["action_space"], args["terminal_fn"]) instead of a task-name lookup; the caller seeds.
    obs_space, action_space = args["obs_space"], args["action_space"]
    obs_shape, action_shape = tuple(obs_space.shape), tuple(action_space.shape)
    args["obs_shape"], args["action_shape"] = obs_shape, action_shape
    obs_dim = int(np.prod(obs_shape))
    action_dim = int(np.prod(action_shape))

    # create dynamics
    dynamics_model = EnsembleDynamicsModel(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dims=args['dynamics_hidden_dims'],
        num_ensemble=args['transition_init_num'],
        num_elites=args['transition_select_num'],
        weight_decays=args['dynamics_weight_decay'],
        device=args['device']
    )
    dynamics_optim = torch.optim.Adam(dynamics_model.parameters(), lr=args['transition_lr'])
    dynamics_scaler = StandardScaler()

    policy_gru = GRU_Model(obs_dim, action_dim, args['device'],args['lstm_hidden_unit']).to(args['device'])
    value_gru = GRU_Model(obs_dim, action_dim, args['device'], args['lstm_hidden_unit']).to(args['device'])
    actor = Maple_actor(obs_dim, action_dim).to(args['device'])
    q1 = Maple_critic(obs_dim, action_dim).to(args['device'])
    q2 = Maple_critic(obs_dim, action_dim).to(args['device'])

    actor_optim = torch.optim.Adam([*policy_gru.parameters(),*actor.parameters()], lr=args['actor_lr'])

    # set alpha
    if args['learnable_alpha']:
        target_entropy = args['target_entropy'] if args['target_entropy'] is not None else -np.prod(action_shape)

        log_alpha = torch.zeros(1, requires_grad=True, device=args['device'])
        alpha_optim = torch.optim.Adam([log_alpha], lr=args['alpha_lr'])
        alpha = (target_entropy, log_alpha, alpha_optim)
    else:
        alpha = args['alpha']
        alpha_optim = None

    critic_optim = torch.optim.Adam([*value_gru.parameters(),*q1.parameters(), *q2.parameters()], lr=args['critic_lr'])
    _termination_fn = args["terminal_fn"]  # PATCH M2

    return {
        "task_info" : {"obs_shape" : obs_shape, "action_shape" : action_shape, "action_dim": action_dim,
                       "obs_space": obs_space, "action_space": action_space},
        "transition": {"net": dynamics_model, "opt": dynamics_optim,
                       "scaler": dynamics_scaler, "_terminal_fn" : _termination_fn},
        "actor": {"net": [policy_gru,actor], "opt": actor_optim},
        "alpha" : {"net" : alpha, "opt" : alpha_optim},
        "critic": {"net": [value_gru, q1, q2], "opt": critic_optim},
    }


class AlgoTrainer:  # PATCH M4: BaseAlgo (aim logger, model saving) dropped
    def __init__(self, algo_init, args):
        self.args = args

        self.obs_shape = algo_init['task_info']['obs_shape']
        self.action_shape = algo_init['task_info']['action_shape']
        self.action_dim = algo_init['task_info']['action_dim']
        self.obs_space = algo_init['task_info']['obs_space']
        self.action_space = algo_init['task_info']['action_space']

        self.dynamics_model = algo_init['transition']['net']
        self.dynamics_optim = algo_init['transition']['opt']
        self.dynamics_scaler = algo_init['transition']['scaler']
        self._terminal_fn = algo_init['transition']['_terminal_fn']

        self.policy_gru, self.actor = algo_init['actor']['net']
        self.actor_optim = algo_init['actor']['opt']

        self._is_auto_alpha = False
        self.alpha_optim = algo_init['alpha']['opt']
        if self.alpha_optim is not None:
            self._is_auto_alpha = True
            self._target_entropy, self._log_alpha, self.alpha_optim = algo_init['alpha']['net']
            self._alpha = self._log_alpha.detach().exp()
        else:
            self._alpha = algo_init['alpha']['net']

        self.value_gru, self.q1, self.q2 = algo_init['critic']['net']
        self.target_q1 = deepcopy(self.q1)
        self.target_q2 = deepcopy(self.q2)
        self.critic_optim = algo_init['critic']['opt']
        
        self.device = args['device']

        self.args['buffer_size'] = int(self.args['data_collection_per_epoch']) * self.args['horizon'] * 5
        self.args['model_pool_size'] = int(args['model_pool_size'])

        self.is_terminal = lambda obs, act, next_obs: self._terminal_fn(obs, act, next_obs).astype(bool)

        # self.fake_buffer_size = self.args["model_retain_epochs"] * self.args["rollout_batch_size"] * self.args["horizon"]
        self.lr_scheduler = None

        # for mopo
        self.penalty_coef = 0.0 if "penalty_coef" not in self.args else self.args["penalty_coef"]
        self.uncertainty_mode = "None" if "uncertainty_mode" not in self.args else self.args["uncertainty_mode"]

        # for rambo
        self.dynamics_update_freq = 0 if "dynamics_update_freq" not in self.args else self.args["dynamics_update_freq"]

    def set_ensemble_dynamics(self):
        # PATCH M4: normalize_obs=False only (upstream's config default), so no observation scaler
        assert not self.args["normalize_obs"]
        termination_fn = self._terminal_fn
        dynamics = EnsembleDynamics(self.dynamics_model,
                                    self.dynamics_optim,
                                    self.dynamics_scaler,
                                    termination_fn,
                                    penalty_coef=self.penalty_coef,
                                    uncertainty_mode=self.uncertainty_mode,
                                    data_range=(self.obs_min, self.obs_max, self.rew_min, self.rew_max),
                                    )
        return termination_fn, dynamics

    def _sync_weight(self, net_target, net, soft_target_tau = 5e-3):
        # PATCH M4: from upstream's BaseAlgo, verbatim
        for o, n in zip(net_target.parameters(), net.parameters()):
            o.data.copy_(o.data * (1.0 - soft_target_tau) + n.data * soft_target_tau)

    def prepare(self, train_buffer):
        """PATCH M4: the first half of upstream's ``train`` -- data ranges, the ensemble trained
        once, the trajectory pools with their initial hidden states. ``train_buffer`` is the dict
        of ``loader.data_loader_utils`` (keys observations, actions, next_observations, rewards
        (N, 1)); upstream reads the same arrays from its Batch (obs, rew) and its ReplayBuffer."""
        self.obs_max = train_buffer['observations'].max(axis=0)
        self.obs_min = train_buffer['observations'].min(axis=0)
        expert_range = self.obs_max - self.obs_min
        soft_expanding = expert_range * 0.05
        self.obs_max += soft_expanding
        self.obs_min -= soft_expanding

        self.rew_max = train_buffer['rewards'].max()
        self.rew_min = train_buffer['rewards'].min() - self.args['penalty_clip'] * self.args['penalty_coef']

        self.termination_fn, self.dynamics = self.set_ensemble_dynamics()
        self.dynamics_log = []
        self.train_transition(train_buffer)

        env_pool_size = int((train_buffer['observations'].shape[0]/self.args['horizon']) * 1.2)
        self.env_pool = SimpleReplayTrajPool(self.obs_space, self.action_space, self.args['horizon'],\
                                             self.args['lstm_hidden_unit'], env_pool_size)
        self.model_pool = SimpleReplayTrajPool(self.obs_space, self.action_space, self.args['horizon'],\
                                               self.args['lstm_hidden_unit'],self.args['model_pool_size'])

        loader.restore_pool_d4rl(self.env_pool, self.args['data_name'], adapt=True,\
                                 maxlen=self.args['horizon'],policy_hook=self.policy_gru,\
                                 value_hook=self.value_gru, device=self.device)
        torch.cuda.empty_cache()

    def train_epoch(self, i):
        """PATCH M4: one iteration of upstream's outer loop (``out_train_epoch``): a model rollout,
        ``in_train_epoch`` policy/critic steps, the hidden states of the real data recomputed every
        4th iteration. Upstream's per-iteration evaluation on the real env and its logger are cut
        (the caller evaluates on its own protocol); the uncertainty statistics are returned
        undivided (upstream divides them by in_train_epoch along with the losses, logging only)."""
        uncertainty_mean, uncertainty_max = self.rollout_model(self.args['rollout_batch_size'])
        torch.cuda.empty_cache()

        train_loss = {}
        train_loss['policy_loss'] = 0
        train_loss['q_loss'] = 0
        for j in range(self.args['in_train_epoch']):
            batch = self.get_train_policy_batch(self.args['train_batch_size'])
            in_res = self.train_policy(batch)
            for key in in_res:
                train_loss[key] = train_loss[key] + in_res[key]
        for k in train_loss:
            train_loss[k] = train_loss[k]/self.args['in_train_epoch']
        train_loss['uncertainty_mean'] = uncertainty_mean
        train_loss['uncertainty_max'] = uncertainty_max
        train_loss['rollout_reward_mean'] = self.rollout_reward_mean
        train_loss['alpha'] = float(self._alpha)

        torch.cuda.empty_cache()
        if i%4 == 0:
            loader.reset_hidden_state(self.env_pool, self.args['data_name'],\
                             maxlen=self.args['horizon'],policy_hook=self.policy_gru,\
                             value_hook=self.value_gru, device=self.device)
        torch.cuda.empty_cache()
        return train_loss

    def get_train_policy_batch(self, batch_size = None):
        batch_size = batch_size or self.args['train_batch_size']
        env_batch_size = int(batch_size * self.args['real_data_ratio'])
        model_batch_size = batch_size - env_batch_size

        env_batch = self.env_pool.random_batch(env_batch_size)

        if model_batch_size > 0:
            model_batch = self.model_pool.random_batch(model_batch_size)

            keys = set(env_batch.keys()) & set(model_batch.keys())
            batch = {k: np.concatenate((env_batch[k], model_batch[k]), axis=0) for k in keys}
        else:
            ## if real_ratio == 1.0, no model pool was ever allocated,
            ## so skip the model pool sampling
            batch = env_batch
        return batch

    def get_policy(self):
        return self.policy_gru , self.actor

    def get_meta_action(self, state: np.ndarray, hidden: np.ndarray, deterministic=False, out_mean_std=False):
        if isinstance(state, np.ndarray):
            state = torch.from_numpy(state).to(self.device)
        if len(state.shape) == 2:
            state = torch.unsqueeze(state, dim=1)
        lens = [1] *state.shape[0]
        hidden_policy, lst_action = hidden
        if isinstance(lst_action, np.ndarray):
            lst_action = torch.from_numpy(lst_action).to(self.device)
        if isinstance(hidden_policy, np.ndarray):
            hidden_policy = torch.from_numpy(hidden_policy).to(self.device)

        if len(hidden_policy.shape) == 2:
            hidden_policy = torch.unsqueeze(hidden_policy, dim=0)
        if len(lst_action.shape) == 2:
            lst_action = torch.unsqueeze(lst_action, dim=1)
        
        hidden_policy_res = self.policy_gru(state,lst_action,hidden_policy, lens)
        mu_res, action_res, log_p_res, std_res = self.actor(hidden_policy_res, state)
        hidden_policy_res = torch.squeeze(hidden_policy_res, dim=1)
        action_res = torch.squeeze(action_res, dim=1)
        mu_res = torch.squeeze(mu_res, dim=1)
        std_res = torch.squeeze(std_res, dim=1)

        if out_mean_std:
            return mu_res, action_res, std_res, hidden_policy_res

        if deterministic:
            return mu_res, hidden_policy_res
        else:
            return action_res, hidden_policy_res
    
    def train_transition(self, data):
        inputs, targets = self.dynamics.format_samples_for_training(data)
        data_size = inputs.shape[0]
        val_size = min(int(data_size * self.args['val_ratio']), 1000)
        train_size = data_size - val_size
        train_splits, val_splits = torch.utils.data.random_split(range(data_size), (train_size, val_size), generator=torch.Generator().manual_seed(42))
        print(val_splits.indices[50:60])
        train_inputs, train_targets = inputs[train_splits.indices], targets[train_splits.indices]
        val_inputs, val_targets = inputs[val_splits.indices], targets[val_splits.indices]

        self.dynamics.scaler.fit(train_inputs)
        if self.args["transition_scaler"]:
            train_inputs = self.dynamics.scaler.transform(train_inputs)
            val_inputs = self.dynamics.scaler.transform(val_inputs)
        val_losses = [1e10 for i in range(self.dynamics.model.num_ensemble)]

        data_idxes = np.random.randint(train_size, size=[self.dynamics.model.num_ensemble, train_size])
        def shuffle_rows(arr):
            idxes = np.argsort(np.random.uniform(size=arr.shape), axis=-1)
            return arr[np.arange(arr.shape[0])[:, None], idxes]
        
        # train_inputs = torch.as_tensor(train_inputs).to(self.dynamics.model.device)
        # train_targets = torch.as_tensor(train_targets).to(self.dynamics.model.device)
        val_inputs = torch.as_tensor(val_inputs).to(self.dynamics.model.device)
        val_targets = torch.as_tensor(val_targets).to(self.dynamics.model.device)

        epoch = 0
        cnt = 0
        while True:
            epoch += 1
            train_loss = self.dynamics_learn(train_inputs[data_idxes], train_targets[data_idxes], self.args['transition_batch_size'], self.args['logvar_loss_coef'])
            new_val_losses = self.validate(val_inputs, val_targets)
            print(f"epoch: {epoch}, val loss: {new_val_losses}")

            val_loss = (np.sort(new_val_losses)[:self.dynamics.model.num_elites]).mean().item()
            self.dynamics_log.append({"epoch": epoch, "loss/dynamics_train_loss": train_loss, "loss/dynamics_val_loss": val_loss})  # PATCH M4

            # shuffle data for each base learner
            data_idxes = shuffle_rows(data_idxes)

            indexes = []
            for i, new_loss, old_loss in zip(range(len(val_losses)), new_val_losses, val_losses):
                improvement = (old_loss - new_loss) / old_loss
                if improvement > 1e-2:
                    indexes.append(i)
                    val_losses[i] = new_loss

            if len(indexes) > 0:
                self.dynamics.model.update_save(indexes)
                cnt = 0
            else:
                cnt += 1

            if (cnt >= self.args['max_epochs_since_update']) or (self.args['transition_max_epochs'] is not None and (epoch >= self.args['transition_max_epochs'])):
                break

        indexes = self.dynamics.select_elites(val_losses)
        self.dynamics.model.set_elites(indexes)
        self.dynamics.model.load_save()
        # self.dynamics.save(logger.model_dir)
        self.dynamics.model.eval()
        print("elites:{} , val loss: {}".format(indexes, (np.sort(val_losses)[:self.dynamics.model.num_elites]).mean()))
        print(f"val loss each elite: {np.sort(val_losses)[:self.dynamics.model.num_elites]}")

    def dynamics_learn(self, inputs, targets, batch_size, logvar_loss_coef):
        self.dynamics.model.train()
        train_size = inputs.shape[1]
        losses = []

        inputs = torch.as_tensor(inputs).to(self.dynamics.model.device)
        targets = torch.as_tensor(targets).to(self.dynamics.model.device)
        for batch_num in range(int(np.ceil(train_size / batch_size))):
            inputs_batch = inputs[:, batch_num * batch_size:(batch_num + 1) * batch_size]
            targets_batch = targets[:, batch_num * batch_size:(batch_num + 1) * batch_size]
            if isinstance(targets_batch, np.ndarray):
                targets_batch = torch.as_tensor(targets_batch).to(self.dynamics.model.device)
            
            mean, logvar = self.dynamics.model(inputs_batch)
            inv_var = torch.exp(-logvar)
            # Average over batch and dim, sum over ensembles.
            mse_loss_inv = (torch.pow(mean - targets_batch, 2) * inv_var).mean(dim=(1, 2))
            var_loss = logvar.mean(dim=(1, 2))
            loss = mse_loss_inv.sum() + var_loss.sum()
            loss = loss + self.dynamics.model.get_decay_loss()
            loss = loss + logvar_loss_coef * \
                    self.dynamics.model.max_logvar.sum() - \
                    logvar_loss_coef * self.dynamics.model.min_logvar.sum()

            self.dynamics_optim.zero_grad()
            loss.backward()
            self.dynamics_optim.step()

            losses.append(loss.item())
        return np.mean(losses).item()

    @ torch.no_grad()
    def validate(self, inputs: np.ndarray, targets: np.ndarray):
        self.dynamics.model.eval()
        if isinstance(targets, np.ndarray):
            targets = torch.as_tensor(targets).to(self.dynamics.model.device)
        mean, _ = self.dynamics.model(inputs)
        # if not self.args["normalize_obs"]:
        #     norm_delta_obs = self.policy_scaler.transform(mean[..., :-1])
        #     norm_mean = np.concatenate([norm_delta_obs, mean[..., -1:]], axis=-1)
        #     norm_target_obs = self.policy_scaler.transform(targets[..., :-1])
        #     norm_target = np.concatenate([norm_target_obs, targets[..., -1:]], axis=-1)
        # else:
        #     norm_mean = mean
        #     norm_target = targets
        loss = ((mean - targets) ** 2).mean(axis=(1, 2))
        val_loss = list(loss.cpu().numpy())
        return val_loss

    def rollout_model(self,rollout_batch_size, deterministic=False):
        batch = self.env_pool.random_batch_for_initial(rollout_batch_size)
        obs = batch['observations']
        lst_action = batch['last_actions']

        hidden_value_init = batch['value_hidden']
        hidden_policy_init = batch['policy_hidden']

        uncertainty_list = []
        uncertainty_max = []
        raw_rewards = []  # PATCH M4

        current_nonterm = np.ones((len(obs)), dtype=bool)
        samples = None
        with torch.no_grad():
            hidden_policy = hidden_policy_init
            hidden = (hidden_policy, lst_action)
            for i in range(self.args['horizon']):
                act, hidden_policy = self.get_meta_action(obs, hidden, deterministic)
                act = act.cpu().numpy()
                hidden_policy = hidden_policy.cpu().numpy()

                next_obs, penalized_reward, term, info = self.dynamics.step(obs, act, 
                                                                            transition_scaler=self.args['transition_scaler'], 
                                                                            transition_clip=self.args['trainsition_clip'])
                uncertainty_list.append(info["penalty"].mean().item())
                uncertainty_max.append(info["penalty"].max().item())
                nonterm_mask = ~term.squeeze(-1)
                raw_rewards.append(info["raw_reward"].mean().item())  # PATCH M4: was two prints per step

                #nonterm_mask: 1-not done, 0-done
                samples = {'observations': obs, 'actions': act, 'next_observations': next_obs,
                           'rewards': penalized_reward, 'terminals': term,
                           'last_actions': lst_action,
                           'valid': current_nonterm.reshape(-1, 1),
                           'value_hidden': hidden_value_init, 'policy_hidden': hidden_policy_init} 
                samples = {k: np.expand_dims(v, 1) for k, v in samples.items()}
                num_samples = samples['observations'].shape[0]
                index = np.arange(self.model_pool._pointer, self.model_pool._pointer + num_samples) % self.model_pool._max_size
                for k in samples:
                    self.model_pool.fields[k][index, i] = samples[k][:, 0]
                current_nonterm = current_nonterm & nonterm_mask
                obs = next_obs
                lst_action = act
                hidden = (hidden_policy, lst_action)
            self.model_pool._pointer += num_samples
            self.model_pool._pointer %= self.model_pool._max_size
            self.model_pool._size = min(self.model_pool._max_size, self.model_pool._size + num_samples)
        self.rollout_reward_mean = float(np.mean(raw_rewards))  # PATCH M4
        return np.mean(uncertainty_list), np.max(uncertainty_max)


    def train_policy(self, batch):
        batch['valid'] = batch['valid'].astype(int)
        lens = np.sum(batch['valid'], axis=1).squeeze(-1)
        max_len = np.max(lens)
        for k in batch:
            batch[k] = torch.from_numpy(batch[k][:,:max_len]).to(self.device)
        value_hidden = batch['value_hidden'][:,0]
        policy_hidden = batch['policy_hidden'][:,0]
        value_state = self.value_gru(batch['observations'], batch['last_actions'],value_hidden,lens)
        policy_state = self.policy_gru(batch['observations'], batch['last_actions'], policy_hidden, lens)
        lens_next = torch.ones(len(lens)).int()
        next_value_hidden = value_state[:,-1]
        next_policy_hidden = policy_state[:,-1]
        value_state_next = self.value_gru(batch['next_observations'][:,-1:],\
                                          batch['actions'][:,-1:],next_value_hidden,lens_next)
        policy_state_next = self.policy_gru(batch['next_observations'][:,-1:],\
                                            batch['actions'][:,-1:],next_policy_hidden,lens_next)

        value_state_next = torch.cat([value_state[:,1:],value_state_next],dim=1)
        policy_state_next = torch.cat([policy_state[:,1:],policy_state_next],dim=1)

        q1 = self.q1(value_state,batch['actions'],batch['observations'])
        q2 = self.q2(value_state,batch['actions'],batch['observations'])
        valid_num = torch.sum(batch['valid'])
        
        with torch.no_grad():
            mu_target, act_target, log_p_act_target, std_target = self.actor(policy_state_next,\
                                                                             batch['next_observations'])
            q1_target = self.target_q1(value_state_next,act_target,batch['next_observations'])
            q2_target = self.target_q2(value_state_next,act_target,batch['next_observations'])
            Q_target = torch.min(q1_target,q2_target)
            alpha = self._alpha
            Q_target = Q_target - alpha*torch.unsqueeze(log_p_act_target,dim=-1)
            Q_target = batch['rewards'] + self.args['discount']*(~batch['terminals'])*(Q_target)
            Q_target = torch.clamp(Q_target,self.rew_min/(1-self.args['discount']),\
                                  self.rew_max/(1-self.args['discount']))

        q1_loss = torch.sum(((q1-Q_target)**2)*batch['valid'])/valid_num
        q2_loss = torch.sum(((q2-Q_target)**2)*batch['valid'])/valid_num
        q_loss = (q1_loss+q2_loss)/2

        self.critic_optim.zero_grad()
        q_loss.backward()
        self.critic_optim.step()

        self._sync_weight(self.target_q1, self.q1, soft_target_tau=self.args['soft_target_tau'])
        self._sync_weight(self.target_q2, self.q2, soft_target_tau=self.args['soft_target_tau'])

        mu_now, act_now, log_p_act_now, std_now = self.actor(policy_state, batch['observations'])
        log_p_act_now = torch.unsqueeze(log_p_act_now, dim=-1)

        if self.args['learnable_alpha']:
            # update alpha
            alpha_loss = - torch.sum(self._log_alpha * ((log_p_act_now + self._target_entropy)*batch['valid']).detach())/valid_num

            self.alpha_optim.zero_grad()
            alpha_loss.backward()
            self.alpha_optim.step()
            self._alpha = torch.clamp(self._log_alpha.detach().exp(), 0.0, 1.0)

        q1_ = self.q1(value_state.detach(), act_now, batch['observations'])
        q2_ = self.q2(value_state.detach(), act_now, batch['observations'])
        min_q_ = torch.min(q1_, q2_)
        policy_loss = alpha*log_p_act_now - min_q_
        policy_loss = torch.sum(policy_loss*batch['valid'])/valid_num

        self.actor_optim.zero_grad()
        policy_loss.backward()
        self.actor_optim.step()

        res = {}
        res['policy_loss'] = policy_loss.cpu().detach().numpy()
        res['q_loss'] = q_loss.cpu().detach().numpy()
        return res
