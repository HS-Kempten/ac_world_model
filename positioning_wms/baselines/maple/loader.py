# MODIFIED FILE. Origin: polixir/OfflineRL, commit ea1a446, offlinerl/utils/loader.py,
# Apache-2.0 (LICENSE in this directory). Changed here: excerpt -- `restore_pool_d4rl` and
# `reset_hidden_state` are kept, and `data_loader_utils` is replaced by a reader of this repo's
# dataset (PATCH M3, see PATCHES.md).
import numpy as np
import torch


def data_loader_utils(name):
    """PATCH M3 -- replaces upstream's reader of a D4RL / NeoRL task name.

    ``name`` is this repo's D4RL-layout dict (``positioning_wms.data.OfflineDataset.data``:
    observations, actions, rewards, next_observations, terminals, timeouts), copied, never
    modified. Returns what upstream returns -- ``(data, traj_lens, traj_num, max_traj_len)`` with
    ``rewards``/``terminals`` as (N, 1), ``last_actions`` (zero at a trajectory start), and the
    ``first_step``/``end_step``/``valid`` flags -- and applies upstream's terminal rule (the
    ``next_observation`` of a terminal row is replaced by its observation). Trajectory boundaries
    come from the stored ``timeouts | terminals`` (rows are stored episode by episode), where
    upstream reconstructs them from ``observations[i] != next_observations[i-1]``.
    ``max_traj_len`` is the maximum over all trajectories (upstream's misses the last one).
    """
    src = name
    data = {k: np.array(src[k], dtype=np.float32) for k in ("observations", "actions", "next_observations")}
    data["rewards"] = np.asarray(src["rewards"], np.float32).reshape(-1, 1)
    terminals = np.asarray(src["terminals"]).astype(bool).reshape(-1)
    ends = terminals | np.asarray(src["timeouts"]).astype(bool).reshape(-1)
    n = data["observations"].shape[0]
    ends[-1] = True
    end_idx = np.flatnonzero(ends)
    starts = np.concatenate([[0], end_idx[:-1] + 1])
    traj_lens = list(np.diff(np.concatenate([starts, [n]])).astype(int))
    data["terminals"] = terminals.reshape(-1, 1)
    data["last_actions"] = np.concatenate(
        (np.zeros((1, data["actions"].shape[1]), dtype=np.float32), data["actions"][:-1, :]), axis=0
    )
    data["first_step"] = np.zeros_like(data["terminals"])
    data["end_step"] = np.zeros_like(data["terminals"])
    data["valid"] = np.ones_like(data["terminals"])
    for i in starts[1:]:  # upstream's boundary branch, at every trajectory start but the first
        if data["terminals"][i - 1]:
            data["next_observations"][i - 1] = data["observations"][i - 1]
        data["last_actions"][i][:] = 0
        data["first_step"][i][:] = 1
        data["end_step"][i - 1][:] = 1
    return data, traj_lens, len(traj_lens), int(max(traj_lens))


def restore_pool_d4rl(replay_pool, name, adapt=True, maxlen=5, policy_hook=None, value_hook=None,device=None,fake_env=None):


    data, traj_lens, traj_num, max_traj_len = data_loader_utils(name)
    get_policy_hidden = policy_hook if policy_hook else None
    get_value_hidden = value_hook if value_hook else None

    if adapt and policy_hook is not None:
        # making init hidden state
        # 1, making state and lst action
        data['policy_hidden'] = None # np.zeros((data['last_actions'].shape[0], policy_hidden.shape[-1]))
        data['value_hidden'] = None # np.zeros((data['last_actions'].shape[0], value_hidden.shape[-1]))
        last_start_ind = 0
        traj_num_to_infer = 400
        for i_ter in range(int(np.ceil(traj_num / traj_num_to_infer))):
            traj_lens_it = traj_lens[traj_num_to_infer * i_ter : min(traj_num_to_infer * (i_ter + 1), traj_num)]
            states = np.zeros((len(traj_lens_it), max_traj_len, data['observations'].shape[-1]), dtype=np.float32)
            actions = np.zeros((len(traj_lens_it), max_traj_len, data['actions'].shape[-1]), dtype=np.float32)
            lst_actions = np.zeros((len(traj_lens_it), max_traj_len, data['last_actions'].shape[-1]), dtype=np.float32)
            start_ind = last_start_ind
            for ind, item in enumerate(traj_lens_it):
                states[ind, :item] = data['observations'][start_ind:(start_ind+item)]
                lst_actions[ind, :item] = data['last_actions'][start_ind:(start_ind+item)]
                actions[ind, :item] = data['actions'][start_ind:(start_ind+item)]
                start_ind += item
            with torch.no_grad():
                policy_hidden_out = get_policy_hidden.get_hidden(torch.from_numpy(states).to(device),\
                                                                 torch.from_numpy(lst_actions).to(device), torch.IntTensor(traj_lens_it))
                value_hidden_out = get_value_hidden.get_hidden(torch.from_numpy(states).to(device),\
                                                               torch.from_numpy(lst_actions).to(device), torch.IntTensor(traj_lens_it))
            max_len = max(traj_lens_it)
            policy_hidden = np.concatenate((np.zeros((len(traj_lens_it), 1, policy_hidden_out.shape[-1]), dtype=np.float32),
                                            policy_hidden_out[:, :-1].cpu().detach().numpy()), axis=-2)
            value_hidden = np.concatenate((np.zeros((len(traj_lens_it), 1, value_hidden_out.shape[-1]), dtype=np.float32),
                                           value_hidden_out[:, :-1].cpu().detach().numpy()), axis=-2)
            start_ind = last_start_ind
            for ind, item in enumerate(traj_lens_it):
                if data['policy_hidden'] is None:
                    data['policy_hidden'] = np.zeros((data['last_actions'].shape[0], policy_hidden.shape[-1]), dtype=np.float32)
                    data['value_hidden'] = np.zeros((data['last_actions'].shape[0], value_hidden.shape[-1]), dtype=np.float32)
                data['policy_hidden'][start_ind:(start_ind + item)] = policy_hidden[ind, :item]
                data['value_hidden'][start_ind:(start_ind + item)] = value_hidden[ind, :item]
                start_ind += item
            last_start_ind = start_ind
    print('[ DEBUG ]: inferring hidden state done')
    data_target = {k: replay_pool.fields[k] for k in replay_pool.fields}
    traj_target_ind = 0
    mini_target_ind = 0
    mini_traj_cum_num = 0
    for k in data_target:
        data_target[k][traj_target_ind, :] = 0
    if adapt:
        for i in range(data['policy_hidden'].shape[0]):
            if mini_target_ind == 0:
                for k in data:
                    if k in data_target:
                        data_target[k][traj_target_ind, :] = 0
            for k in data:
                if k in data_target:
                    data_target[k][traj_target_ind, mini_target_ind, :] = data[k][i]
            mini_target_ind += 1
            if data['end_step'][i] or mini_target_ind == maxlen:
                traj_target_ind += 1
                traj_target_ind = traj_target_ind % replay_pool._max_size
                mini_traj_cum_num += 1
                mini_target_ind = 0
        replay_pool._pointer += mini_traj_cum_num
        replay_pool._size = int(min(mini_traj_cum_num + replay_pool._size, replay_pool._max_size))
        replay_pool._pointer %= replay_pool._max_size
        print('[ DEBUG ] data num: {}, max size: {}'.format(mini_traj_cum_num, replay_pool._max_size))
        return
    replay_pool.add_samples(data)


def reset_hidden_state(replay_pool, name, maxlen=5, policy_hook=None, value_hook = None,device=None, fake_env=None):
    get_policy = policy_hook
    get_value = value_hook
    data, traj_lens, traj_num, max_traj_len = data_loader_utils(name)
    data['policy_hidden'] = None # np.zeros((data['last_actions'].shape[0], policy_hidden.shape[-1]))
    data['value_hidden'] = None # np.zeros((data['last_actions'].shape[0], value_hidden.shape[-1]))
    last_start_ind = 0
    traj_num_to_infer = 400
    for i_ter in range(int(np.ceil(traj_num / traj_num_to_infer))):
        traj_lens_it = traj_lens[traj_num_to_infer * i_ter : min(traj_num_to_infer * (i_ter + 1), traj_num)]
        states = np.zeros((len(traj_lens_it), max_traj_len, data['observations'].shape[-1]), dtype=np.float32)
        actions = np.zeros((len(traj_lens_it), max_traj_len, data['actions'].shape[-1]), dtype=np.float32)
        lst_actions = np.zeros((len(traj_lens_it), max_traj_len, data['last_actions'].shape[-1]), dtype=np.float32)
        start_ind = last_start_ind
        for ind, item in enumerate(traj_lens_it):
            states[ind, :item] = data['observations'][start_ind:(start_ind+item)]
            lst_actions[ind, :item] = data['last_actions'][start_ind:(start_ind+item)]
            actions[ind, :item] = data['actions'][start_ind:(start_ind+item)]
            start_ind += item
        print('[ DEBUG ] reset_hidden_state size of total env states: {}, actions: {}'.format(states.shape, actions.shape))
        with torch.no_grad():
            policy_hidden_out = get_policy.get_hidden(torch.from_numpy(states).to(device), \
                                                      torch.from_numpy(lst_actions).to(device), torch.IntTensor(traj_lens_it))
            value_hidden_out = get_value.get_hidden(torch.from_numpy(states).to(device),\
                                                    torch.from_numpy(lst_actions).to(device), torch.IntTensor(traj_lens_it))
        policy_hidden = np.concatenate((np.zeros((len(traj_lens_it), 1, policy_hidden_out.shape[-1]), dtype=np.float32),
                                        policy_hidden_out[:, :-1].cpu().detach().numpy()), axis=-2)
        value_hidden = np.concatenate((np.zeros((len(traj_lens_it), 1, value_hidden_out.shape[-1]), dtype=np.float32),
                                        value_hidden_out[:, :-1].cpu().detach().numpy()), axis=-2)

        start_ind = last_start_ind
        for ind, item in enumerate(traj_lens_it):
            if data['policy_hidden'] is None:
                data['policy_hidden'] = np.zeros((data['last_actions'].shape[0], policy_hidden.shape[-1]), dtype=np.float32)
                data['value_hidden'] = np.zeros((data['last_actions'].shape[0], value_hidden.shape[-1]), dtype=np.float32)
            data['policy_hidden'][start_ind:(start_ind + item)] = policy_hidden[ind, :item]
            data['value_hidden'][start_ind:(start_ind + item)] = value_hidden[ind, :item]
            start_ind += item
        last_start_ind = start_ind
    print('[ DEBUG ] reset_hidden_state: inferring hidden state done')
    data_new = {'policy_hidden': data['policy_hidden'],
            'value_hidden': data['value_hidden']}
    data_adapt = {k: [] for k in data_new}
    it_traj = {k: [] for k in data_new}
    current_len = 0
    data_target = {k: replay_pool.fields[k] for k in data_new}
    traj_target_ind = 0
    mini_target_ind = 0
    for k in data_new:
        data_target[k][traj_target_ind, :] = 0
    for i in range(data_new['policy_hidden'].shape[0]):
        for k in data_new:
            data_target[k][traj_target_ind, mini_target_ind, :] = data_new[k][i]
        mini_target_ind += 1
        if data['end_step'][i] or mini_target_ind == maxlen:
            traj_target_ind += 1
            traj_target_ind = traj_target_ind % replay_pool._max_size
            mini_target_ind = 0
            for k in data_new:
                data_target[k][traj_target_ind, :] = 0
