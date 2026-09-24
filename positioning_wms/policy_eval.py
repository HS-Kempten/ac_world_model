"""Evaluation protocol shared by the model-free / actor-based baselines.

Lives in the package so ``train_offline.py``, ``train_mopo.py`` and ``train_tdmpc2.py`` run the
*same* protocol: same episode count, episode length, start distribution and
metric. The metric is the env's ``info["metric"]`` (positive, lower-better) --
never the reward -- matching ``train_vanilla_wm.evaluate``.
"""

import numpy as np


def evaluate_policy(model, env, steps, episodes):
    """Median over ``episodes`` of the best-in-episode and final metric.

    Median rather than mean: a single diverged episode otherwise dominates.
    ``model`` only has to provide sb3's ``predict(obs, deterministic=True)``.
    Nothing is recorded into any replay buffer, so these transitions stay off
    the sample-efficiency x-axis.
    """
    previous_max = env.max_steps
    env.max_steps = int(steps)
    bests, finals, refs = [], [], []
    try:
        for _ in range(int(episodes)):
            obs, info = env.reset()
            if hasattr(model, "reset"):  # episode-stateful adapters (observation windows,
                model.reset()  # TD-MPC2's MPPI warm start); sb3 models have no reset
            metrics = [float(info["metric"])]
            for _ in range(int(steps)):
                action, _ = model.predict(obs, deterministic=True)
                obs, _r, terminated, truncated, info = env.step(action)
                metrics.append(float(info["metric"]))
                if terminated or truncated:
                    break
            bests.append(float(np.min(metrics)))
            finals.append(float(metrics[-1]))
            refs.append(metrics[0])  # "do nothing" reference
    finally:
        env.max_steps = previous_max
    ref = float(np.median(refs))
    diag = {
        "eval/reference_no_action": ref,
        "eval/gain_over_no_action": ref - float(np.median(finals)),
    }
    return float(np.median(bests)), float(np.median(finals)), diag
