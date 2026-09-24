"""Collect an offline dataset from a hydra config, without training.

    python collect_dataset.py env=lens_alignment_image dataset=lens_alignment_image

Same code path the trainers use (conf/dataset/*.yaml + OfflineDataset), so the file lands in
the shared store under the name any later run will look for.
"""

import functools
import sys

from hydra import compose, initialize
from hydra.utils import instantiate

if __name__ == "__main__":
    with initialize(version_base=None, config_path="conf"):
        cfg = compose(config_name="ac_wm", overrides=sys.argv[1:])
    env = instantiate(cfg.env)
    ds = instantiate(cfg.dataset, env=env, env_factory=functools.partial(instantiate, cfg.env))
    obs = ds.data["observations"]
    print("collected", obs.shape, obs.dtype, "->", ds.params, flush=True)
