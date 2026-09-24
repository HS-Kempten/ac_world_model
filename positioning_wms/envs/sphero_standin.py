"""The simulated Sphero standing in for the physical one, to train on stored hardware data.

The trainers build an env before touching the dataset, for its ``dataset_key`` (which
stored file matches), its action dimension and the closed-loop evaluation; on the hardware
env all three would need the robot, the camera and the ``rlive-world`` server attached.
``StandInBoltEnv`` is the ordinary simulated ``AbsoluteBoltEnv`` -- same 2-d Cartesian
action space, same 3x150x200 observation, SAPIEN dynamics -- reporting the ``dataset_key``
of the recorded hardware env, so ``OfflineDataset`` finds the stored file.

The evaluation it produces is therefore a simulation number for a model trained on
hardware data: a sim-to-real transfer measurement, never the hardware result (pass
``eval.episodes=0`` to skip it). ``dataset_key`` must reproduce the stored file's ``env``
attribute minus the class-name prefix (``AbsoluteRealBoltEnv_real_rot_v0.1_d1`` ->
``key=real_rot_v0.1_d1``); the key ties a dataset to its calibration, so never edit it to
make a mismatched file load.
"""

from positioning_wms.envs.sphero import AbsoluteBoltEnv


class StandInBoltEnv(AbsoluteBoltEnv):
    """Simulated Sphero that reports a recorded env's store identity.

    Args:
        dataset_key: ``dataset_key`` of the env the data came from, e.g.
            ``"real_rot_v0.1_d1"``.
        env_name: class name of that env, the other half of the store identity.
        **kwargs: passed to :class:`AbsoluteBoltEnv` (``speed_factor``,
            ``random_orientation``, ...).
    """

    def __init__(self, dataset_key, env_name="AbsoluteRealBoltEnv", **kwargs):
        super().__init__(**kwargs)
        self._dataset_key = str(dataset_key)
        self._env_name = str(env_name)

    @property
    def dataset_key(self):
        return self._dataset_key

    @property
    def store_name(self):
        """The class name half of the store identity; see ``OfflineDataset.params['env']``."""
        return self._env_name
