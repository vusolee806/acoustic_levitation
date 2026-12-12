# HemisAcoustic/envs/sac_wrapper.py
import gymnasium as gym
import numpy as np


class SACAcousticWrapper(gym.Wrapper):
    """
    1. Stationary observation scaling with high resolution on relative error (dx, dy, dz).
    2. O(1)-scaled dense reward: positive progress, clear time urgency, no suicide trap.
    """
    def __init__(self, env, train_reward_shaping=True):
        super().__init__(env)
        cfg = env.cfg
        r_mm = cfg["radius"] * 1000.0
        zr_mm = cfg["z_radius"] * 1000.0
        vmax_mm = cfg["max_velocity"] * 1000.0

        # Give dx, dy, dz ~4x finer resolution near the target (similar to VecNormalize std)
        self.obs_scale = np.array(
            [r_mm, r_mm, zr_mm, vmax_mm, vmax_mm, vmax_mm, 0.5 * r_mm, 0.5 * r_mm, 0.5 * zr_mm],
            dtype=np.float32,
        )
        self.train_reward_shaping = train_reward_shaping

    def _scale_obs(self, obs):
        return np.clip(obs / self.obs_scale, -4.0, 4.0).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._scale_obs(obs), info

    def step(self, action):
        prev_dist = self.env.particle.last_timestep_dist
        obs, orig_reward, terminated, truncated, info = self.env.step(action)
        curr_dist = self.env.particle.last_timestep_dist

        if not self.train_reward_shaping:
            return self._scale_obs(obs), orig_reward, terminated, truncated, info

        # Moving 1 mm closer -> +0.20; wasted step -> -0.05; smooth action -> -0.01
        # Net reward on a good step is +0.14 (> 0), while hovering loses -0.05/step
        progress = (prev_dist - curr_dist) * 200.0
        time_penalty = -0.05
        act_penalty = -0.01 * float(np.linalg.norm(action))

        reward = progress + time_penalty + act_penalty

        # Timeout discounted return (~ -4.3 at gamma=0.99) is strictly better than OOB (-15.0)
        if terminated:
            if info.get("is_success", False):
                reward += 6.0
            else:
                reward -= 10.0

        return self._scale_obs(obs), reward, terminated, truncated, info
