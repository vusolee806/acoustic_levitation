# scripts/train_sac.py

import os
import csv
import yaml
import numpy as np
import torch.nn as nn
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from HemisAcoustic.envs.train_env_single import TrainEnvSingle
from HemisAcoustic.envs.sac_wrapper import SACAcousticWrapper


class SaveBestSACCallback(BaseCallback):
    """Evaluates SAC on fixed test targets and saves the fastest, most reliable checkpoint."""

    def __init__(self, eval_env, save_prefix, eval_freq=10_000, n_eval_episodes=30, verbose=1):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.save_prefix = save_prefix
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes

        self.last_eval_timesteps = 0
        self.best_success_rate = -1.0
        self.best_mean_success_steps = np.inf
        self.best_mean_reward = -np.inf
        self.history = []
        self.csv_path = self.save_prefix + "_eval_log.csv"

    def _on_step(self) -> bool:
        # Trigger based on total env timesteps (works reliably with multiple parallel envs)
        if (self.num_timesteps - self.last_eval_timesteps) < self.eval_freq:
            return True
        self.last_eval_timesteps = self.num_timesteps

        successes = 0
        episode_rewards = []
        success_steps = []

        # Save training RNG state so fixed evaluation seeds do not affect training randomness
        rng_state = np.random.get_state()
        try:
            for ep in range(self.n_eval_episodes):
                np.random.seed(1000 + ep)
                obs, _ = self.eval_env.reset(seed=1000 + ep)

                ep_rew = 0.0
                steps = 0
                while True:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = self.eval_env.step(action)
                    ep_rew += float(reward)
                    steps += 1
                    if terminated or truncated:
                        if info.get("is_success", False):
                            successes += 1
                            success_steps.append(steps)
                        break

                episode_rewards.append(ep_rew)
        finally:
            np.random.set_state(rng_state)

        success_rate = successes / self.n_eval_episodes
        mean_reward = float(np.mean(episode_rewards))
        mean_success_steps = float(np.mean(success_steps)) if success_steps else np.inf
        self.logger.record("eval/success_rate", success_rate)
        if np.isfinite(mean_success_steps):
            self.logger.record("eval/mean_success_steps", mean_success_steps)
        self.logger.record("eval/mean_reward", mean_reward)

        self.history.append({
            "timesteps": self.num_timesteps,
            "successes": successes,
            "n_eval": self.n_eval_episodes,
            "success_rate_pct": round(success_rate * 100.0, 2),
            "mean_success_steps": round(mean_success_steps, 3) if np.isfinite(mean_success_steps) else "",
            "mean_reward": round(mean_reward, 3),
            "is_best": 0,
        })

        if self.verbose:
            steps_str = f"{mean_success_steps:5.1f}" if np.isfinite(mean_success_steps) else "  N/A"
            print(
                f"[Eval @ {self.num_timesteps:>7d} steps] "
                f"Success: {success_rate * 100:5.1f}% | "
                f"Avg Steps: {steps_str} | "
                f"Mean Reward: {mean_reward:7.2f}"
            )

        # Save if success rate improves; if tied, prefer faster trajectories (fewer steps)
        improved = False
        if success_rate > self.best_success_rate:
            improved = True
        elif success_rate == self.best_success_rate:
            if success_rate > 0 and mean_success_steps < self.best_mean_success_steps:
                improved = True
            elif success_rate == 0 and mean_reward > self.best_mean_reward:
                improved = True

        if improved:
            self.history[-1]["is_best"] = 1
            self.best_success_rate = success_rate
            self.best_mean_success_steps = mean_success_steps
            self.best_mean_reward = mean_reward
            self.model.save(self.save_prefix + ".zip")
            if self.verbose:
                print(f"  -> Saved new best SAC model to {self.save_prefix}.zip")

        # Ghi đè toàn bộ lịch sử ở MỌI mốc eval (đặt ngoài if improved để không mất các mốc sau best)
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.history[0].keys()))
            writer.writeheader()
            writer.writerows(self.history)

        return True


def make_env(config, shaping=True):
    def _init():
        return Monitor(SACAcousticWrapper(TrainEnvSingle(config), train_reward_shaping=shaping))
    return _init
def linear_schedule(initial_value: float, final_value: float = 3e-5):
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return func

def main():
    config_path = os.path.join(os.path.dirname(__file__), "../configs/train_sac_single.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    train_cfg = config["train"]
    model_version = train_cfg.get("model_version", "_v3")
    save_prefix = train_cfg["save_path"] + model_version
    os.makedirs(os.path.dirname(save_prefix), exist_ok=True)

    # 1. Parallel training environments (matches PPO setup)
    n_envs = train_cfg.get("n_envs", 4)
    train_env = SubprocVecEnv([make_env(config, shaping=True) for _ in range(n_envs)])

    # 2. Single unvectorized env for clean, seeded evaluation
    eval_env = SACAcousticWrapper(TrainEnvSingle(config), train_reward_shaping=False)

    model = SAC(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=linear_schedule(train_cfg["learning_rate"], final_value=3e-5),
        buffer_size=train_cfg["buffer_size"],
        learning_starts=train_cfg["learning_starts"],
        batch_size=train_cfg["batch_size"],
        tau=train_cfg["tau"],
        gamma=train_cfg["gamma"],
        train_freq=train_cfg["train_freq"],
        gradient_steps=train_cfg["gradient_steps"],
        ent_coef=train_cfg["ent_coef"],
        target_entropy=train_cfg.get("target_entropy", -3.0),
        policy_kwargs=dict(
            net_arch=train_cfg["net_arch"],
            activation_fn=nn.ReLU,
        ),
        verbose=1,
        tensorboard_log="./logs/tensorboard/",
        device="cpu",
    )

    callback = SaveBestSACCallback(
        eval_env=eval_env,
        save_prefix=save_prefix,
        eval_freq=train_cfg["eval_freq"],
        n_eval_episodes=train_cfg["n_eval_episodes"],
    )

    print(f"=== TRAINING SB3 SAC ({model_version}) WITH {n_envs} ENVS FOR {train_cfg['total_timesteps']} TIMESTEPS ===")
    try:
        model.learn(total_timesteps=train_cfg["total_timesteps"], callback=callback)
    finally:
        train_env.close()

    final_prefix = save_prefix + "_final"
    model.save(final_prefix + ".zip")
    print(f"=== DONE! Best model: {save_prefix}.zip | Final model: {final_prefix}.zip ===")


if __name__ == "__main__":
    main()
