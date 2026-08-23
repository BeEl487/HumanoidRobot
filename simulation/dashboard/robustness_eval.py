"""Multi-seed robustness evaluation: runs a checkpoint for several episodes under each of several
seeds and reports per-seed and aggregate success/reward, so a single lucky/unlucky seed can't be
mistaken for the model's real performance (the "seed management" + baseline "evaluation suite"
ideas) -- see diagnostics.py for where this is surfaced.

Deliberately pipeline-agnostic: it drives `pipeline.live_preview_env_factory()` directly (the same
env construction Test Run already uses) rather than depending on each pipeline's own evaluate()
function, since those differ in signature across pipelines -- one code path here instead of two.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from pipelines import PipelineAdapter

DEFAULT_SEEDS = 5
DEFAULT_EPISODES_PER_SEED = 5


class RobustnessWorker(QThread):
    seed_done = pyqtSignal(int, float, float)  # (seed, mean_reward, success_rate) for that seed alone
    finished_ok = pyqtSignal(dict)             # aggregate: {seeds: [...], mean_reward, reward_std, mean_success, success_std}
    error = pyqtSignal(str)

    def __init__(self, pipeline: PipelineAdapter, checkpoint_path: Path,
                 n_seeds: int = DEFAULT_SEEDS, episodes_per_seed: int = DEFAULT_EPISODES_PER_SEED, parent=None):
        super().__init__(parent)
        self._pipeline = pipeline
        self._checkpoint_path = checkpoint_path
        self._n_seeds = n_seeds
        self._episodes_per_seed = episodes_per_seed
        self._stop_requested = False

    def stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        try:
            from stable_baselines3 import PPO
            model = PPO.load(str(self._checkpoint_path), device="cpu")
        except Exception as exc:
            self.error.emit(f"Couldn't load checkpoint: {exc}")
            return

        per_seed_rewards: list[float] = []
        per_seed_success: list[float] = []
        try:
            for seed in range(self._n_seeds):
                if self._stop_requested:
                    break
                env = self._pipeline.live_preview_env_factory()
                episode_rewards, episode_successes = [], []
                try:
                    for episode in range(self._episodes_per_seed):
                        if self._stop_requested:
                            break
                        obs, info = env.reset(seed=seed * 1000 + episode)
                        done, total_reward = False, 0.0
                        while not done:
                            action, _ = model.predict(obs, deterministic=True)
                            obs, reward, terminated, truncated, info = env.step(action)
                            total_reward += reward
                            done = terminated or truncated
                        episode_rewards.append(total_reward)
                        episode_successes.append(1.0 if info.get("success") else 0.0)
                finally:
                    env.close()
                if not episode_rewards:
                    continue
                seed_mean_reward = sum(episode_rewards) / len(episode_rewards)
                seed_success_rate = sum(episode_successes) / len(episode_successes)
                per_seed_rewards.append(seed_mean_reward)
                per_seed_success.append(seed_success_rate)
                self.seed_done.emit(seed, seed_mean_reward, seed_success_rate)

            if per_seed_rewards:
                self.finished_ok.emit(_aggregate(per_seed_rewards, per_seed_success))
        except Exception as exc:
            self.error.emit(str(exc))


def _aggregate(rewards: list[float], successes: list[float]) -> dict:
    n = len(rewards)
    mean_reward = sum(rewards) / n
    mean_success = sum(successes) / n
    reward_std = (sum((r - mean_reward) ** 2 for r in rewards) / n) ** 0.5
    success_std = (sum((s - mean_success) ** 2 for s in successes) / n) ** 0.5
    return {
        "n_seeds": n,
        "mean_reward": mean_reward, "reward_std": reward_std,
        "mean_success": mean_success, "success_std": success_std,
    }
