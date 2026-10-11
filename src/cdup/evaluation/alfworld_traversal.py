"""Deterministic, explicit game assignment for SEED's ALFWorld wrapper.

SEED creates one singleton TextWorld environment per Ray actor.  Giving every
actor the full game list and a different seed makes each actor take the first
item from an independent shuffle, which samples games with replacement.  This
module instead gives every actor exactly one preassigned game file.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence

import gymnasium as gym
import ray

import os

SEED_ROOT = Path(
    os.environ.get(
        "CDUP_SEED_ROOT",
        Path(__file__).resolve().parents[3] / "external" / "SEED",
    )
)
sys.path.insert(0, str(SEED_ROOT))

from agent_system.environments.env_package.alfworld.envs import (
    compute_reward,
    get_obs_image,
    load_config_file,
)
from agent_system.environments.env_package.alfworld.alfworld.agents.environment import (
    get_environment,
)


def deterministic_game_slice(
    game_files: Sequence[str], *, offset: int, count: int
) -> List[str]:
    """Return a deterministic, duplicate-free contiguous game assignment."""
    if offset < 0:
        raise ValueError("game offset must be nonnegative")
    if count <= 0:
        raise ValueError("game count must be positive")

    ordered = sorted(str(path) for path in game_files)
    duplicates = [path for path, n in Counter(ordered).items() if n != 1]
    if duplicates:
        raise ValueError(f"ALFWorld game list contains duplicates: {duplicates[:3]}")
    if offset + count > len(ordered):
        raise ValueError(
            f"requested games [{offset}:{offset + count}] from a split with "
            f"only {len(ordered)} games"
        )
    return ordered[offset : offset + count]


class AssignedGameWorker:
    """Ray worker whose TextWorld registry contains exactly one game."""

    def __init__(self, base_env: Any, game_file: str, seed: int):
        base_env.game_files = [game_file]
        base_env.num_games = 1
        self.game_file = game_file
        self.env = base_env.init_env(batch_size=1)
        self.env.seed(seed)

    def step(self, action: str):
        obs, scores, dones, infos = self.env.step([action])
        infos["observation_text"] = obs
        return obs, scores, dones, infos

    def reset(self):
        obs, infos = self.env.reset()
        infos["observation_text"] = obs
        actual = infos.get("extra.gamefile", [None])[0]
        if actual != self.game_file:
            raise RuntimeError(
                f"assigned game {self.game_file!r}, but TextWorld reset {actual!r}"
            )
        return obs, infos

    def getobs(self):
        return get_obs_image(self.env).cpu()


class ExhaustiveAlfworldEnvs(gym.Env):
    """SEED-compatible vector wrapper with an explicit game-to-worker map."""

    def __init__(
        self,
        alf_config_path: str,
        seed: int,
        env_num: int,
        group_n: int,
        resources_per_worker: Dict[str, float],
        is_train: bool = True,
        env_kwargs: Dict[str, Any] | None = None,
        game_index_offset: int = 0,
    ):
        super().__init__()
        if not ray.is_initialized():
            ray.init()
        if group_n <= 0:
            raise ValueError("group_n must be positive")

        env_kwargs = env_kwargs or {}
        eval_dataset = env_kwargs.get("eval_dataset", "eval_in_distribution")
        config = load_config_file(alf_config_path)
        env_type = config["env"]["type"]
        split = "train" if is_train else eval_dataset
        base_env = get_environment(env_type)(config, train_eval=split)
        selected = deterministic_game_slice(
            base_env.game_files, offset=game_index_offset, count=env_num
        )

        self.multi_modal = env_type == "AlfredThorEnv"
        self.num_processes = env_num * group_n
        self.group_n = group_n
        self.game_index_offset = game_index_offset
        self.total_game_count = len(base_env.game_files)
        self.selected_game_files = selected
        self.assigned_game_files = [
            selected[index // group_n] for index in range(self.num_processes)
        ]

        remote_worker = ray.remote(**resources_per_worker)(AssignedGameWorker)
        self.workers = [
            remote_worker.remote(
                base_env,
                game_file,
                seed + game_index_offset + (index // group_n),
            )
            for index, game_file in enumerate(self.assigned_game_files)
        ]
        self.prev_admissible_commands = [None] * self.num_processes

    def step(self, actions):
        if len(actions) != self.num_processes:
            raise ValueError("number of actions must equal number of workers")
        results = ray.get(
            [
                worker.step.remote(action)
                for worker, action in zip(self.workers, actions)
            ]
        )
        text_obs_list, rewards_list, dones_list, info_list = [], [], [], []
        for index, (obs, _scores, dones, info) in enumerate(results):
            for key in info:
                info[key] = info[key][0]
            text_obs_list.append(obs[0])
            dones_list.append(dones[0])
            info_list.append(info)
            self.prev_admissible_commands[index] = info["admissible_commands"]
            rewards_list.append(compute_reward(info, self.multi_modal))
        images = self.getobs() if self.multi_modal else None
        return text_obs_list, images, rewards_list, dones_list, info_list

    def reset(self):
        results = ray.get([worker.reset.remote() for worker in self.workers])
        text_obs_list, info_list = [], []
        for index, (obs, info) in enumerate(results):
            for key in info:
                info[key] = info[key][0]
            actual = info.get("extra.gamefile")
            expected = self.assigned_game_files[index]
            if actual != expected:
                raise RuntimeError(
                    f"worker {index} expected {expected!r}, reset {actual!r}"
                )
            text_obs_list.append(obs[0])
            self.prev_admissible_commands[index] = info["admissible_commands"]
            info_list.append(info)
        images = self.getobs() if self.multi_modal else None
        return text_obs_list, images, info_list

    def getobs(self):
        return ray.get([worker.getobs.remote() for worker in self.workers])

    @property
    def get_admissible_commands(self):
        return self.prev_admissible_commands

    def close(self):
        for worker in self.workers:
            ray.kill(worker)


def build_exhaustive_alfworld_envs(
    alf_config_path: str,
    seed: int,
    env_num: int,
    group_n: int,
    resources_per_worker: Dict[str, float],
    is_train: bool = True,
    env_kwargs: Dict[str, Any] | None = None,
    game_index_offset: int = 0,
):
    return ExhaustiveAlfworldEnvs(
        alf_config_path,
        seed,
        env_num,
        group_n,
        resources_per_worker,
        is_train,
        env_kwargs,
        game_index_offset,
    )
