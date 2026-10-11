"""Fixed-manifest ScienceWorld environment and ordinary prompt renderer."""

from __future__ import annotations

import hashlib
import importlib.util
import multiprocessing as mp
import os
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Each ScienceWorld worker runs its own JVM. Importing SEED's ``sciworld``
# package would pull in torch/gymnasium, whose OpenBLAS pool spawns one thread
# per core in every worker and exhausts the process limit alongside the JVM
# threads. Load the two upstream source files directly instead, pinned by
# content hash so any upstream drift fails closed rather than silently
# changing the evaluation contract.
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SEED_ROOT = Path(
    os.environ.get("CDUP_SEED_ROOT", PROJECT_ROOT / "external" / "SEED")
)
UPSTREAM_PROJECTION = (
    SEED_ROOT / "agent_system/environments/env_package/sciworld/projection.py"
)
UPSTREAM_PROMPTS = SEED_ROOT / "agent_system/environments/prompts/sciworld.py"
UPSTREAM_SHA256 = {
    UPSTREAM_PROJECTION.name: (
        "39d985fa995f0c8ca5e0f2a971ac827d9339accc27845066f20a20e81bf5d11b"
    ),
    UPSTREAM_PROMPTS.name: (
        "2ec099cde7a4624d266cb8557ec701ab2a2b5a22465fec533f5fa8e6b00e26bd"
    ),
}


def _load_upstream(path: Path, module_name: str) -> ModuleType:
    """Import one upstream SEED source file without its package __init__."""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    expected = UPSTREAM_SHA256[path.name]
    if digest != expected:
        raise RuntimeError(
            f"upstream SEED file changed: {path} sha256={digest} expected={expected}"
        )
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load upstream SEED file: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_projection_module = _load_upstream(UPSTREAM_PROJECTION, "_seed_sciworld_projection")
_prompts_module = _load_upstream(UPSTREAM_PROMPTS, "_seed_sciworld_prompts")

sciworld_projection = _projection_module.sciworld_projection
SCIWORLD_TEMPLATE = _prompts_module.SCIWORLD_TEMPLATE
SCIWORLD_TEMPLATE_NO_HIS = _prompts_module.SCIWORLD_TEMPLATE_NO_HIS

SIMPLIFICATION_PRESETS = ("easy",)
DEFAULT_ENV_STEP_LIMIT = 100


def format_available_actions(
    valid_actions: Sequence[str], valid_objects: Sequence[str]
) -> str:
    """Exact SEED serialization of the prompt-visible action space."""
    return (
        f"Valid_actions: {list(valid_actions)}, OBJ needs to be replaced with one of the "
        f"following objects: {list(valid_objects)}\n example: <action>focus on door</action>"
    )


def render_history(
    records: Sequence[Dict[str, str]], history_length: int
) -> Tuple[str, int]:
    """SEED history serialization."""
    if history_length < 0:
        raise ValueError("history_length must be nonnegative")
    if history_length == 0:
        return "", 0
    recent = list(records)[-history_length:]
    valid_len = len(recent)
    start_idx = len(records) - valid_len
    lines = []
    for j, rec in enumerate(recent):
        step_num = start_idx + j + 1
        lines.append(
            f"[Observation {step_num}: '{rec['text_obs']}', Action {step_num}: '{rec['action']}']"
        )
    return "\n".join(lines), valid_len


def render_prompt(
    *,
    task_description: str,
    observation: str,
    available_actions: str,
    records: Sequence[Dict[str, str]],
    history_length: int,
    init: bool,
) -> str:
    """Render the ordinary policy input, with optional complete past history."""
    if history_length < 0:
        raise ValueError("history_length must be nonnegative")
    if init or history_length == 0:
        return SCIWORLD_TEMPLATE_NO_HIS.format(
            task_description=task_description,
            current_observation=observation,
            admissible_actions=available_actions,
        )
    action_history, valid_len = render_history(records, history_length)
    return SCIWORLD_TEMPLATE.format(
        task_description=task_description,
        step_count=len(records),
        history_length=valid_len,
        action_history=action_history,
        current_step=len(records) + 1,
        current_observation=observation,
        admissible_actions=available_actions,
    )


def project_actions(responses: Sequence[str]) -> Tuple[List[str], List[int]]:
    """SEED's projection; it lowercases and extracts the <action> block."""
    projected, valids = sciworld_projection(list(responses), [[] for _ in responses])
    return list(projected), [int(v) for v in valids]


def _snapshot(env: Any, observation: str, info: Dict[str, Any]) -> Dict[str, Any]:
    valid_actions = list(env.get_possible_actions())
    valid_objects = list(env.get_possible_objects())
    combinations = list(env.get_valid_action_object_combinations())
    return {
        "observation": observation,
        "score": int(info.get("score", 0)),
        "moves": int(info.get("moves", 0)),
        "valid_actions": valid_actions,
        "valid_objects": valid_objects,
        "valid_combinations": combinations,
        "available_actions": format_available_actions(valid_actions, valid_objects),
    }


class _WorkerExit(Exception):
    """Internal signal that the worker was asked to shut down."""


def _handle(env: Any, remote: Any, cmd: str, data: Any) -> None:
    """Execute one parent command and send exactly one payload back."""
    if cmd == "load":
        task_name, variation, preset = data
        env.load(task_name, int(variation), preset, generateGoldPath=False)
        observation, info = env.reset()
        payload = _snapshot(env, observation, info)
        payload["task_description"] = env.get_task_description()
        payload["simplifications_used"] = env.get_simplifications_used()
        payload["reward"] = 0
        payload["done"] = False
        remote.send(payload)
    elif cmd == "step":
        observation, reward, done, info = env.step(str(data))
        payload = _snapshot(env, observation, info)
        payload["reward"] = int(reward)
        payload["done"] = bool(done)
        remote.send(payload)
    elif cmd == "task_names":
        remote.send(list(env.get_task_names()))
    elif cmd == "close":
        remote.close()
        raise _WorkerExit
    else:
        raise NotImplementedError(f"unknown worker command: {cmd}")


def _worker(remote: Any, env_step_limit: int, jar_path: Optional[str]) -> None:
    import traceback

    from scienceworld import ScienceWorldEnv

    env = ScienceWorldEnv("", jar_path, envStepLimit=env_step_limit)
    try:
        while True:
            cmd, data = remote.recv()
            try:
                _handle(env, remote, cmd, data)
            except _WorkerExit:
                break
            except BaseException as exc:  # noqa: BLE001 - reported to the parent
                remote.send(
                    {
                        "__worker_error__": f"{type(exc).__name__}: {exc}",
                        "__worker_traceback__": traceback.format_exc(),
                    }
                )
    finally:
        env.close()


class SciWorldFixedEnv:
    """A pool of ScienceWorld workers driven by explicit (task, variation) loads."""

    def __init__(
        self,
        num_workers: int,
        *,
        env_step_limit: int = DEFAULT_ENV_STEP_LIMIT,
        jar_path: Optional[str] = None,
    ) -> None:
        if num_workers <= 0:
            raise ValueError("num_workers must be positive")
        self.num_workers = num_workers
        self.env_step_limit = env_step_limit
        ctx = mp.get_context("spawn")
        self._remotes = []
        self._workers = []
        for _ in range(num_workers):
            parent, child = ctx.Pipe()
            worker = ctx.Process(
                target=_worker, args=(child, env_step_limit, jar_path), daemon=True
            )
            worker.start()
            self._workers.append(worker)
            self._remotes.append(parent)
            child.close()
        self._closed = False
        self._active = 0

    def task_names(self) -> List[str]:
        self._remotes[0].send(("task_names", None))
        return list(self._remotes[0].recv())

    def load(
        self,
        assignments: Sequence[Tuple[str, int]],
        *,
        preset: str,
    ) -> List[Dict[str, Any]]:
        if preset not in SIMPLIFICATION_PRESETS:
            raise ValueError(f"unsupported simplification preset: {preset!r}")
        if not assignments or len(assignments) > self.num_workers:
            raise ValueError(
                f"assignment count {len(assignments)} must be in [1, {self.num_workers}]"
            )
        self._active = len(assignments)
        for remote, (task_name, variation) in zip(self._remotes, assignments):
            remote.send(("load", (task_name, int(variation), preset)))
        return self._gather("load")

    def step(self, actions: Sequence[str]) -> List[Dict[str, Any]]:
        if len(actions) != self._active:
            raise ValueError(f"expected {self._active} actions, got {len(actions)}")
        for remote, action in zip(self._remotes, actions):
            remote.send(("step", action))
        return self._gather("step")

    def _gather(self, command: str) -> List[Dict[str, Any]]:
        """Collect one payload per active worker, failing closed on a crash."""
        payloads: List[Dict[str, Any]] = []
        for index, remote in enumerate(self._remotes[: self._active]):
            try:
                payload = remote.recv()
            except EOFError as exc:
                raise RuntimeError(
                    f"ScienceWorld worker {index} died during {command!r}; its JVM "
                    "most likely exhausted memory or the process limit"
                ) from exc
            if isinstance(payload, dict) and "__worker_error__" in payload:
                raise RuntimeError(
                    f"ScienceWorld worker {index} failed during {command!r}: "
                    f"{payload['__worker_error__']}\n{payload['__worker_traceback__']}"
                )
            payloads.append(payload)
        return payloads

    def close(self) -> None:
        if self._closed:
            return
        for remote in self._remotes:
            try:
                remote.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for worker in self._workers:
            worker.join(timeout=30)
            if worker.is_alive():
                worker.terminate()
        self._closed = True

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass
