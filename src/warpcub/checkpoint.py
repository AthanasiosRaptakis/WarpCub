"""Loading a trained checkpoint: its settings, its policy and an environment to run it in."""
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from warpcub.config import Config, load_config
from warpcub.env import Env
from warpcub.fast_sac import FastSac


def recorded_config(checkpoint: str | Path, settings: str | Path | None = None) -> tuple[Config, dict[str, Any] | None]:
    """The settings the checkpoint was trained with (or those of the checkpoint settings), and why it was saved.

    Args:
        checkpoint: The checkpoint file.
        settings: Another checkpoint whose settings to use instead, for checkpoints without their own.

    Returns:
        The settings, and the "saved" record of the checkpoint's metadata (None if it has none).

    Raises:
        SystemExit: If there is no settings file next to the checkpoint.
    """
    path = Path(f"{settings or checkpoint}.config.json")
    if not path.exists():
        raise SystemExit(f"No settings at {path}. Pass --settings with a checkpoint trained the same way.")
    metadata = Path(f"{checkpoint}.metadata.json")
    saved = json.loads(metadata.read_text()).get("saved") if metadata.exists() else None
    return load_config(path), saved


def load_policy(env: Env, config: Config, checkpoint: str | Path) -> FastSac:
    """Build a FastSAC policy matching the environment and load the checkpoint's weights into it.

    Args:
        env: The environment the policy will act in.
        config: The settings the checkpoint was trained with.
        checkpoint: The checkpoint file.

    Returns:
        The policy, without its optimizer state.
    """
    policy = FastSac(env.obs_size, env.action_size, config, env.device, env.num_envs, None, env.generator)
    policy.load(str(checkpoint), optimizers=False)
    return policy


def build_env(checkpoint: str | Path, config: Config, num_envs: int) -> tuple[Env, FastSac, Config]:
    """Build an environment for the checkpoint and load its policy.

    Args:
        checkpoint: The checkpoint file.
        config: The settings to use.
        num_envs: How many robots to simulate.

    Returns:
        The environment (not in training mode), the policy and the settings with num_envs applied.
    """
    config = replace(config, num_envs=num_envs)
    env = Env(config, training=False)
    return env, load_policy(env, config, checkpoint), config
