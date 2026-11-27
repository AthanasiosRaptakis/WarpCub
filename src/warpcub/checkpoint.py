import json
from dataclasses import replace
from pathlib import Path

from warpcub.config import load_config
from warpcub.env import Env
from warpcub.fast_sac import FastSac


def recorded_config(checkpoint, settings=None):
    """The settings the checkpoint was trained with (or those of the checkpoint settings), and why it was saved."""
    path = Path(f"{settings or checkpoint}.config.json")
    if not path.exists():
        raise SystemExit(f"No settings at {path}. Pass --settings with a checkpoint trained the same way.")
    metadata = Path(f"{checkpoint}.metadata.json")
    saved = json.loads(metadata.read_text()).get("saved") if metadata.exists() else None
    return load_config(path), saved


def load_policy(env, config, checkpoint):
    policy = FastSac(env.obs_size, env.action_size, config, env.device, env.num_envs, None, env.generator)
    policy.load(str(checkpoint), optimizers=False)
    return policy


def build_env(checkpoint, config, num_envs):
    config = replace(config, num_envs=num_envs)
    env = Env(config, training=False)
    return env, load_policy(env, config, checkpoint), config
