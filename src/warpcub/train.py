"""Train an iCub walking policy with FastSAC.

The training loop, metrics CSV, snapshots, best checkpoints and run metadata.
"""
import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from warpcub.config import Config, load_config, save_config
from warpcub.env import TERMS, Env
from warpcub.fast_sac import FastSac, LearnStats

REPOSITORY = Path(__file__).resolve().parents[2]
HISTOGRAM_BINS = 10


def checkpoint_family(checkpoint: str | Path) -> Path:
    """The run a checkpoint belongs to: its path without a .uN snapshot or a .best_return/.best_length suffix.

    Args:
        checkpoint: A checkpoint path.

    Returns:
        The run's main checkpoint path.
    """
    candidate = Path(checkpoint)
    if candidate.suffix.startswith(".u") and candidate.suffix[2:].isdigit():
        candidate = candidate.with_suffix("")
    if candidate.suffix in (".best_return", ".best_length"):
        candidate = candidate.with_suffix("")
    return candidate


def checkpoint_taken(path: Path) -> bool:
    """Whether a run already uses this checkpoint name (the checkpoint or any file next to it with its name).

    Args:
        path: A checkpoint path.

    Returns:
        True if any file in its folder starts with its name.
    """
    return path.parent.is_dir() and any(entry.name.startswith(path.name) for entry in path.parent.iterdir())


def get_unused_checkpoint_path(requested: str | Path) -> Path:
    """A checkpoint name no existing run uses: the requested run's name, else name_2, name_3, and so on.

    Args:
        requested: The checkpoint asked for.

    Returns:
        A free checkpoint path.
    """
    candidate = checkpoint_family(requested)
    if not checkpoint_taken(candidate):
        return candidate
    base, _, number = candidate.stem.rpartition("_")
    if not (base and number.isdigit()):
        base = candidate.stem
    n = 2
    while checkpoint_taken(candidate.with_name(f"{base}_{n}{candidate.suffix}")):
        n += 1
    return candidate.with_name(f"{base}_{n}{candidate.suffix}")


def metadata_path(checkpoint: str | Path) -> Path:
    """Path of a checkpoint's run metadata file (history and why it was saved).

    Args:
        checkpoint: A checkpoint path.

    Returns:
        The .metadata.json path.
    """
    return Path(f"{checkpoint}.metadata.json")


def config_path(checkpoint: str | Path) -> Path:
    """Path of a checkpoint's settings file.

    Args:
        checkpoint: A checkpoint path.

    Returns:
        The .config.json path.
    """
    return Path(f"{checkpoint}.config.json")


def resumed_update(checkpoint: str | Path) -> int | None:
    """The update a checkpoint was saved at: from a .uN suffix, else from its .status file.

    Args:
        checkpoint: A checkpoint path.

    Returns:
        The update, or None if it can't be told.
    """
    suffix = Path(checkpoint).suffix
    if suffix.startswith(".u") and suffix[2:].isdigit():
        return int(suffix[2:])
    try:
        for line in Path(f"{checkpoint}.status").read_text().splitlines():
            key, _, value = line.strip().partition("=")
            if key == "update":
                return int(value)
    except (OSError, ValueError):
        pass
    return None


def load_training_history(resume_from: str | Path) -> list[dict[str, Any]]:
    """The run history saved with a checkpoint, or with its run's main checkpoint, to continue on resume.

    Args:
        resume_from: The checkpoint being resumed.

    Returns:
        The earlier runs, oldest first; empty if none is found.
    """
    for source in (metadata_path(resume_from), metadata_path(checkpoint_family(resume_from))):
        try:
            return list(json.loads(source.read_text()).get("runs", []))
        except (OSError, ValueError, AttributeError):
            continue
    return []


def code_version() -> str:
    """The git commit the code runs from, noting uncommitted changes.

    Returns:
        The short commit hash, "<hash> plus uncommitted changes", or "unknown" outside git.
    """
    def git(*arguments: str) -> str:
        result = subprocess.run(["git", "-C", str(REPOSITORY), *arguments], capture_output=True, text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else ""

    commit = git("rev-parse", "--short", "HEAD")
    if not commit:
        return "unknown"
    return f"{commit} plus uncommitted changes" if git("status", "--porcelain", "--untracked-files=no") else commit


def write_run_metadata(checkpoint: Path, resume_from: Path | None, config: Config) -> None:
    """Record this run in the checkpoint's history and save its settings next to it.

    Args:
        checkpoint: The run's checkpoint path.
        resume_from: The checkpoint it resumes, or None for a fresh run.
        config: The run's settings.
    """
    run = {
        "checkpoint": str(checkpoint),
        "metrics": f"{checkpoint}.metrics.csv",
        "started": datetime.now().isoformat(sep=" ", timespec="seconds"),
        "resumed_from": str(resume_from) if resume_from else None,
        "first_update": resumed_update(resume_from) if resume_from else 0,
        "code": code_version(),
        "command": " ".join(shlex.quote(argument) for argument in sys.argv),
    }
    runs = load_training_history(resume_from) if resume_from else []
    runs.append(run)
    metadata_path(checkpoint).write_text(json.dumps({"runs": runs}, indent=2) + "\n")
    save_config(config, config_path(checkpoint))


def metrics_header() -> list[str]:
    """Column names of the metrics CSV.

    Returns:
        The column names, in order.
    """
    header = [
        "update", "wall_seconds", "episodes", "policy_loss", "value_loss", "entropy",
        "gradient_steps", "possible_gradient_steps", "explained_variance", "learning_rate", "return_mean",
        "return_per_step", "steps_mean", "steps_p10", "steps_p50", "steps_p90", "survival_fraction",
        "episode_seconds_mean", "episode_limit_seconds"]
    header += [f"term_{t}" for t in TERMS]
    gait = ["gait_single_support", "gait_swing_clearance", "gait_touchdowns_per_second", "gait_air_time",
            "gait_forward_speed", "gait_forward_command", "tracking_error_linear", "tracking_error_angular",
            "tracking_score_linear", "gait_turn_command", "gait_turn_response", "gait_heading_error",
            "stand_both_feet_down", "stand_touchdowns_per_second", "stand_leg_joint_speed"]
    header += gait
    header += [f"hist_{b}" for b in range(HISTOGRAM_BINS)]
    header += ["eval_episodes", "eval_return_mean", "eval_episode_seconds_mean", "eval_survival_fraction",
               "eval_reward_per_step"]
    header += [f"eval_term_{t}" for t in TERMS]
    header += [f"eval_{name}" for name in gait]
    header += ["entropy_temperature", "push_scale", "train_reward_per_step"]
    return header


def ratio(numerator: float | torch.Tensor, denominator: float) -> str:
    """A quotient as CSV text, empty when there is nothing to divide by.

    Args:
        numerator: The sum to divide.
        denominator: What to divide by.

    Returns:
        The quotient's repr, or "" when the denominator is not positive.
    """
    return "" if denominator <= 0 else repr(float(numerator) / float(denominator))


@dataclass
class EpisodeStats:
    """Summary of the episodes that ended during one update.

    Attributes:
        count: Number of episodes.
        return_mean: Mean return.
        return_per_step: Total return divided by total steps.
        steps_mean: Mean length (steps).
        steps_p10: 10th percentile of the length (steps).
        steps_p50: Median length (steps).
        steps_p90: 90th percentile of the length (steps).
        survival_fraction: Share of episodes that lasted to the time limit.
        seconds_mean: Mean length (s).
        histogram: Share of episodes in each tenth of the time limit.
    """
    count: int = 0
    return_mean: float = 0.0
    return_per_step: float = 0.0
    steps_mean: float = 0.0
    steps_p10: float = 0.0
    steps_p50: float = 0.0
    steps_p90: float = 0.0
    survival_fraction: float = 0.0
    seconds_mean: float = 0.0
    histogram: tuple[float, ...] = ()


@dataclass
class SnapshotWindow:
    """Sums over the updates since the last snapshot check.

    Attributes:
        entropy_sum: Policy entropy, summed over updates.
        updates: Updates in the window.
        return_sum: Mean episode return, summed over updates with episodes.
        seconds_sum: Mean episode length (s), summed over updates with episodes.
        episode_updates: Updates in the window in which episodes ended.
    """
    entropy_sum: float = 0.0
    updates: int = 0
    return_sum: float = 0.0
    seconds_sum: float = 0.0
    episode_updates: int = 0


def episode_stats(steps_chunks: list[torch.Tensor], return_chunks: list[torch.Tensor], limit_steps: int,
                  dt: float) -> EpisodeStats:
    """Summarize the episodes that ended during an update.

    Args:
        steps_chunks: Their lengths (steps), in chunks.
        return_chunks: Their returns, in the same chunks.
        limit_steps: The episode time limit (steps).
        dt: Physics timestep (s).

    Returns:
        The summary; count 0 if no episode ended.
    """
    if not steps_chunks:
        return EpisodeStats()
    steps = torch.cat(steps_chunks).double()
    returns = torch.cat(return_chunks).double()
    count = steps.numel()
    ordered = torch.sort(steps).values

    def at(q: float) -> float:
        return float(ordered[int(q * (count - 1))])

    histogram = ()
    if limit_steps > 0:
        bins = torch.clamp((steps * HISTOGRAM_BINS / limit_steps).long(), max=HISTOGRAM_BINS - 1)
        histogram = tuple((torch.bincount(bins, minlength=HISTOGRAM_BINS).double() / count).tolist())
    total_steps = float(steps.sum())
    return EpisodeStats(
        count=count, return_mean=float(returns.sum()) / count,
        return_per_step=float(returns.sum()) / total_steps if total_steps > 0 else 0.0,
        steps_mean=total_steps / count, steps_p10=at(0.10), steps_p50=at(0.50), steps_p90=at(0.90),
        survival_fraction=float((steps >= limit_steps).double().mean()),
        seconds_mean=total_steps / count * dt, histogram=histogram)


def gait_columns(gait: dict[str, torch.Tensor], dt: float) -> list[str]:
    """The gait columns of the metrics CSV, from the summed gait statistics.

    Args:
        gait: The gait sums of GAIT_FIELDS.
        dt: Physics timestep (s).

    Returns:
        The column values as CSV text.
    """
    g = {k: float(v) for k, v in gait.items()}
    walking = g["walking_steps"]
    standing = g["standing_steps"]
    return [
        ratio(g["single_support_steps"], walking), ratio(g["swing_clearance"], g["single_support_steps"]),
        ratio(g["touchdowns"], walking * dt), ratio(g["touchdown_air_time"], g["touchdowns"]),
        ratio(g["forward_speed"], walking), ratio(g["forward_command"], walking), ratio(g["linear_error"], walking),
        ratio(g["yaw_error"], walking), ratio(g["linear_score"], walking), ratio(g["turn_command"], walking),
        ratio(g["turn_response"], g["expected_turn_squares"]), ratio(g["heading_error"], g["heading_steps"]),
        ratio(g["standing_double_support_steps"], standing), ratio(g["standing_touchdowns"], standing * dt),
        ratio(g["standing_leg_joint_speed"], standing)]


class Trainer:
    """Runs training: collects experience, updates the policy, logs metrics and saves checkpoints."""
    def __init__(self, config: Config, checkpoint: str | Path, resume_from: Path | None) -> None:
        """Build the environment and the learner, resuming from a checkpoint if given.

        Args:
            config: The run's settings.
            checkpoint: Where to write the run.
            resume_from: The checkpoint to continue from, or None for a fresh run.
        """
        self.config = config
        self.checkpoint = Path(checkpoint)
        self.env = Env(config, training=True)
        self.device = self.env.device
        env = self.env
        print(env_summary(env), flush=True)
        mirror = None
        if config.mirror_symmetry:
            state, action, error = env.mirror_matrices()
            mirror = (state.T.contiguous(), action.T.contiguous())
            print(f"Mirror symmetry: each transition is also stored mirrored left-right; mirroring twice "
                  f"restores an observation to within {error:.1e}.", flush=True)
        self.policy = FastSac(env.obs_size, env.action_size, config, self.device, env.num_envs, mirror, env.generator)
        self.resumed_seconds = 0.0
        if resume_from:
            extra = self.policy.load(str(resume_from))
            env.restore_curriculum(extra)
            self.resumed_seconds = self.policy.trained_seconds
            print(f"Resumed {resume_from} at update {self.update_count}", flush=True)
            copy_metrics_history(resume_from, self.checkpoint, self.update_count)
        self.started = time.time()
        self.best_return = -float("inf")
        self.best_window_entropy = float("inf")
        self.best_window_return = -float("inf")
        self.best_window_seconds = -float("inf")
        self.window = SnapshotWindow()
        self.training_ids = torch.nonzero(~env.evaluator).flatten()
        self.evaluation_ids = torch.nonzero(env.evaluator).flatten()
        self.latest: tuple[LearnStats, EpisodeStats] | None = None
        self.saved_update: int | None = None
        self.last_save = -float("inf")

    @property
    def update_count(self) -> int:
        """Updates done so far, including those before a resume.

        Returns:
            The update count.
        """
        return self.policy.update_count

    def elapsed(self) -> float:
        """Training time so far, including the time before a resume.

        Returns:
            The time (s).
        """
        return self.resumed_seconds + time.time() - self.started

    def collect(self, obs: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Step the environment until rollout_steps transitions of the training robots are collected.

        The training robots explore; the evaluation robots act deterministically and are not stored.

        Args:
            obs: Current observations of every robot.

        Returns:
            The training robots' transitions, and the observations to continue from.
        """
        env = self.env
        c = self.config
        train = self.training_ids
        evaluate = self.evaluation_ids
        chunks: dict[str, list[torch.Tensor]] = {
            k: [] for k in ("states", "actions", "rewards", "next_states", "terminals")}
        collected = 0
        while collected < c.rollout_steps:
            actions = torch.zeros(env.num_envs, env.action_size, device=self.device)
            explored = self.policy.explore(obs[train], train)
            actions[train] = explored
            if evaluate.numel() > 0:
                actions[evaluate] = self.policy.act_deterministic(obs[evaluate])
            result = env.step(actions)
            chunks["states"].append(obs[train])
            chunks["actions"].append(explored)
            chunks["rewards"].append(result.reward[train])
            chunks["next_states"].append(result.next_obs[train])
            chunks["terminals"].append(result.fallen[train].float())
            obs = result.obs
            collected += train.numel()
        rollout = {k: torch.cat(v) for k, v in chunks.items()}
        return rollout, obs

    def run(self) -> None:
        """Train until max_updates or max_training_minutes is reached, then save a final checkpoint."""
        c = self.config
        env = self.env
        obs = env.reset()
        csv_path = Path(f"{self.checkpoint}.metrics.csv")
        budget = 60.0 * c.max_training_minutes
        while (c.max_updates <= 0 or self.update_count < c.max_updates) and \
                (budget <= 0 or time.time() - self.started < budget):
            rollout, obs = self.collect(obs)
            stats = self.policy.learn(rollout)
            train = env.metrics["train"]
            evaluation = env.metrics["eval"]
            limit_steps = round(c.max_episode_seconds / env.dt)
            episodes = episode_stats(train.finished_steps, train.finished_returns, limit_steps, env.dt)
            eval_episodes = episode_stats(evaluation.finished_steps, evaluation.finished_returns, limit_steps, env.dt)
            self.append_metrics(csv_path, stats, episodes, eval_episodes)
            self.log(stats, episodes, eval_episodes)
            self.latest = (stats, episodes)
            if time.time() - self.last_save >= c.checkpoint_save_seconds:
                self.save_checkpoint()
            self.maybe_snapshot(stats, episodes)
            self.maybe_best(episodes)
            env.reset_metrics()
        self.save_checkpoint()
        timed_out = budget > 0 and time.time() - self.started >= budget
        reason = f"max_training_minutes={c.max_training_minutes:g}" if timed_out else f"max_updates={c.max_updates}"
        print(f"Reached {reason} at update {self.update_count} after {self.elapsed():.0f} s, stopping training",
              flush=True)

    def save_checkpoint(self) -> None:
        """Save the latest checkpoint and its status file, unless this update is already saved."""
        if self.latest is None or self.saved_update == self.update_count:
            return
        stats, episodes = self.latest
        self.policy.trained_seconds = self.elapsed()
        self.policy.save(str(self.checkpoint), self.env.curriculum_state())
        write_status(self.checkpoint, self.update_count, episodes, stats, self.env)
        self.saved_update = self.update_count
        self.last_save = time.time()

    def append_metrics(self, path: Path, stats: LearnStats, episodes: EpisodeStats,
                       eval_episodes: EpisodeStats) -> None:
        """Append this update's row to the metrics CSV, writing the header first for a new file.

        Args:
            path: The metrics CSV.
            stats: The learner's statistics.
            episodes: The training robots' episodes that ended.
            eval_episodes: The evaluation robots' episodes that ended.
        """
        c = self.config
        env = self.env
        fresh = not path.exists()
        has = episodes.count > 0

        def field(key: str) -> str:
            return repr(float(getattr(episodes, key))) if has else ""

        train = env.metrics["train"]
        evaluation = env.metrics["eval"]
        steps = float(train.steps)
        row = [str(self.update_count), repr(self.elapsed()), str(episodes.count), repr(stats.policy_loss),
               repr(stats.value_loss), repr(stats.entropy), str(stats.gradient_steps),
               str(stats.possible_gradient_steps), repr(stats.explained_variance),
               repr(stats.learning_rate), field("return_mean"), field("return_per_step"), field("steps_mean"),
               field("steps_p10"), field("steps_p50"), field("steps_p90"), field("survival_fraction"),
               field("seconds_mean"), repr(float(c.max_episode_seconds))]
        row += [ratio(train.terms[t], steps) for t in TERMS]
        row += gait_columns(train.gait, env.dt)
        histogram = episodes.histogram
        row += [repr(v) if has and histogram else "" for v in (histogram or [0.0] * HISTOGRAM_BINS)]
        eval_has = eval_episodes.count > 0
        row += [str(eval_episodes.count)]
        row += [repr(float(getattr(eval_episodes, k))) if eval_has else ""
                for k in ("return_mean", "seconds_mean", "survival_fraction")]
        eval_steps = float(evaluation.steps)
        row += [ratio(evaluation.reward, eval_steps)]
        row += [ratio(evaluation.terms[t], eval_steps) for t in TERMS]
        row += gait_columns(evaluation.gait, env.dt)
        row += [repr(stats.temperature) if stats.temperature > 0 else "", repr(env.push_scale),
                ratio(train.reward, steps)]
        with path.open("a") as handle:
            if fresh:
                handle.write(",".join(metrics_header()) + "\n")
            handle.write(",".join(row) + "\n")
        if float(env.negative_steps) > 0:
            print(f"{int(env.negative_steps)} of {int(steps)} steps had a negative reward this update, worst "
                  f"{float(env.worst_reward):.3f}.", flush=True)

    def log(self, stats: LearnStats, episodes: EpisodeStats, eval_episodes: EpisodeStats) -> None:
        """Print this update's summary line.

        Args:
            stats: The learner's statistics.
            episodes: The training robots' episodes that ended.
            eval_episodes: The evaluation robots' episodes that ended.
        """
        env = self.env
        train = env.metrics["train"]
        reward_now = float(train.reward) / max(1.0, float(train.steps))
        parts = [f"update={self.update_count}", f"t={self.elapsed():.0f}s", f"reward/step={reward_now:+.3f}",
                 f"lr={stats.learning_rate:.2e}",
                 f"policy_loss={stats.policy_loss:.4f}", f"value_loss={stats.value_loss:.4f}",
                 f"entropy={stats.entropy:.3f}"]
        if stats.temperature:
            parts.append(f"temperature={stats.temperature:.5f}")
        if episodes.count:
            parts += [f"episodes={episodes.count}", f"return={episodes.return_mean:.2f}",
                      f"length={episodes.seconds_mean:.2f}s", f"survival={episodes.survival_fraction:.3f}"]
        if eval_episodes.count:
            parts += [f"eval_return={eval_episodes.return_mean:.2f}", f"eval_length={eval_episodes.seconds_mean:.2f}s"]
        parts.append(f"push={env.push_scale:.2f}")
        print(" ".join(parts), flush=True)

    def maybe_snapshot(self, stats: LearnStats, episodes: EpisodeStats) -> None:
        """Every checkpoint_snapshot_interval updates, keep a .uN copy if the window improved on a best.

        Kept when the window's mean entropy, return or episode length is the best so far.

        Args:
            stats: The learner's statistics.
            episodes: The training robots' episodes that ended.
        """
        interval = int(self.config.checkpoint_snapshot_interval)
        if interval <= 0:
            return
        w = self.window
        w.entropy_sum += stats.entropy
        w.updates += 1
        if episodes.count > 0:
            w.return_sum += episodes.return_mean
            w.seconds_sum += episodes.seconds_mean
            w.episode_updates += 1
        if self.update_count % interval != 0:
            return
        n = max(1, w.updates)
        entropy = w.entropy_sum / n
        had = w.episode_updates > 0
        return_mean = w.return_sum / w.episode_updates if had else 0.0
        seconds_mean = w.seconds_sum / w.episode_updates if had else 0.0
        self.window = SnapshotWindow()
        better_entropy = entropy < self.best_window_entropy
        better_return = had and return_mean > self.best_window_return
        better_length = had and seconds_mean > self.best_window_seconds
        self.best_window_entropy = min(self.best_window_entropy, entropy)
        if had:
            self.best_window_return = max(self.best_window_return, return_mean)
            self.best_window_seconds = max(self.best_window_seconds, seconds_mean)
        if not (better_entropy or better_return or better_length):
            print(f"update {self.update_count}: no snapshot, window entropy {entropy:.3f} return {return_mean:.2f} "
                  f"length {seconds_mean:.3f}s improved on none of the bests", flush=True)
            return
        target = Path(f"{self.checkpoint}.u{self.update_count}")
        improved = " ".join(n for n, b in (("entropy", better_entropy), ("return", better_return),
                                           ("length", better_length)) if b)
        saved = {"update": self.update_count,
                 "reason": f"snapshot every {interval} updates, kept because a window mean improved",
                 "window": f"updates {self.update_count - n + 1}-{self.update_count}", "improved": improved,
                 "return_mean": return_mean, "episode_seconds_mean": seconds_mean, "entropy": entropy}
        self.save_checkpoint()
        copy_checkpoint(self.checkpoint, target, saved)
        print(f"update {self.update_count}: wrote {target} ({improved} improved)", flush=True)

    def maybe_best(self, episodes: EpisodeStats) -> None:
        """Keep a .best_return copy when this update's mean return is the best of the run.

        Args:
            episodes: The training robots' episodes that ended.
        """
        if episodes.count <= 0:
            return
        if episodes.return_mean > self.best_return:
            self.best_return = episodes.return_mean
            self.write_best(".best_return", episodes, "highest mean return of any single update in this run")

    def write_best(self, suffix: str, episodes: EpisodeStats, reason: str) -> None:
        """Copy the current checkpoint to a best copy, with why it was kept and a status file.

        Args:
            suffix: The copy's suffix, e.g. ".best_return".
            episodes: The episodes that made it the best.
            reason: Why it was kept, for its metadata.
        """
        target = Path(f"{self.checkpoint}{suffix}")
        saved = {"update": self.update_count, "reason": reason, "return_mean": episodes.return_mean,
                 "episode_seconds_mean": episodes.seconds_mean, "episodes": episodes.count}
        self.save_checkpoint()
        copy_checkpoint(self.checkpoint, target, saved)
        Path(f"{target}.status").write_text(
            f"update={self.update_count}\nreturn_mean={episodes.return_mean}\n"
            f"episode_seconds_mean={episodes.seconds_mean}\nepisodes={episodes.count}\n")


def copy_atomically(source: str | Path, target: str | Path) -> None:
    """Copy a file to a temporary name, then rename it into place.

    A crash during the copy leaves the previous target intact.

    Args:
        source: The file to copy.
        target: Where to copy it.
    """
    temporary = f"{target}.tmp"
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)


def copy_checkpoint(source: Path, target: Path, saved: dict[str, Any]) -> None:
    """Copy a checkpoint with its optimizer, metadata and settings files, recording why it was kept.

    Args:
        source: The checkpoint to copy.
        target: The copy's path.
        saved: Why and when it was kept, stored under "saved" in the copy's metadata.
    """
    copy_atomically(source, target)
    for suffix in (".optim", ".metadata.json", ".config.json"):
        origin = Path(f"{source}{suffix}")
        if origin.exists():
            copy_atomically(origin, f"{target}{suffix}")
    metadata = metadata_path(target)
    data = json.loads(metadata.read_text()) if metadata.exists() else {}
    data["saved"] = saved
    metadata.write_text(json.dumps(data, indent=2) + "\n")


def write_status(checkpoint: Path, update: int, episodes: EpisodeStats, stats: LearnStats, env: Env) -> None:
    """Write the checkpoint's .status file: the update it holds and its latest statistics.

    Args:
        checkpoint: The checkpoint path.
        update: The update the checkpoint holds.
        episodes: That update's training episodes.
        stats: That update's learner statistics.
        env: The environment, for the push scale.
    """
    Path(f"{checkpoint}.status").write_text(
        f"update={update}\nepisodes={episodes.count}\npolicy_loss={stats.policy_loss}\n"
        f"value_loss={stats.value_loss}\nentropy={stats.entropy}\n"
        f"explained_variance={stats.explained_variance}\npush_scale={env.push_scale}\n")


def copy_metrics_history(resume_from: Path, checkpoint: Path, update: int) -> None:
    """Start the new run's metrics CSV with the resumed run's rows up to the resume point.

    Rows are rewritten in the current columns; columns they lack stay empty.

    Args:
        resume_from: The checkpoint being resumed.
        checkpoint: The new run's checkpoint path.
        update: The update training resumes from.
    """
    target = Path(f"{checkpoint}.metrics.csv")
    for source in (Path(f"{resume_from}.metrics.csv"), Path(f"{checkpoint_family(resume_from)}.metrics.csv")):
        if not source.exists():
            continue
        lines = source.read_text().splitlines()
        if not lines:
            continue
        old_header = lines[0].split(",")
        header = metrics_header()
        rows = []
        for line in lines[1:]:
            fields = line.split(",")
            values = dict(zip(old_header, fields, strict=False))
            try:
                if int(values.get("update", "0")) > update:
                    continue
            except ValueError:
                continue
            rows.append(",".join(values.get(name, "") for name in header))
        target.write_text(",".join(header) + "\n" + "".join(row + "\n" for row in rows))
        return


def env_summary(env: Env) -> str:
    """One line describing the run, printed when training starts.

    Args:
        env: The training environment.

    Returns:
        The summary.
    """
    c = env.config
    r = env.robot
    return (f"WarpCub: {env.num_envs} iCubs on {env.device} ({int(env.evaluator.sum())} evaluators), "
            f"{len(r.joint_names)} torque-controlled joints, {r.body_weight / r.gravity:.2f} kg, "
            f"physics {env.dt * 1000:.1f} ms, "
            f"episodes {c.max_episode_seconds:g} s, observation {env.obs_size}, FastSAC, "
            f"reference pose root height {r.reference_pose_root_height:.4f} m")


def main() -> None:
    """Parse the command line and train."""
    parser = argparse.ArgumentParser(description="Train the iCub walking policy on the GPU with MuJoCo Warp.")
    parser.add_argument("--config", metavar="FILE.json",
                        help="settings file, e.g. in config/user/; missing settings keep their default "
                             "(without --config: the defaults)")
    parser.add_argument("--checkpoint", default="checkpoints/icub.pt",
                        help="where to write the run (default %(default)s); an existing checkpoint is never "
                             "overwritten, the run takes the next free _2, _3 name instead")
    parser.add_argument("--resume", action="store_true", help="continue training from --checkpoint")
    args = parser.parse_args()
    config = load_config(args.config)
    requested = Path(args.checkpoint)
    if not requested.is_absolute():
        requested = REPOSITORY / requested
    requested.parent.mkdir(parents=True, exist_ok=True)
    resume_from = requested if args.resume and requested.is_file() else None
    if args.resume and not requested.is_file():
        print(f"--resume was given but there is no WarpCub checkpoint at {requested}, so this run starts from "
              "scratch.", flush=True)
    checkpoint = get_unused_checkpoint_path(requested)
    if checkpoint != checkpoint_family(requested) or (resume_from and checkpoint != requested):
        print(f"Writing this run to {checkpoint}; {requested} already exists and is left untouched"
              + (", resuming from it." if resume_from else "."), flush=True)
    write_run_metadata(checkpoint, resume_from, config)
    print(f"Settings saved to {config_path(checkpoint)}, run history to {metadata_path(checkpoint)}", flush=True)
    torch.manual_seed(int(config.seed))
    Trainer(config, checkpoint, resume_from).run()


if __name__ == "__main__":
    main()
