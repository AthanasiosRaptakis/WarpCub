"""FastSAC: soft actor-critic for thousands of simulated robots on one GPU.

Follows the FastSAC recipe of "Learning Sim-to-Real Humanoid Locomotion in 15 Minutes"
(https://arxiv.org/abs/2512.01996), which builds on FastTD3 (Seo et al., 2025, https://arxiv.org/abs/2505.22642):
  - distributional critics, C51 (Bellemare et al., 2017, https://arxiv.org/abs/1707.06887): each critic predicts
    probabilities over sac_atoms fixed returns between sac_value_min and sac_value_max, and targets are projected back
    onto them (project); the target averages the two critics instead of taking the smaller one
  - a tanh-squashed Gaussian policy with an auto-tuned entropy temperature, SAC (Haarnoja et al., 2018,
    https://arxiv.org/abs/1801.01290), its standard deviation capped at sac_max_std
  - LayerNorm after every hidden layer, running observation normalization, large batches (sac_batch_size), many
    gradient steps per update (sac_gradient_steps), torch.compile and bf16
  - left-right symmetry augmentation (Mittal et al., 2024, https://arxiv.org/abs/2403.04359): every transition is
    also stored mirrored (Env.mirror_matrices)

Where this differs from the paper:
  - exploration with colored (pink) noise, one sequence per robot (NoiseStreams), instead of fresh white noise every
    step: "Pink Noise Is All You Need" (Eberhard et al., 2023, https://iclr.cc/virtual/2023/poster/11515)
  - the actor and the temperature are trained only every sac_policy_frequency critic steps, like TD3's delayed policy
    updates (Fujimoto et al., 2018, https://arxiv.org/abs/1802.09477); the paper trains them every step
"""
import math
import os
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import torch
from torch import nn

from warpcub.config import Config

MIN_LOG_STD = -5.0
OBSERVATION_CLIP = 10.0
TransitionBatch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
ACTIVATIONS = {"silu": nn.SiLU, "tanh": nn.Tanh}


def trunk(input_size: int, hidden: list[int], activation: str) -> nn.Sequential:
    """Build the hidden layers shared by the actor and critic networks.

    Each hidden layer is Linear, LayerNorm and the activation.

    Args:
        input_size: Size of the network's input.
        hidden: Width of each hidden layer.
        activation: "silu" or "tanh".

    Returns:
        The layers, as one module.
    """
    layers = [layer for width, size in pairwise([input_size, *hidden])
              for layer in (nn.Linear(width, size), nn.LayerNorm(size), ACTIVATIONS[activation]())]
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """The policy network: a mean and a raw log standard deviation per action."""
    def __init__(self, state_size: int, action_size: int, hidden: list[int], activation: str) -> None:
        """Build the network.

        Args:
            state_size: Size of the (normalized) observation.
            action_size: Number of actions.
            hidden: Width of each hidden layer.
            activation: "silu" or "tanh".
        """
        super().__init__()
        self.trunk = trunk(state_size, hidden, activation)
        self.mean = nn.Linear(hidden[-1], action_size)
        self.log_std = nn.Linear(hidden[-1], action_size)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate the policy.

        Args:
            state: Normalized observations, [batch, state_size].

        Returns:
            The action means and the raw log standard deviations squashed to [-1, 1] (mapped by mean_and_log_std).
        """
        features: torch.Tensor = self.trunk(state)
        return self.mean(features), torch.tanh(self.log_std(features))


class Critic(nn.Module):
    """A distributional critic: logits over the fixed return atoms for an observation and action."""
    def __init__(self, input_size: int, atoms: int, hidden: list[int], activation: str) -> None:
        """Build the network.

        Args:
            input_size: Size of the observation plus the action.
            atoms: Number of return atoms.
            hidden: Width of each hidden layer.
            activation: "silu" or "tanh".
        """
        super().__init__()
        self.trunk = trunk(input_size, hidden, activation)
        self.head = nn.Linear(hidden[-1], atoms)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Evaluate the critic.

        Args:
            state: Normalized observations, [batch, state_size].
            action: Actions, [batch, action_size].

        Returns:
            Logits over the return atoms, [batch, atoms].
        """
        logits: torch.Tensor = self.head(self.trunk(torch.cat((state, action), -1)))
        return logits


class RunningNormalizer:
    """Running mean and variance of the observations, kept in float64, used to normalize them."""
    def __init__(self, size: int, device: torch.device | str) -> None:
        """Start from mean 0 and variance 1.

        Args:
            size: Size of an observation.
            device: Where to keep the statistics.
        """
        self.mean = torch.zeros(size, dtype=torch.float64, device=device)
        self.var = torch.ones(size, dtype=torch.float64, device=device)
        self.count: float = 1e-4
        self.refresh()

    def update(self, batch: torch.Tensor) -> None:
        """Merge a batch of observations into the running statistics.

        Args:
            batch: Observations, [batch, size].
        """
        batch = batch.double()
        count = batch.shape[0]
        batch_mean = batch.mean(0)
        batch_var = batch.var(0, unbiased=False)
        total = self.count + count
        delta = batch_mean - self.mean
        new_mean = self.mean + delta * (count / total)
        m2 = self.var * self.count + batch_var * count + delta * delta * (self.count * count / total)
        self.mean = new_mean
        self.var = m2 / total
        self.count = total
        self.refresh()

    def refresh(self) -> None:
        """Recompute the float32 copies used by normalize after the statistics changed."""
        self.mean32 = self.mean.float()
        self.scale32 = (1.0 / torch.sqrt(self.var + 1e-8)).float()

    def normalize(self, batch: torch.Tensor) -> torch.Tensor:
        """Normalize observations with the running statistics, clipped to +-OBSERVATION_CLIP.

        Args:
            batch: Observations, [batch, size].

        Returns:
            The normalized observations, float32.
        """
        return ((batch.float() - self.mean32) * self.scale32).clamp(-OBSERVATION_CLIP, OBSERVATION_CLIP)

    def state_dict(self) -> dict[str, Any]:
        """The statistics, for saving.

        Returns:
            The mean, variance and sample count.
        """
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, stored: dict[str, Any]) -> None:
        """Restore saved statistics.

        Args:
            stored: What state_dict returned.
        """
        self.mean = stored["mean"].to(self.mean.device)
        self.var = stored["var"].to(self.var.device)
        self.count = float(stored["count"])
        self.refresh()


def colored_noise(count: int, action_size: int, length: int, color: float, device: torch.device | str,
                  generator: torch.Generator | None = None, chunk: int = 512) -> torch.Tensor:
    """Generate colored noise sequences: 1/f^color noise, normalized to unit standard deviation.

    Args:
        count: Number of sequences (robots).
        action_size: Number of independent channels per sequence.
        length: Steps per sequence.
        color: The exponent: 0 is white noise, 1 pink, 2 red.
        device: Where to generate it.
        generator: Random number generator, or None for torch's global one.
        chunk: Sequences generated per FFT batch, to limit memory.

    Returns:
        The noise, [count, length, action_size].
    """
    bins = length // 2 + 1
    frequency = torch.arange(bins, dtype=torch.float32, device=device) / length
    frequency[0] = frequency[1] if bins > 1 else 1.0
    scale = frequency.pow(-color / 2.0)
    output = torch.empty((count, length, action_size), dtype=torch.float32, device=device)
    for start in range(0, count, chunk):
        size = min(chunk, count - start)
        real = torch.randn((size, action_size, bins), device=device, generator=generator) * scale
        imaginary = torch.randn((size, action_size, bins), device=device, generator=generator) * scale
        sequence = torch.fft.irfft(torch.complex(real, imaginary), n=length, dim=-1)
        sequence = sequence / (sequence.std(-1, unbiased=True, keepdim=True) + 1e-12)
        output[start:start + size] = sequence.transpose(1, 2)
    return output


class NoiseStreams:
    """One colored-noise sequence per robot, read one step at a time and regenerated when used up."""
    def __init__(self, count: int, action_size: int, length: int, color: float, device: torch.device | str,
                 generator: torch.Generator | None) -> None:
        """Generate the first sequences.

        Args:
            count: Number of robots.
            action_size: Number of actions.
            length: Steps per sequence (at least 2).
            color: The noise exponent (see colored_noise).
            device: Where to keep the sequences.
            generator: Random number generator, or None for torch's global one.
        """
        self.count = count
        self.action_size = action_size
        self.length = max(2, int(length))
        self.color = color
        self.device = device
        self.generator = generator
        self.sequences = colored_noise(count, action_size, self.length, color, device, generator)
        self.cursor = torch.zeros(count, dtype=torch.long, device=device)

    def next(self, ids: torch.Tensor) -> torch.Tensor:
        """The next noise step of the given robots.

        Args:
            ids: Robot indices.

        Returns:
            One noise row per robot, [len(ids), action_size].
        """
        exhausted = ids[self.cursor[ids] >= self.length]
        if exhausted.numel() > 0:
            self.sequences[exhausted] = colored_noise(
                exhausted.numel(), self.action_size, self.length, self.color, self.device, self.generator)
            self.cursor[exhausted] = 0
        rows = self.sequences[ids, self.cursor[ids]]
        self.cursor[ids] += 1
        return rows


@dataclass
class LearnStats:
    """What one call of FastSac.learn reports for the training log.

    Attributes:
        learning_rate: The optimizers' learning rate.
        possible_gradient_steps: Gradient steps per update in the settings.
        temperature: The entropy temperature alpha.
        gradient_steps: Gradient steps actually taken (0 while the replay buffer is still filling).
        policy_loss: Mean actor loss.
        value_loss: Mean critic loss.
        entropy: Mean policy entropy estimate.
        explained_variance: How well the critics predict their targets on the last batch (1 is perfect).
    """
    learning_rate: float
    possible_gradient_steps: int
    temperature: float
    gradient_steps: int = 0
    policy_loss: float = 0.0
    value_loss: float = 0.0
    entropy: float = 0.0
    explained_variance: float = 0.0


def save_atomically(data: dict[str, Any], path: str) -> None:
    """Save with torch.save to a temporary file, then rename it into place.

    A crash during the write leaves the previous file intact.

    Args:
        data: What to save.
        path: The target file.
    """
    temporary = f"{path}.tmp"
    torch.save(data, temporary)
    os.replace(temporary, path)


class FastSac:
    """The FastSAC learner: actor, two critics with target copies, entropy temperature and replay buffer."""
    def __init__(self, state_size: int, action_size: int, config: Config, device: torch.device | str, num_envs: int,
                 mirror: tuple[torch.Tensor, torch.Tensor] | None = None,
                 generator: torch.Generator | None = None) -> None:
        """Build the networks and optimizers from the settings.

        The replay buffer is created on the first store(), so playback and tests don't allocate it.

        Args:
            state_size: Size of an observation.
            action_size: Number of actions.
            config: The settings; uses the sac_* settings, activation, gamma and the noise settings.
            device: Where to train.
            num_envs: Number of robots, for the per-robot noise streams.
            mirror: The (transposed) observation and action mirror matrices, or None to store transitions only as
                recorded.
            generator: Random number generator for exploration and batch sampling.
        """
        self.state_size = state_size
        self.action_size = action_size
        self.device = device
        self.generator = generator
        self.atoms = int(config.sac_atoms)
        self.value_min = float(config.sac_value_min)
        self.value_max = float(config.sac_value_max)
        self.actor_hidden = [int(v) for v in str(config.sac_actor_hidden).split(",")]
        self.critic_hidden = [int(v) for v in str(config.sac_critic_hidden).split(",")]
        self.activation = config.activation
        self.gamma = float(config.gamma)
        self.tau = float(config.sac_tau)
        self.target_entropy = float(config.sac_target_entropy)
        self.max_std = float(config.sac_max_std)
        self.batch_size = int(config.sac_batch_size)
        self.buffer_size = max(1, int(config.sac_buffer_size))
        self.gradient_steps = int(config.sac_gradient_steps)
        self.learning_rate = float(config.sac_learning_rate)
        self.noise_color = float(config.noise_color)
        self.actor = Actor(state_size, action_size, self.actor_hidden, self.activation).to(device)
        def make_critic() -> Critic:
            return Critic(state_size + action_size, self.atoms, self.critic_hidden, self.activation).to(device)

        self.critic1, self.critic2 = make_critic(), make_critic()
        self.target1, self.target2 = make_critic(), make_critic()
        self.target1.load_state_dict(self.critic1.state_dict())
        self.target2.load_state_dict(self.critic2.state_dict())
        self.critic_parameters: list[torch.Tensor] = [*self.critic1.parameters(), *self.critic2.parameters()]
        self.target_parameters: list[torch.Tensor] = [*self.target1.parameters(), *self.target2.parameters()]
        for parameter in self.target_parameters:
            parameter.requires_grad_(False)
        self.log_alpha = torch.full((1,), math.log(float(config.sac_initial_temperature)), device=device,
                                    requires_grad=True)
        self.support = torch.linspace(self.value_min, self.value_max, self.atoms, device=device)
        betas = (0.9, 0.95)
        decay = float(config.sac_weight_decay)
        fused = torch.device(device).type == "cuda"
        self.actor_optimizer = torch.optim.AdamW(
            self.actor.parameters(), lr=self.learning_rate, betas=betas, weight_decay=decay, fused=fused)
        self.critic_optimizer = torch.optim.AdamW(
            self.critic_parameters, lr=self.learning_rate, betas=betas, weight_decay=decay, fused=fused)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.learning_rate, betas=betas, fused=fused)
        self.amp = bool(config.sac_amp)
        self.policy_frequency = max(1, int(config.sac_policy_frequency))
        self.critic_step_fn = torch.compile(self.critic_step) if config.sac_compile else self.critic_step
        self.actor_step_fn = torch.compile(self.actor_step) if config.sac_compile else self.actor_step
        self.normalizer = RunningNormalizer(state_size, device)
        self.mirror_state: torch.Tensor | None = None
        self.mirror_action: torch.Tensor | None = None
        if mirror is not None:
            self.mirror_state = mirror[0].to(device)
            self.mirror_action = mirror[1].to(device)
        self.buffer: dict[str, torch.Tensor] | None = None
        self.cursor = 0
        self.filled = 0
        self.update_count = 0
        self.trained_seconds = 0.0
        self.noise = (NoiseStreams(num_envs, action_size, config.noise_sequence_length, self.noise_color, device,
                                   generator) if self.noise_color > 0 else None)

    def mean_and_log_std(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The policy's action means and log standard deviations.

        Args:
            states: Normalized observations.

        Returns:
            The means, and the log standard deviations mapped into [MIN_LOG_STD, log(sac_max_std)].
        """
        mean, raw = self.actor(states)
        max_log_std = math.log(self.max_std)
        return mean, MIN_LOG_STD + 0.5 * (max_log_std - MIN_LOG_STD) * (raw + 1.0)

    def sample(self, states: torch.Tensor, ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample tanh-squashed actions and their log probabilities.

        Args:
            states: Normalized observations.
            ids: Robot indices for colored noise while exploring, or None for fresh white noise (learning).

        Returns:
            The actions in [-1, 1] and their log probabilities.
        """
        mean, log_std = self.mean_and_log_std(states)
        mean, log_std = mean.float(), log_std.float()
        if ids is not None and self.noise is not None:
            noise = self.noise.next(ids)
        else:
            noise = torch.randn(mean.shape, device=mean.device, generator=self.generator if ids is not None else None)
        pre = mean + log_std.exp() * noise
        log_prob = (-0.5 * noise * noise - log_std - 0.5 * math.log(2 * math.pi)).sum(-1) - \
            (2.0 * (math.log(2.0) - pre - torch.nn.functional.softplus(-2.0 * pre))).sum(-1)
        return torch.tanh(pre), log_prob

    @torch.no_grad()
    def explore(self, states: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Exploration actions for collecting experience.

        Args:
            states: Raw observations of the training robots.
            ids: Their robot indices, for their noise streams.

        Returns:
            The actions in [-1, 1].
        """
        return self.sample(self.normalizer.normalize(states), ids)[0]

    @torch.no_grad()
    def act_deterministic(self, states: torch.Tensor) -> torch.Tensor:
        """The policy's mean actions, without noise (evaluation, playback, tests).

        Args:
            states: Raw observations.

        Returns:
            The actions in [-1, 1].
        """
        return torch.tanh(self.mean_and_log_std(self.normalizer.normalize(states))[0])

    def expected_value(self, logits: torch.Tensor) -> torch.Tensor:
        """The expected return of distributional critic outputs.

        Args:
            logits: Logits over the return atoms.

        Returns:
            The expected returns.
        """
        return (torch.softmax(logits, -1) * self.support).sum(-1)

    def project(self, target_support: torch.Tensor, probabilities: torch.Tensor) -> torch.Tensor:
        """Project a return distribution on shifted atoms back onto the fixed atoms (C51).

        Args:
            target_support: The shifted atom positions, [batch, atoms].
            probabilities: Their probabilities, [batch, atoms].

        Returns:
            The probabilities on the fixed atoms, [batch, atoms].
        """
        delta = (self.value_max - self.value_min) / (self.atoms - 1)
        clamped = target_support.clamp(self.value_min, self.value_max)
        position = ((clamped - self.value_min) / delta).clamp(0.0, self.atoms - 1)
        lower = position.floor()
        upper = position.ceil()
        lower_weight = upper - position + (upper == lower).float()
        upper_weight = position - lower
        projected = torch.zeros_like(probabilities)
        projected.scatter_add_(-1, lower.long(), probabilities * lower_weight)
        projected.scatter_add_(-1, upper.long(), probabilities * upper_weight)
        return projected

    def store(self, states: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, next_states: torch.Tensor,
              terminals: torch.Tensor) -> None:
        """Add transitions to the replay buffer, mirrored copies too, and update the normalizer.

        Args:
            states: Observations before each action.
            actions: The actions taken.
            rewards: The rewards received.
            next_states: Observations after each action.
            terminals: 1 where the robot fell (no bootstrapping), else 0.
        """
        if states.shape[0] == 0:
            return
        if self.mirror_state is not None and self.mirror_action is not None:
            states = torch.cat((states, (states.double() @ self.mirror_state).to(states.dtype)))
            next_states = torch.cat((next_states, (next_states.double() @ self.mirror_state).to(next_states.dtype)))
            actions = torch.cat((actions, (actions.double() @ self.mirror_action).to(actions.dtype)))
            rewards = torch.cat((rewards, rewards))
            terminals = torch.cat((terminals, terminals))
        self.normalizer.update(states)
        if self.buffer is None:
            self.buffer = {
                "states": torch.zeros(self.buffer_size, self.state_size, device=self.device, dtype=torch.float32),
                "next_states": torch.zeros(self.buffer_size, self.state_size, device=self.device, dtype=torch.float32),
                "actions": torch.zeros(self.buffer_size, self.action_size, device=self.device, dtype=torch.float32),
                "rewards": torch.zeros(self.buffer_size, device=self.device, dtype=torch.float32),
                "terminals": torch.zeros(self.buffer_size, device=self.device, dtype=torch.float32),
            }
        rows = {"states": states, "next_states": next_states, "actions": actions, "rewards": rewards,
                "terminals": terminals}
        count = states.shape[0]
        written = 0
        while written < count:
            chunk = min(count - written, self.buffer_size - self.cursor)
            for key, value in rows.items():
                self.buffer[key][self.cursor:self.cursor + chunk] = value[written:written + chunk].float()
            self.cursor = (self.cursor + chunk) % self.buffer_size
            written += chunk
        self.filled = min(self.buffer_size, self.filled + count)

    def autocast(self) -> torch.autocast:
        """The bf16 autocast context used for the networks.

        Returns:
            The context, enabled by sac_amp.
        """
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp)

    def target_distribution(self, rewards: torch.Tensor, next_states: torch.Tensor,
                            terminals: torch.Tensor) -> torch.Tensor:
        """The critics' target distribution: reward plus the discounted soft value of the next state.

        Args:
            rewards: Rewards.
            next_states: Normalized next observations.
            terminals: 1 where the episode ended in a fall.

        Returns:
            The target probabilities on the fixed atoms.
        """
        with torch.no_grad():
            with self.autocast():
                next_actions, next_log_probs = self.sample(next_states)
                logits1 = self.target1(next_states, next_actions)
                logits2 = self.target2(next_states, next_actions)
            probabilities = 0.5 * (torch.softmax(logits1.float(), -1) + torch.softmax(logits2.float(), -1))
            alpha = self.log_alpha.detach().exp()
            target_support = rewards.unsqueeze(-1) + self.gamma * (1.0 - terminals).unsqueeze(-1) * \
                (self.support.unsqueeze(0) - alpha * next_log_probs.float().unsqueeze(-1))
            return self.project(target_support, probabilities)

    def critic_step(self, states: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, next_states: torch.Tensor,
                    terminals: torch.Tensor) -> torch.Tensor:
        """One gradient step of both critics towards the target distribution.

        Args:
            states: Normalized observations.
            actions: Actions taken.
            rewards: Rewards.
            next_states: Normalized next observations.
            terminals: 1 where the episode ended in a fall.

        Returns:
            The summed cross-entropy loss of both critics.
        """
        target = self.target_distribution(rewards, next_states, terminals)
        with self.autocast():
            logits1 = self.critic1(states, actions)
            logits2 = self.critic2(states, actions)
        loss = -(target * torch.log_softmax(logits1.float(), -1)).sum(-1).mean() - \
            (target * torch.log_softmax(logits2.float(), -1)).sum(-1).mean()
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_optimizer.step()
        return loss.detach()

    def frozen(self, critic: Critic, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Evaluate a critic without its parameters receiving gradients.

        Args:
            critic: The critic.
            states: Normalized observations.
            actions: Actions (gradients flow back through them).

        Returns:
            The critic's logits.
        """
        parameters = {name: p.detach() for name, p in critic.named_parameters()}
        logits: torch.Tensor = torch.func.functional_call(critic, parameters, (states, actions))
        return logits

    def actor_step(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One gradient step of the actor and of the entropy temperature.

        Args:
            states: Normalized observations.

        Returns:
            The actor loss and the mean log probability of the sampled actions.
        """
        with self.autocast():
            new_actions, log_probs = self.sample(states)
            logits1 = self.frozen(self.critic1, states, new_actions)
            logits2 = self.frozen(self.critic2, states, new_actions)
        q_value = 0.5 * (self.expected_value(logits1.float()) + self.expected_value(logits2.float()))
        alpha = self.log_alpha.detach().exp()
        actor_loss = (alpha * log_probs - q_value).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        alpha_loss = -(self.log_alpha * (log_probs.detach() + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()
        return actor_loss.detach(), log_probs.detach().mean()

    def soft_update(self) -> None:
        """Move the target critics a fraction sac_tau towards the critics."""
        with torch.no_grad():
            torch._foreach_lerp_(self.target_parameters, self.critic_parameters, self.tau)

    def batch(self, indices: torch.Tensor) -> TransitionBatch:
        """Read transitions from the replay buffer, with normalized observations.

        Args:
            indices: Buffer rows.

        Returns:
            The states, actions, rewards, next states and terminals.
        """
        buffer = self.buffer
        assert buffer is not None, "batch() before the first store()"
        return (self.normalizer.normalize(buffer["states"][indices]), buffer["actions"][indices],
                buffer["rewards"][indices], self.normalizer.normalize(buffer["next_states"][indices]),
                buffer["terminals"][indices])

    def learn(self, rollout: dict[str, torch.Tensor]) -> LearnStats:
        """Store a rollout and run sac_gradient_steps gradient steps on random batches.

        Args:
            rollout: The collected transitions: states, actions, rewards, next_states and terminals.

        Returns:
            The update's statistics.
        """
        self.store(rollout["states"], rollout["actions"], rollout["rewards"], rollout["next_states"],
                   rollout["terminals"])
        self.update_count += 1
        if self.filled < self.batch_size or self.gradient_steps <= 0:
            return LearnStats(self.learning_rate, self.gradient_steps, self.log_alpha.detach().exp().item())
        critic_sum = torch.zeros((), device=self.device)
        actor_sum = torch.zeros((), device=self.device)
        entropy_sum = torch.zeros((), device=self.device)
        actor_steps = 0
        indices = torch.randint(self.filled, (self.gradient_steps, self.batch_size), device=self.device,
                                generator=self.generator)
        for step in range(self.gradient_steps):
            states, actions, rewards, next_states, terminals = self.batch(indices[step])
            critic_sum += 0.5 * self.critic_step_fn(states, actions, rewards, next_states, terminals)
            if step % self.policy_frequency == self.policy_frequency - 1:
                actor_loss, mean_log_prob = self.actor_step_fn(states)
                actor_sum += actor_loss
                entropy_sum -= mean_log_prob
                actor_steps += 1
            self.soft_update()
        with torch.no_grad():
            states, actions, rewards, next_states, terminals = self.batch(indices[-1])
            target = self.target_distribution(rewards, next_states, terminals)
            with self.autocast():
                predicted = 0.5 * (self.expected_value(self.critic1(states, actions).float()) +
                                   self.expected_value(self.critic2(states, actions).float()))
            targeted = (target * self.support).sum(-1)
            explained = 1.0 - (targeted - predicted).var() / (targeted.var() + 1e-8)
        return LearnStats(
            learning_rate=self.learning_rate, possible_gradient_steps=self.gradient_steps,
            temperature=self.log_alpha.detach().exp().item(), gradient_steps=self.gradient_steps,
            policy_loss=float(actor_sum) / max(1, actor_steps), value_loss=float(critic_sum) / self.gradient_steps,
            entropy=float(entropy_sum) / max(1, actor_steps), explained_variance=float(explained))

    def architecture(self) -> dict[str, Any]:
        """The network settings a checkpoint must match.

        Returns:
            The atoms, layer sizes, activation and return range.
        """
        return {"atoms": self.atoms, "actor_hidden": self.actor_hidden, "critic_hidden": self.critic_hidden,
                "activation": self.activation, "value_min": self.value_min, "value_max": self.value_max}

    def save(self, path: str, extra: dict[str, Any]) -> None:
        """Save the networks, temperature and normalizer, and the optimizer state to path.optim.

        Args:
            path: The checkpoint file.
            extra: Additional state to store, e.g. the curriculum.
        """
        save_atomically({
            "algorithm": "fast_sac", "architecture": self.architecture(),
            "state_size": self.state_size, "action_size": self.action_size,
            "actor": self.actor.state_dict(),
            "critic1": self.critic1.state_dict(), "critic2": self.critic2.state_dict(),
            "target1": self.target1.state_dict(), "target2": self.target2.state_dict(),
            "log_alpha": self.log_alpha.detach(), "normalizer": self.normalizer.state_dict(),
            "update_count": self.update_count, "trained_seconds": self.trained_seconds, "extra": extra,
        }, path)
        save_atomically({
            "actor": self.actor_optimizer.state_dict(), "critic": self.critic_optimizer.state_dict(),
            "alpha": self.alpha_optimizer.state_dict(),
        }, f"{path}.optim")

    def load(self, path: str, optimizers: bool = True) -> dict[str, Any]:
        """Load a checkpoint written by save.

        Args:
            path: The checkpoint file.
            optimizers: Also load the optimizer state from path.optim, if it exists.

        Returns:
            The extra state saved with it.

        Raises:
            RuntimeError: If the file is not a FastSAC checkpoint or its networks differ from this learner's.
        """
        stored = torch.load(path, map_location=self.device, weights_only=False)
        if stored.get("algorithm") != "fast_sac":
            raise RuntimeError(f"{path} is not a FastSAC checkpoint")
        if stored["architecture"] != self.architecture():
            raise RuntimeError(
                f"checkpoint {path} was trained with other FastSAC networks {stored['architecture']} "
                f"than this run builds {self.architecture()}")
        self.actor.load_state_dict(stored["actor"])
        self.critic1.load_state_dict(stored["critic1"])
        self.critic2.load_state_dict(stored["critic2"])
        self.target1.load_state_dict(stored["target1"])
        self.target2.load_state_dict(stored["target2"])
        with torch.no_grad():
            self.log_alpha.copy_(stored["log_alpha"])
        self.normalizer.load_state_dict(stored["normalizer"])
        self.update_count = int(stored.get("update_count", 0))
        self.trained_seconds = float(stored.get("trained_seconds", 0.0))
        if optimizers:
            try:
                optim = torch.load(f"{path}.optim", map_location=self.device, weights_only=False)
                self.actor_optimizer.load_state_dict(optim["actor"])
                self.critic_optimizer.load_state_dict(optim["critic"])
                self.alpha_optimizer.load_state_dict(optim["alpha"])
            except FileNotFoundError:
                pass
        extra: dict[str, Any] = stored.get("extra", {})
        return extra
