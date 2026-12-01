[![Video](https://img.youtube.com/vi/VlH94U0ONNg/maxresdefault.jpg)](https://www.youtube.com/watch?v=VlH94U0ONNg)

[![Video](https://img.youtube.com/vi/3-aKLtiO1uA/maxresdefault.jpg)](https://www.youtube.com/watch?v=3-aKLtiO1uA)

## Robot model

The robot used for this experiment is the iCub humanoid from [robotology/icub-models](https://github.com/robotology/icub-models) (Istituto Italiano di Tecnologia).The model does not belong to me and it is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Also the converted files in `src/warpcub/models/iCub/` are therefore also licensed under CC BY-SA 4.0. The original URDF was converted to MuJoCo (MJCF). The meshes for the graphics were converted to binary STL and a reference pose was added as the keyframe `reference_pose`. The reference pose is the "standing default pose" and is used to reset a robot in a default position(after an episode ends because of falling).

The model has 32 joints, all torque-controlled, a total mass of 52.5 kg and six six-axis force-torque sensors:
one in each leg and one under each of the four foot pads (front and rear of each foot). Training uses
`icub_training.xml`, which contains only the collision geometry. For testing and visualization`icub.xml` adds the visual meshes.

**Collisions - Model Simplification.** In order to increase the throuput during training, most collision shapes are simple boxes (32 of 42).The foot pads are also boxes. Only the leg links, which can touch each other and the floor, use the convex hulls of their meshes.  Each collision shape has a bitmask such that every leg shape collides with the floor and with every shape of the other leg, and within each leg the thigh collides with the ankle and the foot. The boxes of the pelvis, the upper body and the arms have the bitmask 0 and therefore no contacts.

![Robot model](report/figures/robot_model.png)

**Figure 1. Robot model in the reference pose.**

## Rewards

The reward function is inspired from the formulation of Thibault et al. [[1]][def]. At each control step $t$,
the reward is the sum of 26 weighted terms $r_i$, scaled by the simulation time step $\Delta t = 0.005$ s as proposed
by Rudin et al. [[2]][def]:

$$
r_t = \Delta t \sum_{i=1}^{26} r_i
$$

Each term $r_i$ includes its weight; terms with a negative weight act as penalties. All weights correspond to the
default configuration in `src/warpcub/config.py` and `config/default/default.json`, which were also used to train the policy for the demo.

### Notation

| Symbol | Description |
| --- | --- |
| $\dot x_{ref}, \dot\psi_{ref}$ | reference forward velocity and yaw rate; (joystick controls) |
| $\psi$ | yaw angle of the pelvis (base) |
| $\dot x_{base}, \dot y_{base}$ | forward and lateral velocity of the pelvis |
| $\dot\psi_{base}$ | yaw rate of the pelvis |
| $z_{chest}, \dot z_{chest}$ | height and vertical velocity of the chest |
| $\phi, \theta$ | roll and pitch angles of the chest (Euler angles) |
| $\omega_{x,chest}, \omega_{y,chest}$ | angular velocity of the chest about the world frame |
| $q, \dot q, \tau$ | joint angles, velocities and torques|
| $q_{ref}$ | joint angles of the reference pose |
| body, arms, hip yaw, torso | joint groups; the body comprises the legs, torso and neck, the arms comprise the shoulders, elbows and wrists |
| $\dot q_n$ | joint velocities at simulation step $n$; $\dot q_{n-1}$ and $\dot q_{n-2}$ are set to zero at a reset |
| $A_t$ | action at control step $t$, $A_t \in [-1, 1]^{32}$; the joint torques are $\tau = \tau_{max} A_t$ |
| $F_{z,left}, F_{z,right}$ | foot load, defined as the sum of the absolute normal forces measured by the force-torque sensors of the two foot pads (front rear) (sampled at 100 Hz) |
| $v_{left}, v_{right}$ | linear velocity of the pads of each foot |
| $z_{left}, z_{right}$ | height of the lowest pad of each foot |
| $t_{air}$ | time since the foot was last touching the ground; (force > 1 N) |

**Standing.** 
The robot is standing if the controls are $\lvert \dot x_{ref} \rvert < 0.05$ m/s and $\lvert \dot\psi_{ref} \rvert < 0.05$ rad/s with gait clock stoped at $T = 0$.

**Walking.** When the robot is walking the gait clock is active $T > 0$ and a constant gait_cycle = 1.8 s is used.

**Heading Control.** Heading commands are converted into yaw-rate commands by a proportional controller, following Rudin et al.
[[2]][def]. 

At each control step $t$, the heading error and the yaw-rate command are

at first I assume that the robot turns with $\dot\psi_{rate}$ = const during a physics step to generate a "target" heading trajectory:

$$
\psi_{target,t} = \psi_{target,t-1} + \dot\psi_{rate} \, \Delta t,
$$
Then the policy learns to turn so that the error becomes zero,
$$
e_t = (\psi_{target,t} - \psi_t) \in [-\pi, \pi), \qquad
\dot\psi_{ref,t} = \mathrm{clip}\big( \dot\psi_{rate} + K e_t, \, -0.3, \, 0.3 \big)
$$

with gain $K$ = 0.5 where $\psi_{target}$ denotes the target heading and $\dot\psi_{ref,t}$ is the "joystick - style" controll used as input to the actor network.

### Commands

During training, each robot samples one command at the beginning of an episode and keeps it until the episode
terminates;  With probability 0.2, the robot receives a standing command. Otherwise, the forward velocity and the heading change are sampled uniformly:

$$
\dot x_{ref} \sim U(0, \, 0.3) \text{ m/s}, \qquad \Delta\psi \sim U(-1, \, 1) \text{ rad}, \qquad
\psi_{target} = \psi_0 + \Delta\psi
$$

where $\psi_0$ denotes the pelvis yaw at the start of the command. The heading controller described above converts
$\psi_{target}$ into the yaw-rate command $\dot\psi_{ref}$. Sampled commands below the walking thresholds are treated
as standing.

### Gait timetable

The gait clock [[3]][def] is initialized with a random phase $\eta \sim U(0, 1)$ and has a period of
$T = 1.8$ s; for standing robots, $T = 0$ [[4]][def]. Each half cycle consists of a double-support phase of
duration $T_{ds} = 0.32 \cdot T/2 = 0.288$ s, followed by a single-support phase of duration
$T_{ss} = T/2 - T_{ds} = 0.612$ s. The clock time $t_c$ is defined as

$$
t_c = (t + \eta T) \bmod T
$$

where $t$ denotes the episode time. The set $D$ of feet that are scheduled to be in contact with the ground is then
given by

$$
D = \begin{cases}
\lbrace left, right \rbrace & 0 \le t_c < T_{ds} \\
\lbrace right \rbrace & T_{ds} \le t_c < T_{ds} + T_{ss} \quad \text{(left foot swings)} \\
\lbrace left, right \rbrace & T_{ds} + T_{ss} \le t_c < 2 T_{ds} + T_{ss} \\
\lbrace left \rbrace & 2 T_{ds} + T_{ss} \le t_c < T \quad \text{(right foot swings)}
\end{cases}
$$

For standing robots, $D = \lbrace left, right \rbrace$. $C$ denotes the set of feet in contact. When the contacts
are compared with the timetable, a foot that is scheduled to swing but has been airborne for less than 0.05 s is
still considered to be in contact:

$$
\tilde C = C \cup \big\lbrace f \notin C \cup D : t_{air,f} + \Delta t < 0.05 - \tfrac{\Delta t}{2} \big\rbrace
$$

The gait indicator functions are derived from $D$ and are zero for standing robots. $I_{stance}$ corresponds to the
indicator of Thibault et al. [[1]][def], which equals +1 during stance and −1 during swing. In
[[1]][def], $I_{flight}$ equals +1 during swing and −1 during stance, so that foot velocity is also rewarded
during swing; here, only the stance part is retained:

$$
I_{stance}(x_f) = \begin{cases} x_f & f \in D \\ -x_f & f \notin D \end{cases} \qquad
I_{flight}(x_f) = \begin{cases} x_f & f \in D \\ 0 & f \notin D \end{cases}
$$

### Rewards and penalties

The reward function consists of the following reward and penalty terms:

1. **Linear velocity tracking reward** [[2]][def], [[1]][def]:
   $r_1 = 200 \, e^{-((\dot x_{ref} - \dot x_{base})^2 + \dot y_{base}^2)/0.05}$
2. **Angular velocity tracking reward** [[2]][def], [[1]][def]:
   $r_2 = 60 \, e^{-(\dot\psi_{ref} - \dot\psi_{base})^2/0.25}$, where $\dot\psi_{ref}$ is the yaw-rate command
   of the previous step.
3. **Gait foot contact stance reward or penalty** [[5]][def], [[1]][def]:
   $r_3 = 0.05 \, (I_{stance}(\min(F_{z,left}, mg)) + I_{stance}(\min(F_{z,right}, mg)))$. The term rewards the load
   on feet scheduled for stance and penalizes the load on feet scheduled for swing.
4. **Gait foot flight velocity penalty** [[5]][def], [[1]][def]:
   $r_4 = -5 \, (I_{flight}(\tfrac12 \Sigma v_{left}^2) + I_{flight}(\tfrac12 \Sigma v_{right}^2))$, where
   $\Sigma v^2$ denotes the sum of the squared velocities of the two pads of the foot. Contrary to its name, the term
   penalizes the velocity of feet scheduled for stance and thereby suppresses foot slip.
5. **Gait phase reward** [[1]][def]: $r_5 = 15$, granted once per timetable phase at the step at which the
   contacts $\tilde C$ change to the new pattern $D$. The term is active only during walking and is not granted at
   the first step after a reset.
6. **Feet air time reward** [[2]][def]: $r_6 = 6000 \, \Sigma (t_{air} - 0.3)$, where the sum runs over the
   feet that touch down at the current step (in contact at the current step but not at the previous one). The term
   is inactive during standing, and steps shorter than 0.3 s yield negative values.
7. **Feet contact number reward** [[3]][def]: $r_7 = 60 \cdot \tfrac12 \, (s_{left} + s_{right})$, where
   $s_f = 1$ if the contact state of foot $f$ agrees with the timetable ($f \in \tilde C \iff f \in D$) and
   $s_f = -3$ otherwise.
8. **Swing height reward** [[6]][def], [[7]][def]:
   $r_8 = 30 \mathrm{clip}((z_{swing} - z_{stance})/0.06, \, 0, \, 1)$, where $z_{swing}$ and $z_{stance}$
   denote the heights of the lowest pads of the swing foot and the stance foot. The term is evaluated during the
   single-support phases of the timetable while the swing foot (the foot not in $D$) is airborne and the chest
   inclination satisfies $\sqrt{\phi^2 + \theta^2} \le 0.17$ rad. Once the swing foot has lifted off and touched down
   again, the term remains zero for the rest of the phase.
9. **Capture point reward** [[8]][def]: $r_9 = e^{-(\xi_x^2 + \xi_y^2)/0.6^2}$, where the capture point
   $\xi$ is defined below. The term is zero if no pad is loaded or if $e < 1$ mm.
10. **Linear z velocity penalty** [[1]][def]: $r_{10} = -2 \, \dot z_{chest}^2$
11. **Torso roll and pitch rate penalty** [[1]][def]: $r_{11} = -10 \, (\omega_{x,chest}^2 + \omega_{y,chest}^2)$
12. **Non-zero torso roll and pitch penalty** [[1]][def]: $r_{12} = -50 \, (\phi^2 + (\theta - 0.14)^2)$,
    where 0.14 rad is the target forward inclination of the chest.
13. **Head to torso projection penalty** [[1]][def]:
    $r_{13} = -2000 \, ((x^{chest}_{head})^2 + (y^{chest}_{head})^2)$
14. **Torso height penalty** [[1]][def]: $r_{14} = -200 \, (z_{chest} - 0.817461)^2$, where 0.817461 m is
    the target chest height.
15. **Torque penalization** [[1]][def]: $r_{15} = -2 \cdot 10^{-5} \, (\sqrt{\Sigma \tau^2} + \Sigma \lvert \tau \rvert)$
16. **Joint velocity penalty**: $r_{16} = -10^{-4} \, \Sigma \dot q^2$
17. **Joint acceleration penalty**: $r_{17} = -5 \cdot 10^{-6} \, \Sigma ((\dot q_n - \dot q_{n-1}) / \Delta t)^2$
18. **Joint jerk penalty**: $r_{18} = -9 \cdot 10^{-11} \, \Sigma ((\dot q_n - 2 \dot q_{n-1} + \dot q_{n-2}) / \Delta t^2)^2$
19. **Pose bias penalty** [[1]][def]: $r_{19} = -15 \, \Sigma_{body} (q - q_{ref})^2$
20. **Arm pose penalty**: $r_{20} = -2.5 \, \Sigma_{arms} (q - q_{ref})^2$
21. **Hip yaw penalty**: $r_{21} = -100 \, \Sigma_{hip\ yaw} (q - q_{ref})^2$
22. **Waist penalty**: $r_{22} = -100 \, \Sigma_{torso} (q - q_{ref})^2$
23. **Stand still no motion penalty** [[1]][def]: $r_{23} = -22 \, \Sigma_{body} \lvert q - q_{ref} \rvert$,
    applied only to standing robots.
24. **Arm stand still penalty**: $r_{24} = -0.2 \, \Sigma_{arms} \lvert q - q_{ref} \rvert$, applied at all times.
25. **Swing height penalty**: $r_{25} = -2000 \, (z_{air} - z_{ground} - 0.06)^2$, applied when exactly one foot is
    in contact, where $z_{air}$ and $z_{ground}$ denote the heights of the lowest pads of the airborne and the
    supporting foot.
26. **Early termination penalty** [[1]][def]: $r_{26} = -1$, applied when the chest height falls below
    0.6 m or the chest inclination exceeds 0.6 rad; the episode is then terminated.

The following terms are implemented but disabled (weight zero):

- **Action rate penalization** [[1]][def]: $\Sigma (A_t - A_{t-1})^2$
- **Velocity rate penalty** [[1]][def]:
  $\Sigma (\dot q_n - \dot q_{n-1})^2 + \Sigma (\dot q_n - 2 \dot q_{n-1} + \dot q_{n-2})^2$
- **High foot contact penalty** [[1]][def]: $\max(F_{z,left} - 1500, 0) + \max(F_{z,right} - 1500, 0)$
- **Alive bonus**: a constant reward per step.

Terms 3, 4, 6 and 7 can take negative values and therefore also act as penalties.

**Capture point.** The support centre $x_{sup}$ is the load-weighted centre of the loaded pads [[22]][def], i.e. the pads with
a normal force $F_p > 5$ N, located at $x_p$; $e$ denotes the horizontal distance from $x_{sup}$ to the farthest
loaded pad. The capture point $\xi$ is expressed relative to $x_{sup}$ and normalized by $e$, using the pendulum time
constant $T_p$, which is set to zero if the centre of mass lies less than 1 mm above $x_{sup}$:

$$
x_{sup} = \frac{\Sigma_{loaded} F_p x_p}{\Sigma_{loaded} F_p}, \qquad
e = \max_{loaded} \lVert x_{p,xy} - x_{sup,xy} \rVert, \qquad
T_p = \sqrt{\frac{z_{com} - z_{sup}}{g}}, \qquad
\xi = \frac{x_{com,xy} - x_{sup,xy} + T_p \, \dot x_{com,xy}}{e}
$$

The tracking widths 0.05 and 0.25 divide the squared error directly, as in Rudin et al. [[2]][def], and
therefore correspond to variances with units of m²/s² and rad²/s²; the width 0.6 of the capture point reward is
squared in the exponent.

### Configuration

The configuration parameters associated with each term are listed in the following table.

| $r_i$ | `TERMS` name | Settings | Values |
| --- | --- | --- | --- |
| 1 | `linear_velocity` | `linear_velocity_weight`, `tracking_sigma` | 200.0, 0.05 |
| 2 | `angular_velocity` | `angular_velocity_weight`, `angular_tracking_sigma` | 60.0, 0.25 |
| 3 | `stance` | `stance_weight` | 0.05 |
| 4 | `flight` | `flight_weight` | 5.0 |
| 5 | `phase_change` | `phase_change_weight` | 15.0 |
| 6 | `feet_air_time` | `feet_air_time_weight`, `feet_air_time_threshold` | 6000.0, 0.3 |
| 7 | `feet_contact_number` | `feet_contact_number_weight`, `feet_contact_number_mismatch` | 60.0, -3.0 |
| 8 | `swing_height` | `swing_height_weight`, `swing_height_target`, `swing_height_max_tilt` | 30.0, 0.06, 0.17 |
| 9 | `capture_point` | `capture_point_weight`, `capture_point_sigma` | 1.0, 0.6 |
| 10 | `vertical_velocity` | `vertical_velocity_weight` | 2.0 |
| 11 | `tilt_rate` | `tilt_rate_weight` | 10.0 |
| 12 | `upright` | `upright_weight`, `chest_lean_target` | 50.0, 0.14 |
| 13 | `upper_body_offset` | `upper_body_offset_weight` | 2000.0 |
| 14 | `height` | `height_weight`, `target_height` | 200.0, 0.817461 |
| 15 | `torque` | `torque_weight` | 2e-05 |
| 16 | `joint_velocity` | `joint_velocity_weight` | 0.0001 |
| 17 | `joint_acceleration` | `joint_acceleration_weight` | 5e-06 |
| 18 | `joint_jerk` | `joint_jerk_weight` | 9e-11 |
| 19 | `pose` | `pose_weight` | 15.0 |
| 20 | `arm_pose` | `arm_pose_weight` | 2.5 |
| 21 | `hip_yaw` | `hip_yaw_weight` | 100.0 |
| 22 | `waist` | `waist_deviation_weight` | 100.0 |
| 23 | `stand_still` | `stand_still_weight` | 22.0 |
| 24 | `arm_stand_still` | `arm_stand_still_weight` | 0.2 |
| 25 | `swing_height_penalty` | `swing_height_penalty_weight`, `swing_height_target` | 2000.0, 0.06 |
| 26 | fall | `fall_penalty`, `fall_height_threshold`, `fall_tilt_threshold_rad` | 1.0, 0.6, 0.6 |
| disabled | `action_rate`, `velocity_rate`, `contact`, `alive` | `action_rate_weight`, `velocity_rate_weight`, `contact_force_weight`, `contact_force_limit`, `alive_bonus` | 0.0, 0.0, 0.0, 1500.0, 0.0 |
| | gait and commands | `gait_cycle_seconds`, `gait_double_support_fraction`, `swing_min_air_time`, `heading_command_gain`, `command_yaw_range` | 1.8, 0.32, 0.05, 0.5, 0.3 |

## Learning: FastSAC

The policy is trained with FastSAC [[7]][def], which applies the design choices of FastTD3
[[9]][def] to soft actor-critic [[10]][def]: a large number of parallel environments, large batches,
many gradient steps per update, two distributional critics and observation normalization. The implementation in
WarpCub differs from [[7]][def] in the following respects:

- exploration uses colored (pink) noise with one sequence per robot instead of white noise;
- the actor and the temperature are updated only at every fourth critic update, analogous to the delayed policy
  updates of TD3 [[11]][def], instead of at every update;
- the actions are joint torques at 200 Hz instead of joint position targets;
- the discount factor is $\gamma = 0.9975$ instead of 0.97, the value used in [[7]][def] for velocity
  tracking.

### Training update

Each training update consists of three stages:

1. **Data collection.** All robots are simulated for 17 steps (85 ms of simulated time). The 4,064 training robots
   act with exploration noise, whereas the 32 evaluation robots act deterministically and their transitions are not
   stored. This yields 69,088 transitions $(o, a, r, o', \delta)$, where $\delta = 1$ if the robot fell (see $r_{26}$). No
   bootstrapping is performed after a fall, whereas episodes that reach the time limit are not treated as terminal.
2. **Data Augmentation.** Each transition is stored both as recorded and mirrored about the sagittal plane
   [[12]][def], $(M_o o, \, M_a a, \, r, \, M_o o', \, \delta)$, where the matrices $M_o$ and $M_a$ exchange
   the left and right joints and sensors and invert the sign of lateral quantities. The resulting 138,176 rows are
   also used to update the observation statistics.
3. **Optimization.** 128 gradient steps are performed, each on a batch of 8,192 transitions sampled uniformly from
   the replay buffer of 2 million rows. Each step updates both critics and the target critics; every fourth step
   additionally updates the actor and the temperature. Once the buffer is full, each stored transition is sampled
   about 7.6 times on average before it is overwritten ($128 \times 8192$ samples per update from 2 million rows,
   each row remaining in the buffer for about 14.5 updates).

### Observation space

The actor and the critics receive the same observation $o$ of 125 dimensions; the critics additionally receive the
action. The observation is normalized per dimension with a running mean and variance, which are computed in double
precision over all stored observations $ \tilde o$, including the mirrored ones [[13]][def].

Forward and lateral components are expressed in the heading frame (rotated by the pelvis yaw $\psi$).

| Index | State | Dimensions | Description | Scale factor |
| --- | --- | --- | --- | --- |
| 0 | pelvis height | 1 | $z_{\text{pelvis}} - z_{\text{ref}}$, where $z_{\text{ref}}$ is the pelvis height in the reference pose | 0.3 m |
| 1–3 | projected gravity | 3 | vector gravity expressed in the pelvis frame (unit vector) | – |
| 4–6 | linear velocity | 3 | forward, lateral and vertical pelvis velocity | 2 m/s |
| 7–9 | angular velocity | 3 | pelvis roll and pitch and yaw rate | 4 rad/s |
| 10–45 | force-torque sensors | 36 | 3 forces and 3 torques of each of the 6 sensors| forces: 2522 N; torques: 147.5 Nm (foot pads), 1369 Nm (legs) |
| 46–47 | centre of mass position | 2 | forward and lateral offset of the whole-body centre of mass from $x_{sup}$ (see $r_9$) [[19]][def] | $e$ |
| 48–49 | centre of mass velocity | 2 | forward and lateral velocity of the whole-body centre of mass | 2 m/s |
| 50–51 | capture point | 2 | forward and lateral offset of the capture point [[8]][def], [[19]][def] from $x_{sup}$ | $e$ |
| 52–53 | command | 2 | $\dot x_{ref}$, $\dot\psi_{ref}$ | 0.3 m/s, 0.3 rad/s |
| 54–55 | gait clock | 2 | $\sin(2\pi t_c / T)$, $\cos(2\pi t_c / T)$; zero during standing | – |
| 56–57 | state phase | 2 | where the body is in its step over the stance foot (sin, cos): the angle of the centre of mass in the inverted-pendulum phase portrait [[8]][def], [[20]][def] | – |
| 58–60 | zero-moment point | 3 | centre of pressure under the feet [[21]][def] relative to $x_{sup}$ (see $r_9$), and a validity flag | $e$ |
| 61–124 | joints | 64 | angle $q_j$ and velocity $\dot q_j$ of each joint | angles: half the joint's range of motion; velocities: the joint's estimated top speed |

#### Stability metrics

- **Support centre $x_{sup}$:** the point where the weight rests, the load-weighted centre of the loaded foot pads
  (the net centre of pressure with each pad's load taken at its centre) [[22]][def]; the support size $e$ is the
  distance to the farthest loaded pad.
- **Centre of mass position:** where the body is over its feet; standing still, the robot is balanced while it stays
  above the support [[19]][def].
- **Capture point:** where the centre of mass is heading, the point the robot must step on to come to a stop; while it
  lies inside the support, the robot can stop without stepping [[8]][def], [[19]][def].
- **State phase:** where the body actually is in its step, behind, above or ahead of the stance foot, independent of
  the gait clock [[8]][def], [[20]][def].
- **Zero-moment point:** where the feet push on the ground; it stays inside the support while the feet are flat, and
  at its edge the foot starts to tip [[21]][def].

The force-torque sensors are sampled at 100 Hz and held between samples; inputs 10–45, as well as
the support, state-phase and zero-moment-point inputs derived from them, can therefore lag by one simulation step.

### Network architecture

Each hidden layer consists of a linear layer, layer normalization [[14]][def] and a SiLU activation. The
gradient steps are computed with bf16 autocasting [[23]][def] and compiled with `torch.compile` [[24]][def], whereas data collection runs in
single precision (float32).

| Network | Input | Hidden layers | Output | Parameters |
| --- | --- | --- | --- | --- |
| actor | $\tilde o$ (125) | 512, 256, 128 | mean $\mu(o)$ (32) and log-standard-deviation head $h_\sigma(o)$ (32) | 238,784 |
| critic ×2 | $\tilde o$ and $a$ (157) | 1024, 512, 256 | logits over 101 return atoms | 847,461 each |
| target critic ×2 | as the critics | | | copies of the critics |

**Actor.** The actor parametrizes a tanh-squashed Gaussian distribution [[10]][def]. The log standard deviation is
mapped to the interval $[\log\sigma_{\min}, \log\sigma_{\max}]$ with $\log\sigma_{\min} = -5$ and $\sigma_{\max} = 1$:

$$
\log\sigma(o) = \log\sigma_{\min} + \tfrac12 (\log\sigma_{\max} - \log\sigma_{\min}) \big( \tanh h_\sigma(o) + 1 \big)
$$

$$
u = \mu(o) + \sigma(o) \odot \varepsilon, \qquad a = \tanh(u)
$$

$$
\log \pi(a \mid o) = \sum_{j=1}^{32} \Big[ \log \mathcal{N}\big(u_j; \, \mu_j(o), \, \sigma_j(o)^2\big) - \log\big(1 - \tanh^2 u_j\big) \Big]
$$

During training, $\varepsilon$ is colored noise when the robots collect data and white noise,
$\varepsilon \sim \mathcal{N}(0, I)$, in the gradient updates. During testing, no noise is added and the mean action
$a = \tanh(\mu(o))$ is used. The actions are the joint torques normalized by their limits, $\tau = \tau_{max} \odot a$,
applied at 200 Hz; $a$ corresponds to $A_t$ in the Rewards section.

**Critics.** Each critic $\ell \in \lbrace 1, 2 \rbrace$ predicts a categorical distribution over 101 fixed return
values (C51 [[15]][def]):

$$
\zeta_i = \zeta_{\min} + i \, \frac{\zeta_{\max} - \zeta_{\min}}{100}, \quad i = 0, \dots, 100, \qquad
P_\ell(\zeta_i \mid o, a) = \mathrm{softmax}_i \big( \text{logits}_\ell(\tilde o, a) \big)
$$

$$
Q_\ell(o, a) = \sum_i \zeta_i \, P_\ell(\zeta_i \mid o, a)
$$

### Loss functions

**Critic target.** Let $a' \sim \pi(\cdot \mid o')$, and let $\bar P_1, \bar P_2$ denote the target critics. The
target distribution is obtained from the average of the two target critics, as in FastSAC, rather than from their
minimum as in TD3 [[11]][def], and each atom is shifted by the soft Bellman backup:

$$
\bar p_i = \tfrac12 \big( \bar P_1(\zeta_i \mid o', a') + \bar P_2(\zeta_i \mid o', a') \big), \qquad
\hat\zeta_i = r + \gamma (1 - \delta) \big( \zeta_i - \alpha \log \pi(a' \mid o') \big)
$$

The shifted atoms $\hat\zeta_i$ are clipped to $[\zeta_{\min}, \zeta_{\max}]$, and the probability $\bar p_i$ of each
shifted atom is distributed between its two neighbouring fixed atoms in proportion to their proximity. This
projection yields the target distribution $Y$ on the fixed atoms.

**Critic loss.** Both critics minimize the cross-entropy with respect to $Y$:

$$
\mathcal{L}_Q = -\sum_{\ell=1}^{2} \sum_{i} Y_i \log P_\ell(\zeta_i \mid o, a)
$$

**Actor loss.** With $a \sim \pi(\cdot \mid o)$ and the critic parameters held fixed, the actor minimizes

$$
\mathcal{L}_\pi = \alpha \log \pi(a \mid o) - \tfrac12 \big( Q_1(o, a) + Q_2(o, a) \big)
$$

**Temperature loss.** The temperature $\alpha$ is adjusted automatically [[16]][def] such that the policy
entropy $-\mathbb{E}[\log \pi(a \mid o)]$ approaches the target entropy $\bar{\mathcal{H}}$. The loss is written in
terms of $\log\alpha$ instead of $\alpha$ as in [[16]][def], which leaves its optimum unchanged; $\log \pi$ is treated
as a constant:

$$
\mathcal{L}_\alpha = -\log\alpha \, \big( \log \pi(a \mid o) + \bar{\mathcal{H}} \big)
$$

**Target critics.** After each gradient step, the target parameters $\bar\Theta$ are moved towards the critic
parameters $\Theta$:

$$
\bar\Theta \leftarrow \bar\Theta + \lambda \, (\Theta - \bar\Theta)
$$

All losses are averaged over the batch. The actor and the critics are optimized with AdamW, and the temperature with
Adam, parametrized as $\log\alpha$.

### Colored exploration noise

Exploration uses pink noise instead of white noise, following Eberhard et al. [[17]][def]: its power spectral
density is proportional to $1/\nu^\beta$ with $\beta = 1$ (`noise_color`). For each robot and joint, a sequence of
1024 steps (5.12 s, `noise_sequence_length`) is generated and normalized to unit standard deviation; each robot
reads one sample per step and draws a new sequence when the current one is exhausted.

### Hyperparameters

The hyperparameters correspond to the default configuration in `src/warpcub/config.py`, which is also stored as
`config/default/default.json` and was used for the training run.

| Symbol | Setting | Value | Description |
| --- | --- | --- | --- |
| | `num_envs` | 4096 | number of robots simulated in parallel |
| | `evaluation_robots` | 32 | robots that act deterministically only for evaluation |
| | `rollout_steps` | 65536 | minimum number of transitions per update (17 steps of 4,064 robots = 69,088) |
| | `mirror_symmetry` | true | each transition is additionally stored mirrored |
| | `max_training_minutes` | 600 | training duration (10 h) |
| $\gamma$ | `gamma` | 0.9975 | discount factor; horizon $1/(1-\gamma) = 400$ steps (2 s) |
| | `sac_batch_size` | 8192 | transitions per gradient step |
| | `sac_gradient_steps` | 128 | gradient steps per update |
| | `sac_buffer_size` | 2,000,000 | capacity of the replay buffer |
| | `sac_learning_rate` | 3e-4 | learning rate of all three optimizers |
| | `sac_weight_decay` | 0.001 | AdamW weight decay (actor and critics); all optimizers use the Adam coefficients (0.9, 0.95) |
| $\lambda$ | `sac_tau` | 0.1 | update rate of the target critics |
| $\alpha_0$ | `sac_initial_temperature` | 0.001 | initial temperature, as in [[7]][def] |
| $\bar{\mathcal{H}}$ | `sac_target_entropy` | 0 | target entropy, as in [[7]][def] |
| $\sigma_{\max}$ | `sac_max_std` | 1 | maximum standard deviation of the policy, as in [[7]][def] ($\log\sigma_{\min} = -5$ is fixed) |
| | `sac_atoms` | 101 | number of return atoms |
| $\zeta_{\min}, \zeta_{\max}$ | `sac_value_min`, `sac_value_max` | −100, 800 | range of the return atoms |
| | `sac_actor_hidden` | 512, 256, 128 | hidden layer widths of the actor |
| | `sac_critic_hidden` | 1024, 512, 256 | hidden layer widths of the critics |
| | `activation` | silu | activation function of the hidden layers |
| | `sac_policy_frequency` | 4 | critic updates per actor and temperature update |
| | `sac_amp`, `sac_compile` | true, true | bf16 autocasting, `torch.compile` |
| $\beta$ | `noise_color` | 1 | noise exponent (pink noise) |
| $N$ | `noise_sequence_length` | 1024 | length of each noise sequence |

## Training results

The results are from the 10-hour training run overnight. A run of this length is not necessary: the survival
rate exceeded 90 % after about 3 minutes, and the gait and the command tracking converged within about 15 minutes
(Figure 4), comparable to the 15 minutes reported by Seo et al. [[7]][def]. The run was continued overnight to examine
whether turning and walking improves with longer training. All curves show statistics form 32 evaluation robots. In some updates the performance drops because 32 robots were too few. If a single robot falls this results in a sudden deep in the episode length. 
Figure 2.

![Training progress](report/figures/training.svg)

**Figure 2. Training progress.** The episode return, the fraction of episodes reaching the time limit and the episode
length come from the 32 evaluation robots.

![Reward terms](report/figures/reward_terms.svg)

**Figure 3. Reward terms.** Weighted reward terms per control step of the 32 evaluation robots. Most penalties decrease by an order of magnitude or more as the gait converges.

![Command tracking and gait](report/figures/gait.svg)

**Figure 4. Command tracking and gait.** The 32 evaluation robots during walking.

![Standing](report/figures/standing.svg)

**Figure 5. Standing.** The 32 evaluation robots during standing.

## Installation and usage

### Installation

WarpCub needs Linux, an NVIDIA GPU with a CUDA driver and Python 3.12 or newer. `pip` installs the dependencies
listed in `pyproject.toml`: PyTorch ≥ 2.11, MuJoCo ≥ 4.0.1, MuJoCo Warp ≥ 4.0.1, NVIDIA Warp ≥ 1.19, NumPy,
Matplotlib and imageio-ffmpeg. It was tested with Python 3.12.3, PyTorch 2.11.0 (CUDA 12.8) and an RTX 5090 Laptop
GPU (24 GB).

```bash
git clone https://github.com/AthanasiosRaptakis/WarpCub.git
cd WarpCub
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Training

```bash
# default settings (src/warpcub/config.py), written to checkpoints/icub.pt
warpcub-train

# custom settings and checkpoint
warpcub-train --config config/user/my_run.json --checkpoint checkpoints/my_run.pt

# continue a run
warpcub-train --checkpoint checkpoints/my_run.pt --resume
```

A settings file contains only the settings to change; all others keep their default. All settings and their default
values are listed in `config/default/default.json`. For example, `config/user/my_run.json`:

```json
{
  "num_envs": 2048,
  "max_training_minutes": 30
}
```

An existing checkpoint is never overwritten: the run is written to the next free name (`my_run_2.pt`, ...). The
settings of each run are saved next to its checkpoint (`my_run.pt.config.json`).

### Testing

`warpcub-play` runs one robot in the MuJoCo viewer with the settings saved by its training run. The robot starts
standing and follows the keys below.

```bash
warpcub-play checkpoints/my_run.pt
warpcub-play checkpoints/my_run.pt --record videos/my_run.mp4
```

| Key | Action |
| --- | --- |
| ↑ / ↓ | forward speed ± 0.05 m/s |
| ← / → | turn rate ± 0.05 rad/s |
| Space | stand |
| 5 | force-torque sensor display on/off (red: force, blue arrow: torque) |
| 6 | walk an endless outward spiral |
| 7 | walk a sinusoid |
| 8 | walk a figure of 8 |
| 9 | random pushes or twists every 3 s on/off |
| F6 | cycle the plots: joint torques and reference errors, force-torque sensors, off |
| F7 | show or hide the pelvis and reference trails |
| F8 | push or twist a random body once (100–500 N or 50–150 Nm for 0.1 s) |
| double-click a body, Ctrl + right drag | pull the body (Ctrl + left drag twists it) |

The other keys are those of the MuJoCo viewer.

## License

WarpCub is released under the [MIT License](LICENSE). The iCub model in `src/warpcub/models/iCub/` is derived from
[robotology/icub-models](https://github.com/robotology/icub-models) and is licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); see
[`src/warpcub/models/iCub/LICENSE`](src/warpcub/models/iCub/LICENSE).

## References

1. W. Thibault, W. Melek and K. Mombaur, "Learning Velocity-Based Humanoid Locomotion: Massively Parallel Learning
   with Brax and MJX," *CLAWAR*, 2024. [arXiv:2407.05148](https://arxiv.org/abs/2407.05148)
2. N. Rudin, D. Hoeller, P. Reist and M. Hutter, "Learning to Walk in Minutes Using Massively Parallel Deep
   Reinforcement Learning," *Conference on Robot Learning (CoRL)*, 2021.
   [arXiv:2109.11978](https://arxiv.org/abs/2109.11978)
3. X. Gu, Y.-J. Wang and J. Chen, "Humanoid-Gym: Reinforcement Learning for Humanoid Robot with Zero-Shot Sim2Real
   Transfer," 2024. [arXiv:2404.05695](https://arxiv.org/abs/2404.05695)
4. Y. Wang, P. Chen, X. Han, F. Wu and M. Zhao, "Booster Gym: An End-to-End Reinforcement Learning Framework for
   Humanoid Robot Locomotion," 2025. [arXiv:2506.15132](https://arxiv.org/abs/2506.15132)
5. J. Siekmann, Y. Godse, A. Fern and J. Hurst, "Sim-to-Real Learning of All Common Bipedal Gaits via Periodic Reward
   Composition," *IEEE International Conference on Robotics and Automation (ICRA)*, pp. 7309–7315, 2021.
   [arXiv:2011.01387](https://arxiv.org/abs/2011.01387)
6. K. Zakka et al., "MuJoCo Playground," 2025. [arXiv:2502.08844](https://arxiv.org/abs/2502.08844)
7. Y. Seo, C. Sferrazza, J. Chen, G. Shi, R. Duan and P. Abbeel, "Learning Sim-to-Real Humanoid Locomotion in 15
   Minutes," 2025. [arXiv:2512.01996](https://arxiv.org/abs/2512.01996)
8. J. Pratt, J. Carff, S. Drakunov and A. Goswami, "Capture Point: A Step toward Humanoid Push Recovery," *IEEE-RAS
   International Conference on Humanoid Robots (Humanoids)*, pp. 200–207, 2006.
9. Y. Seo, C. Sferrazza, H. Geng, M. Nauman, Z.-H. Yin and P. Abbeel, "FastTD3: Simple, Fast, and Capable
   Reinforcement Learning for Humanoid Control," 2025. [arXiv:2505.22642](https://arxiv.org/abs/2505.22642)
10. T. Haarnoja, A. Zhou, P. Abbeel and S. Levine, "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement
    Learning with a Stochastic Actor," *International Conference on Machine Learning (ICML)*, 2018.
    [arXiv:1801.01290](https://arxiv.org/abs/1801.01290)
11. S. Fujimoto, H. van Hoof and D. Meger, "Addressing Function Approximation Error in Actor-Critic Methods,"
    *International Conference on Machine Learning (ICML)*, 2018. [arXiv:1802.09477](https://arxiv.org/abs/1802.09477)
12. M. Mittal, N. Rudin, V. Klemm, A. Allshire and M. Hutter, "Symmetry Considerations for Learning Task Symmetric
    Robot Policies," *IEEE International Conference on Robotics and Automation (ICRA)*, 2024.
    [arXiv:2403.04359](https://arxiv.org/abs/2403.04359)
13. M. Andrychowicz et al., "What Matters in On-Policy Reinforcement Learning? A Large-Scale Empirical Study,"
    *International Conference on Learning Representations (ICLR)*, 2021.
    [arXiv:2006.05990](https://arxiv.org/abs/2006.05990)
14. J. L. Ba, J. R. Kiros and G. E. Hinton, "Layer Normalization," 2016.
    [arXiv:1607.06450](https://arxiv.org/abs/1607.06450)
15. M. G. Bellemare, W. Dabney and R. Munos, "A Distributional Perspective on Reinforcement Learning," *International
    Conference on Machine Learning (ICML)*, 2017. [arXiv:1707.06887](https://arxiv.org/abs/1707.06887)
16. T. Haarnoja et al., "Soft Actor-Critic Algorithms and Applications," 2018.
    [arXiv:1812.05905](https://arxiv.org/abs/1812.05905)
17. O. Eberhard, J. Hollenstein, C. Pinneri and G. Martius, "Pink Noise Is All You Need: Colored Noise Exploration in
    Deep Reinforcement Learning," *International Conference on Learning Representations (ICLR)*, 2023.
    [OpenReview](https://openreview.net/forum?id=hQ9V5QN27eS)
18. J. Hollenstein, S. Auddy, M. Saveriano, E. Renaudo and J. Piater, "Action Noise in Off-Policy Deep Reinforcement
    Learning: Impact on Exploration and Performance," *Transactions on Machine Learning Research (TMLR)*, 2022.
    [arXiv:2206.03787](https://arxiv.org/abs/2206.03787)
19. A. L. Hof, M. G. J. Gazendam and W. E. Sinke, "The condition for dynamic stability," *Journal of Biomechanics*,
    vol. 38, no. 1, pp. 1–8, 2005. [doi:10.1016/j.jbiomech.2004.03.025](https://doi.org/10.1016/j.jbiomech.2004.03.025)
20. D. J. Villarreal, H. A. Poonawala and R. D. Gregg, "A Robust Parameterization of Human Gait Patterns Across
    Phase-Shifting Perturbations," *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, vol. 25,
    no. 3, pp. 265–278, 2017. [doi:10.1109/TNSRE.2016.2569019](https://doi.org/10.1109/TNSRE.2016.2569019)
21. M. Vukobratović and B. Borovac, "Zero-Moment Point — Thirty Five Years of Its Life," *International Journal of
    Humanoid Robotics*, vol. 1, no. 1, pp. 157–173, 2004.
    [doi:10.1142/S0219843604000083](https://doi.org/10.1142/S0219843604000083)
22. D. A. Winter, F. Prince, J. S. Frank, C. Powell and K. F. Zabjek, "Unified theory regarding A/P and M/L balance in
    quiet stance," *Journal of Neurophysiology*, vol. 75, no. 6, pp. 2334–2343, 1996.
    [doi:10.1152/jn.1996.75.6.2334](https://doi.org/10.1152/jn.1996.75.6.2334)
23. D. Kalamkar et al., "A Study of BFLOAT16 for Deep Learning Training," 2019.
    [arXiv:1905.12322](https://arxiv.org/abs/1905.12322)
24. J. Ansel et al., "PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph
    Compilation," *ACM International Conference on Architectural Support for Programming Languages and Operating
    Systems (ASPLOS)*, pp. 929–947, 2024. [doi:10.1145/3620665.3640366](https://doi.org/10.1145/3620665.3640366)


[def]: #references