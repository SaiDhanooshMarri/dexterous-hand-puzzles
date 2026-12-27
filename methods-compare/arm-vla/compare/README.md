# Robot hand methods, compared

**One robot arm, one five-finger hand, one everyday task, and four different ways to decide what to do next.**

A robot picks up a bottle by touch, carries it across a bench and stands it on a coaster. I solved the same task with
imitation learning, reinforcement learning, model predictive control and a rule-based planner, then tested all of them
on 100 starts that none of them had been tuned on, first undisturbed and then with somebody interfering.

[Watch the side-by-side film](../../../media/four_methods_pick_place.mp4) (half speed)

## Why I made this

Most robot learning demos show one method on its own task. That makes it hard to tell whether the method is good or the
task is easy. I wanted to hold everything else still: same robot, same sensors, same actions, same starts, same success
rule. Only the decision making changes.

## What I found

| Method | Undisturbed | Coaster moved | Bottle moved | Bottle pulled | Disturbed, all | Time | Peak finger force | Compute | Training |
|---|---|---|---|---|---|---|---|---|---|
| **Agentic planner** | 100/100 [96-100 %] | 100/100 | 96/100 | 98/100 | **294/300** [96-99 %] | 3.9 s | 5.9 N | 2.2 ms | none |
| **Imitation learning** | 97/100 [92-99 %] | 87/100 | 92/100 | 99/100 | **278/300** [89-95 %] | 4.1 s | 6.0 N | 0.2 ms | 18 min, 155 thousand labelled steps |
| **PPO**, started from demonstrations | 100/100 [96-100 %] | 99/100 | 99/100 | 70/100 | **268/300** [85-92 %] | 1.4 s | 7.9 N | 0.1 ms | 74 min on one GPU, 76 million simulated steps |
| **PPO**, with gentle handling | 100/100 [96-100 %] | 92/100 | 99/100 | 13/100 | **204/300** [63-73 %] | 1.7 s | 6.7 N | 0.1 ms | 80 min on one GPU, 105 million simulated steps |
| **Model predictive control** | 30/100 [22-40 %] | 10/25 | 2/25 | 5/25 | **17/75** [15-33 %] | 5.8 s | 14.2 N | 1284.0 ms | none |
| Skill controller (the teacher) | 94/100 [88-97 %] | 88/100 | 96/100 | 87/100 | **271/300** [86-93 %] | 4.1 s | 6.0 N | 2.0 ms | none |
| **PPO**, from scratch | 0/100 [0-4 %] | - | - | - | not run | - | - | 0.1 ms | 90 min on one GPU, 199 million simulated steps |

Bottles placed, out of the number of attempts. Brackets are 95 % Wilson intervals. "Disturbed" adds up the three disturbed tests.
"Compute" is the time to choose one action, on one CPU core; the robot needs a new action every 40 ms.

- **When nothing goes wrong, the choice hardly matters.** The planner, the imitation policy and both demonstration-based PPO policies place 97 to 100 bottles out of 100.
- **When something goes wrong, checking your own work wins.** The planner is the only one above 95 % in all three disturbed tests. It has an advantage here, though: see the limits below.
- **Each learned policy has its own blind spot.** For imitation it is a coaster that moves (87/100). For the PPO policies it is a pull on the bottle (70/100 and 13/100). The undisturbed scores hinted at none of this.
- **PPO is the fastest and the cheapest to run**, about 1.5 s per bottle against 4 s, but it only worked when it started from demonstrations. From scratch it failed every time.
- **MPC was the weakest and by far the most expensive**: about 1.3 s of computing for every 0.04 s of motion on one core. My version needs more work before it is a fair rival.

### How they handle the bottle

A placed bottle does not mean it was handled well, so I also measured the motion. Medians over the successful undisturbed episodes:

| Method | Peak palm speed | Palm jerk | Fingers touching | Thumb side | Early releases |
|---|---|---|---|---|---|
| Agentic planner | 0.54 m/s | 67 m/s³ | 4 of 4 | 100 % | 27/100 |
| Imitation learning | 0.55 m/s | 48 m/s³ | 4 of 4 | 100 % | 28/97 |
| Skill controller (the teacher) | 0.55 m/s | 52 m/s³ | 4 of 4 | 100 % | 21/94 |
| PPO, started from demonstrations | 1.58 m/s | 155 m/s³ | 2 of 4 | 100 % | 98/100 |
| PPO, with gentle handling | 0.42 m/s | 50 m/s³ | 3 of 4 | 0 % | 63/100 |

MPC is left out here because its held-out episodes were recorded before I added these measures.

- *Fingers touching*: how many of the four fingertips touch while the bottle is in the air.
- *Thumb side*: share of the carry in which the side pad of the thumb presses on the bottle.
- *Early release*: at the last fingertip contact the bottle is still over 3 mm up, faster than 5 cm/s, or leaning over 5.7°.

**None of these grasps is a human one.** No method used the thumb tip against the fingertips, which is how most people
would pinch a bottle this light. In 20 tuning episodes per method, the strongest contact of the planner and the imitation
policy was the base of the thumb (about 11 N), with four fingertips pressing the bottle against it at about 4 N each.

- The first PPO policy found a snatch: 1.6 m/s at the palm, two fingertips and the side of the thumb, and it lets go while the
  bottle still rocks. It scores 100/100 undisturbed and I would not want it near a real glass.
- So a second one was trained with rewards for calm motion, for opposing the thumb tip and for letting go only once the
  bottle has settled. It is calmer: the palm is about four times slower and the motion about three times smoother. But it ignored the
  thumb reward. It holds the bottle with three fingertips against the base of the thumb while the thumb itself stays
  open, and it still releases early in 63 of 100 successes. It also loses the bottle most of the time when it is
  pulled, probably because no thumb closes the grip. Calmer, yes. Human-like, no.

## The task and the setup

- **Robot:** the right 7-joint arm of an OpenArm v2 with a 20-joint Wuji Hand 2, simulated in MuJoCo at 250 Hz.
- **Senses (51 numbers):** joint angles, six touch pads (five fingertips and the side of the thumb), and the poses of the palm, bottle and
  coaster. The bottle position comes from the simulator, not from a camera.
- **Actions (12 numbers, 25 times a second):** a small change for each arm joint and a closing speed for each finger.
- **Success:** the bottle was lifted, and then stands within 3 cm of the coaster centre, with no force on the touch pads, for 0.4 s, within 12 s.
- **Starts:** bottle and coaster are shifted at random by up to 4 cm and 3 cm per axis.

Three disturbances, the same for every method:

| Name | What happens |
|---|---|
| Coaster moved | the coaster slides 5 cm, starting when the bottle is 3 cm up |
| Bottle moved | the bottle slides 5 cm in the first 0.16 s, while the hand is on its way |
| Bottle pulled | the held bottle is pulled down with 25 N, ten times its weight, for 0.16 s |

## The four methods

### 1. Imitation learning
**How it decides.** A neural network looks at the current numbers and copies what the teacher would have done. The teacher is a
hand-written skill controller. First the network copies recorded demonstrations. Then it drives itself, the teacher labels what it
should have done in the states it got into, and it trains again (DAgger), so it learns to recover from its own mistakes.

**What it needs.** A teacher that can already do the task, and about 18 minutes of training.

**When I would choose it.** When a good demonstration exists and I want natural, predictable motion quickly.

### 2. Reinforcement learning (PPO)
**How it decides.** Also a neural network, but it improves by trial and error: thousands of simulated robots try, and
whatever earns more reward becomes more likely.

**What it needs.** A fast simulator, a GPU, and a reward that says what I really mean. The last part is the hard one. I trained three versions:
- *from scratch*: 0/100 after 90 minutes and 199 million simulated steps. It never got a grip.
- *started from demonstrations*: copies the teacher first, then improves by trial and error.
- *with gentle handling*: the same, plus rewards for calm motion. It also trained with random nudges of the held bottle: sudden speed
  changes of up to 0.35 m/s per axis in random directions, about every 3 s. That is related to the "bottle pulled" test but not
  the same: the test is a steady, much stronger pull, always downwards. The nudges did not prepare it for that.

**When I would choose it.** When speed or robustness beyond the teacher matters and I can afford to iterate on the reward.

### 3. Model predictive control (MPPI)
**How it decides.** No training. Every 0.12 s it imagines 128 possible futures one second ahead in the simulator, scores them, and starts to carry
out a blend of the best ones.

**What it needs.** An accurate model of the world, a good score, and a lot of computing: here far more than real time allows.

**When I would choose it.** When the task keeps changing and there is no time to train, and contact is simpler than a five-finger grasp.

### 4. Agentic planner
**How it decides.** It has a small list of tools (align, reach, grasp, lift, carry, lower, set down, release, retreat, wait). It looks at the scene,
picks a tool, checks whether the tool did its job, and picks again. If the bottle slips it sets it down and takes a new grip; if the
coaster is out of reach it turns the wrist. Every decision is logged with its reason, and the film shows that log.

**It is a set of rules I wrote, not a language model,** and it learns nothing.

**What it needs.** Somebody who understands the task well enough to write the skills and the rules.

**When I would choose it.** When I must be able to explain every decision, and things go wrong in ways I can name.

For reference, the table also has the **skill controller**: the same kind of skills in a fixed order, with simple retries. It is the teacher
for the imitation policy.

## Limits, and what to keep in mind

- **The disturbed tests favour the planner.** I designed the disturbances, and I wrote and tuned the planner's recovery rules on them (on other
  starts). Imitation, the first PPO and MPC never saw them during tuning or training.
- **I had to repair two of the disturbed tests.** In my first version the coaster moved only once the bottle was 6.5 cm up, and the gentle PPO policy never
  lifts it that high, so it was "undisturbed" without my noticing and scored a false 100/100. Both PPO policies also touched the bottle before it had
  finished sliding. I moved both events earlier and ran every method again. The slide is still cut short in 7 and 9 of 100 starts for the two PPO policies,
  because they reach the bottle that quickly. The planner's rules were not changed after the repair.
- **When I chose the headline.** I made the disturbed tests the main comparison after seeing the first results of imitation, the skill controller and the
  planner, but before any PPO result. The smoothness and handling measures came later.
- **MPC is a weak version of MPC.** It got the least tuning: a few settings on a few starts, plus one extra cost for holding the bottle too high. The result says
  what mine does, not what the method can do. It also ran only 25 starts per disturbance, because each episode takes minutes to compute.
- **Success only checks the touch pads.** The palm or a knuckle may still brush the bottle. As a second look I held the last command for one more second:
  every undisturbed success was still standing on the coaster, and across the disturbed tests 2 of 1332 were not.
- **Tiny numerical differences matter now and then.** The planner scored 97 or 98 out of 100 on the pull test depending on the computer. The table shows the most recent complete run.
- **Simulation only**, one bottle, one bench, exact bottle position. A real robot adds camera errors, delays and softer fingertips.
- The three rounds in the film were fixed before the PPO policies existed (tuning starts 3, 7 and 8). Look at the table, not the film, for how often each method works.

## Second round: teaching a real fingertip grasp

The first comparison left me with a clear gap: no method used the thumb tip. So I went back to the grasp itself, and then trained
the learning methods again. **The tables above are unchanged. This is a separate test, on new starts.**

[Watch the learned policy with a close-up of the thumb](../../../media/learned_fingertip_grasp.mp4) (quarter speed)

**1. Find a grasp worth copying.** I searched for hand poses in which the thumb tip and the fingertips press on opposite sides of the
bottle and nothing else touches it. Out of 1,004 random tries, 490 met those rules on paper. The arm could reach 77 of the 226 I
checked. I ran those 77 in simulation and tuned the best ones on starts 0-39. The result is a new hand-written controller. It is
only the teacher.

**2. Let two networks learn it.** Both learned from the same 200 recorded demonstrations. About a fifth of
them contain a pull and about a quarter a moved bottle or coaster. Imitation copies them. PPO copies them first, then improves by trial and error.

**3. Train on what can go wrong.** My first fingertip PPO policy was trained with pulls and nudges only. It held on well, but a moving coaster beat it.
For the second training the coaster and the bottle also slide away, with random timing, distance and direction, and there is
extra reward for keeping all four fingertips, and only the fingertips, on the bottle. Before training I counted the events in the simulator to be sure
they really happen.

| Controller | Undisturbed | Coaster moved | Bottle moved | Bottle pulled | Disturbed, all |
|---|---|---|---|---|---|
| **PPO, second training** (learned) | 100/100 | 100/100 | 98/100 | 99/100 | 297/300 [97-100 %] |
| **Imitation** (learned) | 100/100 | 100/100 | 99/100 | 100/100 | 299/300 [98-100 %] |
| PPO, first training (learned) | 100/100 | 67/100 | 90/100 | 100/100 | 257/300 [81-89 %] |
| Fingertip controller (their teacher) | 100/100 | 100/100 | 100/100 | 100/100 | 300/300 [99-100 %] |
| Older skill controller | 98/100 | 92/100 | 94/100 | 92/100 | 278/300 [89-95 %] |

Bottles placed out of 100 attempts, starts 73000-73099, used once. Brackets are 95 % Wilson intervals.

How they hold the bottle (medians over the successful undisturbed episodes):

| Controller | Thumb tip on | Fingertips on | Palm or thumb base on | Opposition | Force, thumb tip | Peak palm speed | Palm jerk | Early releases | Time |
|---|---|---|---|---|---|---|---|---|---|
| PPO, second training (learned) | 100 % | 3.9 of 4 | 0 % | 170° | 7.4 N | 0.42 m/s | 41 m/s³ | 0/100 | 2.2 s |
| Imitation (learned) | 100 % | 3.7 of 4 | 0 % | 166° | 7.5 N | 0.59 m/s | 33 m/s³ | 0/100 | 5.9 s |
| PPO, first training (learned) | 100 % | 2.1 of 4 | 0 % | 169° | 5.0 N | 0.41 m/s | 51 m/s³ | 20/100 | 1.5 s |
| Fingertip controller (their teacher) | 100 % | 3.9 of 4 | 0 % | 165° | 7.5 N | 0.59 m/s | 38 m/s³ | 0/100 | 5.9 s |
| Older skill controller | 0 % | 4.0 of 4 | 100 % | - | 0.0 N | 0.55 m/s | 51 m/s³ | 30/98 | 4.1 s |

- **The trained policies now use the thumb tip.** It presses for the whole carry, opposite all four fingertips, and the palm and thumb base stay off the bottle.
- **Training on the events fixed the weak spot.** With a moving coaster PPO went from 67/100 to 100/100, with a moving bottle from 90/100 to 98/100.
- **PPO is more than twice as fast as its teacher** (2.2 s against 5.9 s) at a lower peak speed. It wastes less time between the steps.
- **Imitation is just as reliable here.** The scores are too close to call a winner. It needed about 5 minutes of training on a processor, against 56 minutes on
  a shared GPU for PPO, and it moves more smoothly. What it does not do is improve on the teacher: it is just as slow.
- **Practice did not help imitation this time.** I also let it drive itself while the teacher corrected it, for eight rounds. No round did better than the plain copy
  on 64 validation episodes, so the plain copy is the one in the table.

**What to keep in mind**

- **None of them holds on through the full 25 N pull every time.** They usually lose height, the bottle touches the bench, and they lift it again.
  The second PPO policy kept the bottle off the bench in only 11 of its 99 successful pull tests; the teacher and the imitation policy never did.
- **The teacher is still the most reliable one**, with 400 out of 400. The networks learned from it; they did not beat its success rate.
- **The fingers do not share the load evenly.** With PPO the ring finger only rests on the bottle (about 0.6 N), the others press with about 2 N.
- **I chose the PPO policy on validation starts** (62000-62039 and 63000-63099) from eleven saved versions of three training runs. Among versions with almost the same
  success I took one with four fingertips on the bottle, no other hand part touching, and few early releases.
- The bottle creeps down in the hand by 2 to 3 cm during a carry, for every controller, old and new. I think it is mostly the contact model.
- All of them get the exact bottle and coaster position from the simulator. There is no camera in this project yet.
- The four rounds in the film use tuning starts 3, 7, 9 and 8. I fixed them before this policy was finished; the table says how often it works.

**Run it**

```bash
python tip_search.py 120 --workers 8                       # hand poses; then tip_reach.py, tip_try.py and tip_tune.py
python skills_tip.py 8                                     # the fingertip controller on eight tuning starts
python demos_tip.py 200 --workers 8
python imitate_tip.py --out runs/imitation_tip --workers 3
python ppo_tip.py --out runs/ppo_tip --demo demos_tip.npz --bc 2.0 --bc_floor 0.3 --gentle 1 --std 0.12 --envs 4096 --max_min 80
TIP_CLEAN=0 python ppo_tip2.py --out runs/ppo_tip2b --demo demos_tip.npz --bc 2.0 --bc_floor 0.3 --gentle 1 --std 0.12 --envs 2048 --updates 400        # 22 min, 20 million steps
python ppo_tip2.py --start runs/ppo_tip2b/ckpt.pkl --out runs/ppo_tip2 --demo demos_tip.npz --bc 2.0 --bc_floor 0.3 --gentle 1 --std 0.12 --envs 2048 --max_min 34   # 29 million more
python ppo_tip2.py --check runs/ppo_tip2                   # do the training events really fire?
python evaluate_tip.py --first 73000 --methods ppo_tip2 imitation_tip ppo_tip skills_tip skills --out results_tip2 --workers 4
```

Extra ideas used here: grasp synthesis as least squares, force closure with friction cones and joint torque limits, a separable evolution
strategy for tuning, and randomised external events during training.

## Third round: three harder tasks

One task cannot show when a method is a good choice. So I gave the same arm and hand three more, wrote the rules down before scoring
anything, and trained every learned method three times with different random seeds.

| Task | What has to happen | What goes wrong on purpose |
|---|---|---|
| **Insertion by touch** | a square peg into a hole with 1.5 mm of play on each side; the reported hole position is off by up to 3 mm | the block slides, the block is knocked without a report, the plug is pulled |
| **Stacking** | three cups on top of each other, each at most 10 mm off the one below | the base slides, the next cup slides, a cup is pulled |
| **Pouring** | 80 to 130 ml from a jug into a cup, within 10 ml | the cup slides, more water is wanted while pouring, the jug is pulled |

![Five methods stack three cups](../../../media/five_methods_stack.png)

Films: [insertion](../../../media/five_methods_insert.mp4), [stacking](../../../media/five_methods_stack.mp4), [pouring](../../../media/five_methods_pour.mp4)

Success, undisturbed / with disturbances:

| Method | Insertion by touch | Stacking | Pouring |
|---|---|---|---|
| **PPO from demonstrations** (learned) | 100 % / **99.6 %** | 99.7 % / **99.6 %** | 100 % / **95.6 %** |
| **Imitation** (learned) | 96 % / **77 %** | 100 % / **95 %** | 98 % / **95 %** |
| **Planner with learned skills** | 96 % / **74 %** | 100 % / **96 %** | 100 % / **99.8 %** |
| Rule-based planner | 99 % / **96 %** | 100 % / **98 %** | 100 % / **100 %** |
| Hand-written controller (the teacher) | 97 % / **96 %** | 100 % / **98 %** | 100 % / **100 %** |
| Model predictive control | 4 % / **1 %** | 0 % / **0 %** | 0 % / **0 %** |
| PPO without demonstrations | 0 % / - | 0 % / - | 0 % / - |

100 new starts per test and per training seed, the same for every method; 25 for model predictive control. Intervals, single tests, forces and
timing are in [tasks/results/tables.md](tasks/results/tables.md), and every episode is in the files next to it.

**When each method wins**

- **PPO from demonstrations** is the fastest on all three tasks, about three times as fast as its teacher, and the best on insertion and stacking.
  The price is force: during insertion it pushes with 14.6 N, the planner with 3.3 N. When pouring it spills about 4 ml and it is the weakest
  against a pull on the jug (88 %).
- **The rules are hard to beat when I can name what goes wrong.** The planner and the teacher are the most reliable at pouring. They need no training,
  but somebody has to write them for each task.
- **Imitation is cheap and smooth**, and loses most where the disturbance is felt but not seen (66 % when the block is knocked without a report).
- **Demonstrations made the difference for PPO.** Without them it never succeeded once.
- **My model predictive controller is too weak for these tasks.** Its search budget was cut before scoring, and in most insertion episodes it fails before the disturbance even
  happens. This says little about the method in general.

**Limits:** object positions come from the simulator, the water is a flow model and not a fluid simulation, and the disturbances were designed by me. The scenes in the
films were fixed beforehand on tuning starts, so trust the table more than the films. The rules for each task are in
`tasks/PROTOCOL_*.md`.

## Run it

```bash
pip install -r requirements.txt
git clone https://github.com/enactic/openarm_mujoco assets/openarm_mujoco
git clone https://github.com/wuji-technology/wuji-description assets/wuji-description
git -C assets/openarm_mujoco checkout e7deadedb4efab16f7ae9dae0261bcefc726ae6e
git -C assets/wuji-description checkout 9d718e1f9cec3f2916094d2a53d4abc2240505d9
export CMP_ROOT=$PWD                 # the folder that holds assets/, arm-vla/ and humanoid-gpu/
cd arm-vla/compare

python agentic.py 0 10 --log         # watch the planner's decisions as text
python evaluate.py agentic skills imitation ppo ppo_gentle --workers 4
python evaluate.py agentic --workers 4 --disturb slip      # goal = coaster moved, bottle = bottle moved, slip = bottle pulled
python evaluate.py --table

python render_compare.py record rec/r1 3 --methods imitation ppo_gentle mpc agentic
python render_compare.py video videos/mine.mp4 rec/r1      # MUJOCO_GL=egl on a machine without a display
```

Training:

```bash
python demos.py 200                                        # demonstrations from the skill controller (176 of the 200 succeeded)
python imitate.py --out runs/imitation
python ppo.py --out runs/ppo_demo_bc --demo demos.npz --bc 2.0 --std 0.15 --envs 4096 --max_min 75
python ppo.py --out runs/ppo_gentle --demo demos.npz --bc 2.0 --bc_floor 0.3 --gentle 1 --std 0.12 --envs 4096 --max_min 80
python ppo.py --out runs/ppo_scratch --envs 4096 --max_min 90
```

The trained weights are not in the repository: the learned methods have to be trained first, the controllers and planners run right away. For the three harder tasks,
for example `python tasks/stack_skills.py 3` runs the hand-written stacking controller.

I trained PPO with `MJX_IMPL=warp MJX_WORLDS=4096` on one T4 GPU (16 GB).

| File | What it does |
|---|---|
| `station.py`, `task.py` | robot, bench and bottle; the shared task, senses, actions and success rule |
| `skills.py`, `agentic.py` | the skills in a fixed order; the planner that chooses between skills |
| `imitate.py`, `ppo.py`, `mjx_env.py`, `mpc.py` | the learning methods and the model predictive controller |
| `evaluate.py`, `results/` | held-out tests, one line per episode |
| `render_compare.py` | records episodes and makes the film |
| `tasks/` | the three harder tasks: one file per task and method, protocols, results |

Starts 0-39 are for tuning, 10000+ for demonstrations, 20000+ for imitation practice, 60000+ for validation, 70000-70099 for the final test.

## Credits and concepts used

- Robot models: [OpenArm](https://github.com/enactic/openarm_mujoco) by Enactic (Apache-2.0) and
  [Wuji Hand 2](https://github.com/wuji-technology/wuji-description) by Wuji Technology (MIT). They are linked, not included.
- Simulation: [MuJoCo, MJX](https://github.com/google-deepmind/mujoco) and MuJoCo Warp (Apache-2.0).
- Ideas: dataset aggregation, DAgger (Ross, Gordon and Bagnell 2011); proximal policy optimisation (Schulman et al. 2017); demonstrations inside
  the policy gradient (Rajeswaran et al. 2018); reference state initialisation (Peng et al. 2018); model predictive path integral
  control (Williams et al. 2017); damped least-squares inverse kinematics (Wampler 1986; Nakamura and Hanafusa 1986); Wilson score interval (Wilson 1927).

The code is my own. Full list of licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
