# Dexterous Hand Puzzles

**A bimanual OpenArm v2.0 with a five-finger Wuji Hand 2 learning to solve physical puzzles by touch, in simulation.**

![Shape sorter: blind push vs. spiral search vs. learned touch policy](media/shape_sorter_cross_3_methods.png)

The robot works without cameras. Everything it does comes from joint states and fingertip contact forces, the same signals a real hand with tactile pads would have. The project grows one skill at a time: grasping, then touch, then contact-rich insertion, then multi-step puzzles that need planning on top of manipulation.

| | |
|---|---|
| **Robot** | OpenArm v2.0 (2 × 7-DoF arms) + Wuji Hand 2 (20-DoF, 5 fingers) |
| **Simulator** | [SuperDex](https://github.com/facebookresearch/superdex) physics (Meta), MuJoCo for rendering |
| **Learning** | PPO (Stable-Baselines3), GRU / MLP classifiers (PyTorch) |
| **Sensing** | Fingertip and palm contact forces, joint positions. No vision. |
| **Hardware used** | One laptop: i7-11800H, RTX 3070 Laptop 8 GB, 16 GB RAM |

---

## Results so far

| # | Sub-project | Status | Headline result |
|---|-------------|--------|-----------------|
| 1 | [Pick and place](#1-pick-and-place) | Done | 50 / 50 scripted demos with a 1-number grasp synergy for 20 finger joints |
| 2 | [Touch sensing](#2-touch-sensing-material-and-slip) | Done | Material ID from a squeeze: **85 %** over 6 materials. Slip detector: **F1 0.90** |
| 3 | [Reflex grasp](#3-reflex-grasp) | Done (parked) | Slip-triggered tightening carried a steel cube the gentle grasp dropped |
| 4 | [Shape sorter: touch-guided insertion](#4-shape-sorter-touch-guided-insertion) | Done | **100 %** insertion success with a PPO policy at **~2 N** contact force |
| 5 | [Tower of Hanoi](#5-tower-of-hanoi) | In progress | Planner + self-checking execution; best run so far completes 3 of 7 moves |
| 6 | [Sliding-tile puzzle](#6-sliding-tile-puzzle) | Scripted baseline done | Solved a 10-move board end-to-end by fist-pushing; next: redo with the learned fingertip skill |
| 7 | [Touch-only fingertip grasp](#7-touch-only-fingertip-grasp) | Training | PPO policy that feels the object through the fingertip pads and holds it upright between thumb and fingers |

---

## 1. Pick and place

**What.** The right arm picks a 5 cm cube and places it at a random target. The 20 finger joints are driven by a single "grasp" value that blends an open-hand pose into a closed power grasp. Arm motion uses SuperDex's IK with position and orientation targets.

**Why.** Every later task needs a reliable grasp and a clean arm controller. SuperDex ships no controller for this arm–hand combination, so the joint gains and the synergy were tuned by hand.

**Result.** 50 / 50 successful demonstrations, recorded as joint and object trajectories (`data_openarm/`, kept out of git) for later imitation learning.

![Pick and place](media/openarm_pick_place.png) · [video](media/openarm_pick_place.mp4)

`src/openarm_pick_place.py`, `src/replay_openarm.py`, `src/mirror_render.py`

## 2. Touch sensing: material and slip

**What.** The Wuji model has no sensor components, but the physics engine reports the contact force on every body. Each fingertip pad and the palm become a force sensor. On top of that:
- **Material classifier.** A GRU reads 1 s of fingertip forces while the hand squeezes and lifts an object, and predicts what it is made of: steel, glass, plastic, wood, rubber or foam. The six materials differ in density, friction and stiffness.
- **Slip detector.** A small MLP looks at a 10-step window of force changes and flags when the object starts sliding.

**Why.** Touch is what lets a hand act without seeing, and every puzzle later relies on contact feedback.

**Result** (held-out episodes):

| Model | Metric |
|---|---|
| Material GRU | 85 % accuracy (steel, rubber, foam 100 %; plastic is confused with wood) |
| Slip MLP | precision 0.86, recall 0.95, F1 0.90 on 16 200 frames |

`src/openarm_touch.py`, `src/material_slip_task.py`, `src/train_material_slip.py`, `src/models/`

## 3. Reflex grasp

**What.** Three strategies carry a heavy steel cube through a shaky transport:
1. a gentle grasp
2. a strong grasp
3. a **reflex** grasp that starts gentle and tightens each time the slip detector fires

**Why.** It tests whether the learned slip signal is useful inside a control loop, not only as an offline classifier.

**Result.**
- Gentle: dropped the cube during the lift.
- Strong: kept hold but placed it 3.1 cm off target.
- Reflex: tightened 7 times and placed it 0.9 cm from target.

This line of work is parked for now in favour of puzzles.

![Reflex grasp](media/reflex_grasp_steel.png) · [video](media/reflex_grasp_steel.mp4)

`src/reflex_grasp.py`, `src/reflex_probe.py`, `src/render_reflex.py`

## 4. Shape sorter: touch-guided insertion

**What.** Meta's shape-sorter box from the SuperDex asset library: 12 pieces, 12 holes on five faces, and only a few millimetres of clearance. The task is to insert a held piece (triangle, square or cross) into its hole when the robot's belief about the hole is off by up to **7 mm and ±12°**, as it would be after imperfect perception.

The policy controls a compliant wrist (spring-damper pivots) in 1.5 mm / 1.5° steps at 20 Hz. It observes:
- contact force and torque
- how far the wrist springs are deflected
- how deep the piece is
- which shape it is holding

Reward is for depth, with penalties for time and for forces above 4 N.

**Why.** Peg-in-hole with uncertainty is the classic contact-rich manipulation benchmark. A scripted search either pushes too hard or gives up, and touch should do better.

**Result.** PPO reached 98 % after 250 k steps and **100 %** after 500 k steps (about 25 minutes on 8 CPU processes). On 20 hard seeds per shape, it was compared against two hand-written baselines:

| Method | Triangle | Square | Cross | Typical peak force |
|---|---|---|---|---|
| Blind push | 65 % | 35 % | 40 % | 8–16 N |
| Spiral search | 95 % | 60 % | 45 % | 5–9 N |
| **Learned touch policy** | **100 %** | **100 %** | **95 %** | **~2 N** |

The policy lines the piece up to within 0.4–1.9 mm and 1–2° before pushing in, using only force and deflection. The hole positions on each face were mapped from the asset meshes:

![Hole map](media/shape_box_holes.png)

[3-method comparison video](media/shape_sorter_cross_3_methods.mp4)

`src/puzzles/shape_insert_env.py` (Gymnasium env), `src/puzzles/train_insert.py` (resumable PPO), `src/puzzles/render_insert.py`, `src/puzzles/shape_box.py`

**Full-robot version.** `src/puzzles/openarm_shape_sorter.py` chains these steps on the whole robot:

pick → carry → measure in-hand offset → align → insert → release

The open problem is the grasp. A power grasp holds the small pieces tilted by 26–90°, and the scripted pinch knocks them over. This motivates sub-project 7.

## 5. Tower of Hanoi

**What.** Three wooden blocks of different sizes and three spots on the table. A recursive planner produces the 7-move solution. The robot then executes each move: pick, lift clear of all stacks, carry, re-measure how the block sits in the hand, and place it. After every move it reads the real stacks back from the physics, so a slipped block is caught instead of being assumed.

**Why.** It is the first puzzle where manipulation errors compound: a block placed 2 cm off can topple the next one. That forces the grasp, carry and place loop to be precise and self-checking.

**Status.** The best run so far completes moves 1–3. What was built and measured along the way:
- the carry height clears every stack, and the grasp is above the block centre so the fingers clear the block below
- a re-grasp check: if the block did not come up with the hand, pick it again
- a grip study (`grip_probe.py`): 5.0–5.7 cm cubes are held at grip 1.0, 6.4 cm cubes are not; held blocks hang about 5 cm off the grasp point
- placing by contact: lower the block's lowest corner to 2.5 cm, then creep down until it stops following the hand
- wrist levelling: the block pivots between the fingertips (3° → 28° during a carry), so the wrist is tilted the opposite way before placing; this brings it back to under 6°

What still breaks: the scripted power grasp leaves the block free to pivot, so stacking on a smaller block is unreliable. This is the same root cause as the full-robot shape sorter, and the motivation for training the grasp with RL (sub-project 7).

`src/puzzles/tower_of_hanoi.py`, `src/puzzles/render_hanoi.py`

## 6. Sliding-tile puzzle

**What.** A 2 × 3 board with five numbered tiles and one empty cell. Breadth-first search over all 360 reachable boards gives the shortest solution; the hardest board needs 21 slides, and test boards are drawn with 8–12. The hand closes into a fist and pushes one tile at a time into the gap. After each push the tiles are snapped to the grid from the physics state. If the board isn't what the plan expected, the planner re-plans from the real board.

**Why.** Pushing is a different contact skill from grasping. It needs no stable hold, so it isn't limited by the grasp problem in sub-projects 4–5. Combined with planning, it gives a long-horizon task where small errors add up and have to be corrected.

**How the pushing was made reliable.** Each step came from measuring what was going wrong:

1. **Measured the fist.** Its footprint near the table is about 8 cm × 9 cm, and it isn't centred on the hand's grasp point. Cells were spaced to 11 cm × 15 cm, so the fist fits between tiles.
2. **Contact model per direction.** A different part of the hand leads in each push direction: fingertips, thumb base, thumb or pinky side. The leading patch and its sideways offset were measured from the hand's link geometry, and every push is aimed so that patch hits the tile's centre line.
3. **Reach.** Pushing a far tile towards the robot puts the hand behind it, beyond the arm's comfortable reach. The board was moved closer to the body.
4. **Feedback, not one-shot pushes.** After each push the tile's remaining distance is measured and the hand keeps pushing in small steps. If the tile drifted sideways, a separate nudge pushes it back from the side.

**Result.** A 10-move board was solved end-to-end with the optimal plan. Across three test boards, 23+ consecutive pushes landed within 2 cm of their target cell. The remaining failures come from tiles that were rotated 20–30° by earlier pushes: a turned square meets the curved fist corner-first. **Limitations.** This version pushes with a closed fist. It solves the puzzle, but it isn't dexterous manipulation: the fingers and touch sensors play no part. It stays as a scripted baseline. The next version moves the tiles with the learned fingertip skill from sub-project 7.

![Sliding puzzle solved](media/sliding_puzzle_solved.png) · [video](media/sliding_puzzle_solved.mp4)

`src/puzzles/sliding_puzzle.py`, `src/puzzles/render_sliding.py`

## 7. Touch-only fingertip grasp

**What.** A grasp policy trained with PPO on a floating Wuji Hand 2. The hand is identical to the one on the OpenArm, mounted on a compliant base that follows a scripted arm motion: approach, descend, grasp, lift, then a fast, shaky carry.

- **Controls:** every finger separately (base flexion and curl), thumb opposition, and small wrist corrections.
- **Observes:** only what a real hand could sense: the contact-force vector on each fingertip pad and the palm in the hand's frame, its own joint angles, and the load felt at the wrist. It never sees the object's position.
- **Rewarded:** for holding the cube between the thumb and at least one fingertip, with the palm not touching, keeping it upright and not letting it slip.

Cube size, mass, yaw and the grasp aim are randomised every episode.

**Why.** The puzzles above kept failing on the same thing: a scripted grasp has no feedback, so the object pivots and slips. Here the hand has to learn to *feel* the object and adjust each finger, which is the dexterity the puzzles need.

**Baselines** (fixed test episodes): the hand-tuned power grasp holds the cube 75 % of the time, but tilted about 27° with 1.2 cm of slip (0 % success). A hand-tuned 3-finger pinch drops it every time.

`src/puzzles/grasp_carry_env.py` (Gymnasium env), `src/puzzles/train_grasp.py` (resumable PPO)

---

## Repository layout

```
src/
  openarm_pick_place.py     arm + hand controller, IK, grasp synergy (base class for all tasks)
  openarm_touch.py          fingertip / palm force sensors
  materials.py              6 physical materials (density, friction, stiffness)
  material_slip_task.py     data collection for material + slip
  train_material_slip.py    GRU material classifier, MLP slip detector
  reflex_grasp.py           slip-triggered grasp tightening
  mirror_render.py          renders SuperDex episodes with MuJoCo (SuperDex build has no camera renderer)
  pick_place.py             first baseline with a Franka FR3 + parallel gripper
  puzzles/
    shape_box.py            shape-sorter asset helpers (hole faces, solved poses)
    shape_insert_env.py     Gymnasium insertion env with a compliant wrist
    train_insert.py         PPO training: resumable, pause file, fixed-seed evaluation
    openarm_shape_sorter.py full-robot shape sorter
    tower_of_hanoi.py       Hanoi planner + robot execution
    sliding_puzzle.py       sliding-tile planner, contact model, feedback pushing
    render_sliding.py       video with a live board diagram
    runs/insert/best/       trained insertion policy (SB3 zip + VecNormalize stats)
  models/                   trained material and slip models
media/                      videos and stills
```

## Running it

1. Install SuperDex following its README, then point the scripts at its assets:
   ```
   set SUPERDEX_ASSETS_PATH=<superdex>\assets
   ```
2. Install the Python packages in the same environment: `pip install -r requirements.txt`
3. Examples:
   ```
   python src/openarm_pick_place.py                      # one pick-and-place episode
   python src/puzzles/train_insert.py                    # train the insertion policy (resumes if stopped)
   python src/puzzles/train_insert.py --eval-only        # evaluate the saved best policy
   python src/puzzles/tower_of_hanoi.py --log            # run the Tower of Hanoi, save the episode
   python src/puzzles/render_hanoi.py src/puzzles/data_hanoi/run_0.npz   # render it to MP4
   ```

Training is built to be stopped and resumed at any point. A `PAUSE` file or a crash leaves `runs/<name>/latest` and `state.json`, and the next start continues from there.

## Credits and licences

This repository contains only original code, results and renders. Robot models, the simulator and puzzle assets are **not** redistributed here; they come from their own projects:

- **SuperDex** physics and tools: Meta Platforms, Apache-2.0
- **OpenArm v2.0** robot model: Enactic, Apache-2.0
- **Wuji Hand 2** model: Wuji Technology, MIT
- **Shape-sorter box** and other puzzle assets: Meta Platforms, CC-BY-4.0. The renders in `media/` show these assets.
- **MuJoCo** (rendering): Google DeepMind, Apache-2.0
- **Stable-Baselines3** (MIT), **PyTorch** (BSD-3), **Gymnasium** (MIT)

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The original code here is under the [MIT License](LICENSE).
