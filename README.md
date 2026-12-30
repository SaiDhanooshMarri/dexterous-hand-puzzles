# Dexterous Hand Puzzles

**A bimanual OpenArm v2.0 with a five-finger Wuji Hand 2 learning to solve physical puzzles by touch, in simulation.**

![Shape sorter: blind push vs. spiral search vs. learned touch policy](media/shape_sorter_cross_3_methods.png)

The learned policies work without cameras: they use only joint states and fingertip contact forces, the same signals a real hand with tactile pads would have. The laptop task (section 11) adds a head camera to find the keys, and the scripted puzzle and tool tasks also read some object positions from the simulator, as each section says. The project grows one skill at a time: grasping, then touch, then contact-rich insertion, then multi-step puzzles that need planning on top of manipulation.

| | |
|---|---|
| **Robot** | OpenArm v2.0 (2 × 7-DoF arms) + Wuji Hand 2 (20-DoF, 5 fingers) |
| **Simulator** | [SuperDex](https://github.com/facebookresearch/project_superdex) physics (Meta), MuJoCo for rendering |
| **Learning** | PPO (Stable-Baselines3), GRU / MLP classifiers (PyTorch) |
| **Sensing** | Fingertip and palm contact forces, joint positions. A head camera in the laptop task only. |
| **Hardware used** | One laptop: i7-11800H, RTX 3070 Laptop 8 GB, 16 GB RAM |

---

## Results so far

| # | Sub-project | Status | Headline result |
|---|-------------|--------|-----------------|
| 1 | [Pick and place](#1-pick-and-place) | Done | 50 / 50 scripted demos with a 1-number grasp synergy for 20 finger joints |
| 2 | [Touch sensing](#2-touch-sensing-material-and-slip) | Done | Material ID from a squeeze: **85 %** over 6 materials. Slip detector: **F1 0.90** |
| 3 | [Reflex grasp](#3-reflex-grasp) | Done (parked) | Placed 25 of 35 cubes against 12 of 36 for a gentle grip, but no better than always squeezing hard (25 of 35); both fail on rubber and foam |
| 4 | [Shape sorter: touch-guided insertion](#4-shape-sorter-touch-guided-insertion) | Done | PPO policy inserted the piece in **120 of 120** new starts at **1.5-2.8 N**; spiral search managed 73 %, a blind push 52 % |
| 5 | [Tower of Hanoi](#5-tower-of-hanoi) | In progress | Planner + self-checking execution; best run so far completes 3 of 7 moves |
| 6 | [Sliding-tile puzzle](#6-sliding-tile-puzzle) | Scripted baseline done | Solved a 10-move board end-to-end by fist-pushing; superseded by 9 |
| 7 | [Touch-only fingertip grasp](#7-touch-only-fingertip-grasp) | Done | **31 of 40** new test episodes (77.5 %) through a shaky carry vs **0** for hand-tuned grasps, without ever seeing the cube |
| 8 | [Fingertip tile slide](#8-fingertip-tile-slide) | Done | **100 %** of tiles moved one cell with fingertips only (0 knuckle or palm contacts) vs **37.5 %** scripted |
| 9 | [Whole puzzle with fingertips](#9-whole-sliding-puzzle-with-fingertips) | Done | **20 of 20** new boards solved in the optimal number of moves, fingertips only (65 % without the re-centring nudge) |
| 10 | [Fingertip touch images](#10-fingertip-touch-images) | Done (v1) | 8×8 pressure and surface-tilt images on every fingertip; tells a flat face from an edge or a marker-thin rod |
| 11 | [Typing an e-mail on a laptop](#11-typing-an-e-mail-on-a-laptop) | Done (v1) | Keys found by camera (41/41, 0.5 mm error); the e-mail typed **exactly in 6 of 7 runs**, fingertips only |
| 12 | [Whiteboard: erase and rewrite](#12-whiteboard-erase-and-rewrite) | Done (v1) | One hand erases "HELLO" (**90 %**), the other writes "ROBOT" (**92-95 %** of the letters, **0 breaks**) with a marker in a fingertip grip; 6 of 6 varied runs, no drops |
| 13 | [Open a water bottle and pour a glass](#13-open-a-water-bottle-and-pour-a-glass) | Done (v1) | Cap unscrewed with a fingertip tripod, glass poured to within **2.1 points** of the target, **8 of 8** varied runs with no drop or crush; fixed weak and strong grips fail **4 of 4** |
| 14 | [Learning methods compared](#14-learning-methods-compared) | Done | Imitation, PPO, MPC and planners on the same tasks and starts. PPO from demonstrations: insertion **99.6 %**, stacking **99.6 %**, pouring **95.6 %** while something goes wrong |
| 15 | [Two-arm lab](#15-two-arm-lab) | Done (lab), cap task round 2 | 1-5 identical two-arm stations. Learned grip: dropped **0.7 %** of 300 test holds with **40 % less force** than a fixed 5 N grip. Two-hand bottle cap: round 1 no gain over a fixed 8 N grip; round 2, a learned correction on that grip, small gain (**96 %** vs 93 % loosened, reward +0.22 [+0.02, +0.47]) |

---

## 1. Pick and place

**What.** The right arm picks a 5 cm cube and places it at a random target. The 20 finger joints are driven by a single "grasp" value that blends an open-hand pose into a closed power grasp. Arm motion uses SuperDex's IK with position and orientation targets.

**Why.** Every later task needs a reliable grasp and a clean arm controller. SuperDex ships no controller for this arm–hand combination, so the joint gains and the synergy were tuned by hand.

**Result.** 50 / 50 successful demonstrations (`results/pick_place.json`), recorded as joint and object trajectories (`data_openarm/`, kept out of git) for later imitation learning.

![openarm pick place (animated preview)](media/openarm_pick_place.gif)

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

**What.** The hand picks up a cube, carries it with a deliberate side-to-side shake and sets it down. I compared three grips:
1. a **gentle** fixed grip
2. a **strong** fixed grip, as hard as the hand goes
3. a **reflex** grip that starts gentle and tightens one notch each time the slip detector fires

**Why.** It tests whether the learned slip signal is useful inside a control loop, not only as an offline classifier.

**Result.** Six materials, six starts per material and grip. A cube counts as placed if it was never dropped and ended within 4 cm of the goal:

| Cube | Gentle | Strong | Reflex |
|---|---|---|---|
| Steel | 0 / 6 | 6 / 6 | 6 / 6 |
| Glass | 0 / 6 | 6 / 6 | 6 / 6 |
| Plastic | 0 / 6 | 6 / 6 | 6 / 6 |
| Wood | 0 / 6 | 6 / 6 | 6 / 6 |
| Rubber | **6 / 6** | 1 / 6 | 0 / 6 |
| Foam | **6 / 6** | 0 / 5 | 1 / 5 |
| **All** | **12 / 36** | **25 / 35** | **25 / 35** |
| Mean squeeze force | 7.8 N | 68.8 N | 65.7 N |

- **What worked:** the reflex rescued all 24 hard cubes (steel, glass, plastic, wood) that the gentle grip dropped.
- **What didn't:** it is not better than simply squeezing hard. It tightened seven times in every single episode, so it always ended up at full strength.
- **Rubber and foam:** these were fine with the gentle grip. The reflex tightened anyway, and the cube ended too far from the goal.

So the detector sees slip, but it also fires when nothing needs fixing, and the reflex has no way to loosen again. A useful version needs a detector trained on more soft-object carries, and a grip that relaxes when the slip stops.

The log ends two episodes short of the planned 108, so foam has five runs for two of the grips. Every episode is in `results/reflex_benchmark.json`.

The video shows one steel run. The gentle grip drops the cube, the strong grip ends 3.1 cm off target, and the reflex grip ends 0.9 cm off. The strong run is labelled "missed" there because I judged that video with a tighter limit than the 4 cm used in the table.

This line of work is parked for now in favour of puzzles.

![reflex grasp steel (animated preview)](media/reflex_grasp_steel.gif)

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

**Result.** PPO reached 98 % after 250 k steps and **100 %** after 500 k steps (about 25 minutes on 8 CPU processes), measured on the fixed set of starts I also used to pick the best checkpoint. For a fair comparison I then ran it against two hand-written baselines on 40 new starts per shape that it had never been tested on:

| Method | Triangle | Square | Cross | Typical peak force |
|---|---|---|---|---|
| Blind push | 31 / 40 | 17 / 40 | 15 / 40 | 7–16 N |
| Spiral search | 36 / 40 | 27 / 40 | 25 / 40 | 4–8 N |
| **Learned touch policy** | **40 / 40** | **40 / 40** | **40 / 40** | **1.5–2.8 N** |

Forces are the average peak over the 40 runs. The numbers are in `src/puzzles/runs/insert/comparison.json`, and `python src/puzzles/train_insert.py --eval-only` repeats the test.

The policy lines the piece up before pushing in, using only force and deflection. The hole positions on each face were mapped from the asset meshes:

![Hole map](media/shape_box_holes.png)

![shape sorter cross 3 methods (animated preview)](media/shape_sorter_cross_3_methods.gif)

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

**Result.** A 10-move board was solved end-to-end with the optimal plan. Across three test boards, 23+ consecutive pushes landed within 2 cm of their target cell. The remaining failures come from tiles that were rotated 20–30° by earlier pushes: a turned square meets the curved fist corner-first. **Limitations.** This version pushes with a closed fist. It solves the puzzle, but it isn't dexterous manipulation: the fingers and touch sensors play no part. It stays as a scripted baseline. The fingertip version is sub-projects 8 and 9.

![sliding puzzle solved (animated preview)](media/sliding_puzzle_solved.gif)

![Sliding puzzle solved](media/sliding_puzzle_solved.png) · [video](media/sliding_puzzle_solved.mp4)

`src/puzzles/sliding_puzzle.py`, `src/puzzles/render_sliding.py`

## 7. Touch-only fingertip grasp

**What.** A grasp policy trained with PPO on a floating Wuji Hand 2. The hand is identical to the one on the OpenArm, mounted on a compliant base that follows a scripted arm motion: approach, descend, grasp, lift, then a fast, shaky carry.

- **Controls:** every finger separately (base flexion and curl), thumb opposition, and small wrist corrections.
- **Observes:** only what a real hand could sense: the contact-force vector on each fingertip pad and the palm in the hand's frame, its own joint angles, and the load felt at the wrist. It never sees the object's position.
- **Rewarded:** for holding the cube between the thumb and at least one fingertip, with the palm not touching, keeping it upright and not letting it slip.

Cube size, mass, yaw and the grasp aim are randomised every episode.

**Why.** The puzzles above kept failing on the same thing: a scripted grasp has no feedback, so the object pivots and slips. Here the hand has to learn to *feel* the object and adjust each finger, which is the dexterity the puzzles need.

**Result.** The policy outputs corrections on top of the hand-tuned power grasp. Success means the cube is still held at the end, by the thumb and at least one fingertip, with the palm off it, tilted less than 10° and slipped less than 1.5 cm. Scores are on 40 new test episodes that played no part in training or in choosing the best policy:

| Method | Success | Held | Tilt | Slip |
|---|---|---|---|---|
| Hand-tuned power grasp | 0 % | 82.5 % | 26° | 1.4 cm |
| Hand-tuned 3-finger pinch | 0 % | 0 % | – | – |
| **Learned touch policy** | **77.5 %** | 87.5 % | **6.1°** | **0.5 cm** |

My first test gave 91.7 % on 24 episodes, but 12 of those had also been used to pick the best policy. The new test is the fair one. Any percentages shown in the video come from the first test.

The best policy came after only 0.2 M steps, about 1.5 hours on 6 CPU processes. Training longer didn't improve it. In the video, contacts are coloured by which part of the hand makes them. One honest detail: the side of the thumb (its lower segments) also presses on the cube, so this is a fingertip grasp helped by the thumb, not a pure thumb-tip pinch.

![fingertip grasp baseline vs learned (animated preview)](media/fingertip_grasp_baseline_vs_learned.gif)

![Learned fingertip grasp](media/fingertip_grasp_learned.png) · [video: power grasp vs learned](media/fingertip_grasp_baseline_vs_learned.mp4)

`src/puzzles/grasp_carry_env.py` (Gymnasium env), `src/puzzles/train_grasp.py` (resumable PPO), `src/puzzles/render_hand_results.py`, `src/puzzles/runs/grasp/best/`

## 8. Fingertip tile slide

**What.** The dexterous version of the sliding-tile move. The hand looks down at the board and hooks the index and middle fingertips behind the far edge of a tile, with the other fingers curled away. It then draws the tile one cell (5 cm) towards the palm and lets go. That's how a person slides a tile with their fingers. The pull goes in any of four directions, and neighbouring tiles sit close beside the lane.

The fingertips *pull* rather than push because of where the sensors are: the Wuji Hand's touch pads are on the palm side of the fingertips. A pull presses the pad against the tile, so the hand can feel it; a push would land on the fingernail and give no signal.

- **Contact rule:** every contact is labelled by the hand link that makes it. An episode only counts if nothing but fingertip segments ever touched the tile: a single knuckle or palm contact is a failure.
- **Success** also needs the tile to end within 8 mm of the target cell, twisted less than 8°, with the neighbours left alone.
- **Policy:** small corrections (±6 mm, ±6°, finger flex) on top of a scripted fingertip draw. It sees pad forces and joint angles only, never the tile's position.

**Why.** Sub-project 6 solved the puzzle with a fist. This puts the fingers and the touch sensors back in charge of the contact.

**Result** (40 new test episodes, all four directions; none were used in training or to choose the policy):

| Method | Success | Fingertips only | Position error | Twist |
|---|---|---|---|---|
| Scripted draw | 32.5 % | 100 % | 0.52 cm | 9.4° |
| Scripted draw + stop on touch | 37.5 % | 100 % | 0.65 cm | 8.5° |
| **Learned touch policy** | **100 %** | **100 %** | **0.33 cm** | **1.9°** |

The scripted versions mostly fail on twist: an uneven pull rotates the tile. The learned policy balances the two fingertips by feel.

**What it took.** The first training run never beat the script: its corrections could move the fingertip ±2 cm and the wrist ±20°, far beyond the 8 mm / 8° tolerances. Random exploration on that scale kept shoving the tile out of its lane. Two changes fixed it:
- shrinking the correction range to ±6 mm / ±6°
- starting the policy as exactly the scripted draw (zero-initialised output)

With those, it passed the baseline within 50 k steps and reached 100 % by 100 k steps.

![fingertip tile slide baseline vs learned (animated preview)](media/fingertip_tile_slide_baseline_vs_learned.gif)

![Fingertip tile slide](media/fingertip_tile_slide_learned.png) · [video: scripted vs learned](media/fingertip_tile_slide_baseline_vs_learned.mp4)

`src/puzzles/fingertip_slide_env.py` (Gymnasium env), `src/puzzles/fingertip_slide_scripted.py` (baselines), `src/puzzles/train_fingertip.py` (resumable PPO), `src/puzzles/runs/fingertip_slide/best/`

## 9. Whole sliding puzzle with fingertips

**What.** Sub-project 6's puzzle, solved again, this time with the learned fingertip move from sub-project 8 in place of the fist. The same breadth-first planner finds the shortest sequence of slides. For each slide the hand turns so that its pulling direction matches the slide, hooks its fingertips behind the tile and runs the learned policy. It then lifts clear and moves on. After every slide the board is read back from the physics and re-planned if it isn't what the plan expected. A check runs on every physics step: if any knuckle or the palm touches any tile at any time, the whole run counts as a failure.

**Design choices.**
- **Board spacing.** The fingertip goes down *behind* the tile, so the cell behind it has to be free. On a tight 5 cm grid that blocks most moves: only 6 of the 360 possible boards stay solvable. The board uses an 8 cm pitch, worked out from the fingertip's width, the policy's ±6 mm correction range and a 3 mm margin.
- **Reuse, no retraining.** An 8 cm slide is done as the trained 5 cm draw plus a 3 cm second draw, each starting from where the tile really is. The policy gets exactly the observations it was trained on.

- **Re-centring nudge.** Before each slide the solver checks the tiles that matter for that move. If one has drifted more than 4 mm, the fingertips give it a short, gentle pull back into place: 5 mm deep and 1.5 cm/s. The hand yaws slightly at touch-down so both pads land together and the tile doesn't twist.

**Result** (20 new random boards, seeds 100–119, 10.8 slides each on average):

| | Without the nudge | **With the nudge** |
|---|---|---|
| Boards solved | 13 / 20 (65 %) | **20 / 20 (100 %)** |
| Slides used | optimal on every solved board | **optimal on every board** |
| Knuckle or palm contacts | 0 | **0** |
| Re-plans needed | 0 | 0 |
| Run time for 20 boards | 36 min | 39 min |

**What it took.** The first version, tested on 4 boards, solved 3. The fourth stopped safely at slide 8 of 10: an earlier draw had left a tile a few millimetres off-centre, leaving only 2.9 mm behind it for the fingertip. The solver refuses to jam a finger into a gap that small. On 20 boards, that same failure stopped 7 of them. The nudge fixes it. Across the 20 boards it made 40 corrections, each within 0.13 mm of the wanted distance and all with fingertips only. My first nudge twisted every tile by 6–8° in the same direction, because one fingertip reached the face before the other. A small hand yaw at touch-down brought that down to 1.5° on average.

![fingertip puzzle solved (animated preview)](media/fingertip_puzzle_solved.gif)

![Whole puzzle with fingertips](media/fingertip_puzzle_solved.png) · [video: 12 slides, fingertips only](media/fingertip_puzzle_solved.mp4)

`src/puzzles/fingertip_puzzle_solver.py`, `src/puzzles/render_fingertip_puzzle.py`, `src/puzzles/runs/fingertip_puzzle/`

**Next.**
- Reduce the draw's own sideways drift (up to 12 mm on some moves), so fewer nudges are needed.
- Read the board from a camera instead of from the physics. Today the fingers work by touch alone, but the planner reads tile positions from the simulator.
- Mount the hand back on the OpenArm.
- Reuse the learned grasp for the Tower of Hanoi and the full-robot shape sorter.

---

## 10. Fingertip touch images

**What.** Until now the hand's sense of touch was one force arrow per fingertip, which says how hard but not *where* or *what shape*. Real research hands use camera-based touch sensors such as GelSight and DIGIT, which see a pressure image of the contact. This sub-project gives every fingertip pad that kind of sensor in simulation.

**How.** The physics engine reports each contact on the pad as hundreds of small samples, each with a position, surface normal and force; together they sum exactly to the total contact force. Each pad has a 15 × 20 mm sensing patch, measured from its mesh. Every step the samples are spread onto an 8 × 8 grid (16 × 16 optional), with a little blur standing in for the soft gel. From that the sensor produces:
- a **pressure image** per fingertip, giving a (5, 8, 8) stack for the whole hand;
- a **surface-tilt map**, like GelSight's normal map;
- **features**: total force, centre of pressure, contact area, elongation and its angle, curvature radius, shear, and a slip flag.

**Result** (index fingertip pressing at 2.5 N, then dragging 4 cm):

| Touching | Contact area | Contact shape | Surface-tilt spread | Curvature radius |
|---|---|---|---|---|
| Flat box face | 121 mm² | round (elongation 1.1) | 6° | 36 mm (flat) |
| Box edge | 69 mm² | a line across the finger (2.2) | 24° | 2.5 mm |
| 12 mm marker | 75 mm² | a line across the finger (2.0) | 20° | 3.7 mm |

A flat face and a line contact are easy to tell apart. An edge and a round marker give similar pressure images, but the tilt map separates them: a sharp step for the edge, a smooth ramp for the marker.

![Fingertip touch images](media/tactile_demo.png)

**Honest limits.**
- This is a contact-geometry model, not an optical simulation of a gel. The pads are rigid, and there is no lighting, sensor noise or calibration against a real sensor.
- The curvature reads low on round objects because of the mesh facets (3.7 mm for a 6 mm radius).
- The slip flag matched true slip on the flat face, but missed most of it on the edge and the marker, so the true slip speed is kept as a training label instead.
- In the fourth test, a marker laid along the finger, the fingertip rolled off it at this angle. A steeper finger did catch it, and showed the contact turned 90°.
- Reading all five pads costs about 25 ms per control step, so tasks should attach only the fingers they use.

`src/puzzles/tactile.py`, `src/puzzles/tactile_demo.py`

**Next.** Use the touch images as policy input for the next tasks: writing with a marker, and two hands wiping a surface with a duster.

---

## 11. Typing an e-mail on a laptop

![Two hands typing an e-mail on a laptop (animated preview)](media/laptop_typing_email.gif)

**What.** Two hands sit at an open laptop and type a short e-mail from a typed instruction: `type: "hi team, robot typing test. regards"`. The text appears on the laptop screen as it's typed.

**Why.** Typing is an everyday task that needs every part of the system at once:
- **seeing** where the keys are;
- **placing** a fingertip within a few millimetres;
- **feeling** when a key has clicked;
- **coordinating** two hands in a small space.

**How.**
- **The laptop:**
  - 41 keys on spring joints with real travel. Each key registers at 1.2 mm of its 2 mm stroke, with hysteresis and debounce, like a real keyswitch.
  - The screen shows the registered text.
- **Perception:**
  - A head camera looks at the keyboard. The key positions come from the image, not from the simulator: key caps are segmented, the printed letters are read, and a keyboard layout is fitted to correct misreads.
  - Results: **41 of 41 keys found**, key-centre error **0.52-0.57 mm** (max 0.81 mm).
  - Letters read alone are 80-85 % right; the layout fit brings this to 100 %.
- **Typing:**
  - Each key is assigned a finger by touch-typing zones. The hand moves above the key, presses straight down, and lifts when the fingertip force and the key travel show a click.
  - If a key doesn't register, it retries.
  - The two hands take turns, so they never collide.
- **Instructions:** a small parser turns the typed command into the keystroke sequence. It's a hand-written interface, not a learned vision-language model.

**Result** (7 runs, the same e-mail, `results/laptop_typing.json`):

| Key positions from | Fingers | Runs | Character error rate | Wrong keys | Speed |
|---|---|---|---|---|---|
| Camera | touch-typing zones | 3 | 0, 2.9 %, 0 (one missed "p") | 0 | about 10 WPM |
| Camera | index fingers + thumb | 1 | 0 | 0 | about 10 WPM |
| Simulator ground truth | touch-typing zones | 3 | 0, 0, 0 | 0 | about 10 WPM |

- Every key press was made with a fingertip: **100 % of contact steps**, with no knuckle or palm presses.
- Fingertips land 1.6-2.2 mm from the key centre on average.
- Camera-detected keys typed as well as the ground-truth positions.

**What it took.** Most failures were geometry, not control:
- the hands were spawned rotated, so one finger jammed far off its key;
- the low-poly key caps let fingertips sink in without pressing the key;
- a move that was too fast made the hand lag and hit the neighbouring key;
- a hover height that was too low pressed keys on the way in.

Fixing those took the error rate from frequent misses to 0-1 wrong characters.

**Honest limits.**
- When a key doesn't register, the retry checks the keyboard's registered text, not the screen pixels.
- The hands float on compliant mounts rather than arms.
- There are no capital letters, and the speed is about 10 WPM.
- The camera image is clean, and the camera's pose is known.

`src/puzzles/laptop_typing_env.py`, `laptop_perception.py`, `laptop_probe.py`, `render_laptop.py` · Video: [media/laptop_typing_email.mp4](media/laptop_typing_email.mp4)

**Next.** Read the screen with the camera to confirm each character; Shift for capitals; a learned policy for faster typing; and a real vision-language-action model taking the instruction.

---

## 12. Whiteboard: erase and rewrite

![Left hand erases HELLO, right hand writes ROBOT (animated preview)](media/whiteboard_write_erase.gif)

**What.** A whiteboard has "HELLO" written on it. The left hand picks up a felt eraser and rubs the word off. Then the right hand picks up a marker and writes "ROBOT".

**Why.** Writing and erasing are everyday tool use:
- the tool has to sit still in the fingers while the arm moves it;
- the contact force has to stay in a narrow band: too light and the ink skips, too hard and the grip slips;
- two hands have to share the job.

**How.**
- **Ink you can see:** the board carries a pool of thin ink marks. A mark appears wherever the felt nib presses on the board above a force threshold, and consecutive marks join into strokes. The eraser fades the marks under its pad in proportion to pressure and rubbing distance.
- **Letters:** each letter is a few single-stroke pen paths, written for this project (no font files).
- **Marker grip:**
  - a human tripod grip: thumb, index and middle fingertips, with the ring and little fingers curled away;
  - nib force is held around 1 N by force control, and the motion follows the letter paths.
- **Eraser grip:**
  - thumb on one side, index and middle fingers on the other, ring and little fingertips bracing the top;
  - pressed flat at about 2.8 N and rubbed in long back-and-forth strokes.

**Result** (full sequence, 6 runs varying the word's height on the board, the right hand's start delay and the marker friction, `results/whiteboard.json`):

| | Mean | Range over 6 runs |
|---|---|---|
| HELLO erased | 89.8 % | 89.4-89.9 % |
| ROBOT letter path inked | 93.8 % | 91.8-94.9 % |
| Line breaks | 0 | 0 in every run |
| Ink distance from the letter path | 1.40 mm | 1.35-1.52 mm |
| Marker dropped | never | 0 of 6 |
| Non-fingertip contact, marker / eraser | 0.7 % / 1.5 % | marker 0-3.9 % |

**What it took.**
- The first full runs dropped the marker near the end, and knuckles touched the marker in 62 % of the held steps.
- The cause was a marginal grip, not the left hand: the same right hand alone could succeed or fail depending only on how long it waited before starting.
- Moving the grip 11 mm lower on the marker and changing how the index finger closes made the grip robust and fingertip-only.
- Stronger ring and little-finger bracing cut the eraser's knuckle contact from 43 % to 1.5 %.

**Honest limits.**
- The variation runs changed the writing side only. The board, eraser and left-hand motions were the same each time, so the erase result hasn't been stress-tested yet.
- The ink is a visual model, not a fluid simulation.
- The hands float on compliant mounts rather than arms.
- The controller is scripted. A PPO residual for nib force is set up but not trained yet, because the scripted force control already holds 1.01 ± 0.15 N.

`src/puzzles/whiteboard_env.py`, `whiteboard_strokes.py`, `wb_probe.py`, `render_whiteboard.py` · Video: [media/whiteboard_write_erase.mp4](media/whiteboard_write_erase.mp4)

**Next.** Vary the board and eraser poses, write longer sentences, add cursive joins, and have both hands work at the same time.

---

## 13. Open a water bottle and pour a glass

![Right hand unscrews the cap, left hand pours a glass of water (animated preview)](media/bottle_open_pour.gif)

**What.** Two hands, one plastic water bottle and an empty glass. The left hand picks the bottle up with its fingertips. The right hand unscrews the cap with a thumb, index and middle finger tripod, regripping between turns, and puts the cap down on the table. The left hand then pours the glass to a target level and stands the bottle back up.

**Why.** It looks simple, but grip force has to be just right:
- too weak and the bottle slides out once it leaves the table;
- too strong and the thin plastic wall dents and pushes the water out over the hand;
- the right amount keeps changing as the cap twists, the bottle tilts and the water leaves.

People solve this by feel, so the left hand does too.

**How.**
- **Touch-driven grip.** The left hand's grip force follows what its fingertips feel: the load they carry (force plus twisting moment), with a safety margin, raised when the contact starts to creep. It is firmer while the cap is twisted and capped at 21 N on the thumb, below the 25 N at which the wall buckles.
- **Fingertip grasp from geometry.** A sweep of the fingertip kinematics and a small search found a C-shaped grasp: thumb pad on the near side, three fingertips round the far side, palm clear of the bottle.
- **Cap thread.** The cap rises 3 mm per turn, with stick-slip thread friction (0.055 N m to break away, then 0.035 N m), and comes free after 1.5 turns. The twist reaches the holding hand.
- **Water.** Physics-engine spheres were too slow and fell through the thin glass wall, so the water is my own particle model: 5 mm drops with position-based dynamics, an air-limited "glug" outflow through the neck and a Torricelli exit speed. Its weight goes back into the bottle, so the grip feels the water and the load drops as it is poured. Calibrated at 0.83 mL per drop.
- **Squeezable wall.** Each fingertip dents the wall in proportion to its force. A dent past the buckling point is permanent and squeezes water out.
- **Pour control.** Tilt until the first drops leave, then hold about 70 drops per second, stop early enough to allow for the water still in the air, and tilt back.

**Result** (8 randomised episodes for the touch-driven grip and 4 for each fixed grip, fingertip friction 0.30-0.65, fill target 40-70 %, `results/bottle.json`). I tuned the touch-driven grip on these same 8 episodes, so this is not a held-out test:

| | Touch-driven grip | Fixed weak grip (3.8 N thumb) | Fixed strong grip (28 N thumb) |
|---|---|---|---|
| Cap removed | 8 of 8 | 4 of 4 | 4 of 4 |
| Glass filled | within 2.1 points of the target on average | 0 % (dropped on the lift) | 6-11 % |
| Spilled | 0.8-6.6 mL | - | 280-325 mL |
| Bottle dropped | 0 of 8 | 4 of 4 | 2 of 4 |
| Wall crushed | 0 of 8 | 0 of 4 | 4 of 4 |
| Contact by fingertips only | at least 99 % of the time | | |

The video run took the cap off in 20 s, filled the glass to 62.9 % (target 60 %) and spilled 1.7 mL.

**What it took.**
- Using each finger's shear as the load signal was a runaway loop: on a curved bottle the squeeze itself looks like shear, and the targets climbed to 1000 N. A vector sum of all fingertip forces cancels the squeeze out.
- Uncapping with the bottle standing on the table made it pivot out of the grip. Lifting it 1.5 cm first, as people do, fixed it.
- The first version dropped slippery bottles after the pour (4 of 8 at low friction). Slowing down didn't help. The real cause was that the load estimate missed the twisting moment of a tilted bottle with water sloshing inside. Counting the moment fixed all 8.

**Honest limits.**
- SuperDex's soft contacts creep under a steady load, so fingertip static friction is added as a force-limited spring. If the load needs more than friction allows, the bottle really slides.
- The cap is lightly closed with no tamper ring. A sealed bottle needs about 1 N m, more than these fingertips can apply.
- The water is a particle model, not a full fluid solver, and the dent-to-water coupling runs one way only.
- The hands float on compliant mounts, and the controller is a scripted reflex. A PPO residual isn't trained yet, because one episode costs about 3 minutes of CPU.

`src/puzzles/bottle_pour_env.py`, `bottle_probe.py`, `bottle_grasp_design.py`, `bottle_sphere_bench.py`, `render_bottle_pour.py` · Video: [media/bottle_open_pour.mp4](media/bottle_open_pour.mp4)

**Next.** A sealed cap with a tamper ring, a soft bottle simulated as a shell, and a learned residual on top of the reflex once episodes run faster.

---

## 14. Learning methods compared

**What.** One arm and hand, four tasks (pick and place, insertion by touch, stacking cups, pouring a wanted amount), and the same starts for every method:
imitation learning, PPO, model predictive control, a rule-based planner, and a planner that calls learned skills.

**Why.** Most demos show one method on its own task. I wanted to see which one I should reach for, and when.

![Five methods pour a wanted amount](media/five_methods_pour.png)

[Insertion](media/five_methods_insert.mp4) · [Stacking](media/five_methods_stack.mp4) · [Pouring](media/five_methods_pour.mp4)

| Success while something goes wrong | Insertion by touch | Stacking | Pouring |
|---|---|---|---|
| **PPO from demonstrations** | **99.6 %** | **99.6 %** | 95.6 % |
| Imitation | 77 % | 95 % | 95 % |
| Planner with learned skills | 74 % | 96 % | **99.8 %** |
| Rule-based planner | 96 % | 98 % | **100 %** |
| Model predictive control | 1 % | 0 % | 0 % |

**Result.** PPO that starts from demonstrations is about three times as fast as the controller it learned from and the best at insertion and stacking, but it pushes harder and spills a
little. The written rules win at pouring. PPO without demonstrations never succeeded, and my MPC is too weak for these tasks. Object positions come from the
simulator. All numbers, limits and code: [methods-compare/arm-vla/compare](methods-compare/arm-vla/compare/README.md).

---

## 15. Two-arm lab

**What.** One reusable workbench for every hand task from now on: an OpenArm v2.0 torso with both arms, two Wuji Hand 2 hands and a bench.
`make_lab(stations=1..5)` puts up to five identical stations side by side, one process each. A new task brings only its objects, its start and its success test.
On it, three trained tasks so far: holding an object just firmly enough, a fair rematch against a repaired hand-written reflex, and two hands loosening a bottle cap.

**Why.** Each earlier project had its own bench, its own robot setup and its own idea of a touch sensor, so every new task started from zero and nothing
was comparable. The lab fixes the robot, the sensors (seven kinds, one config file) and the test rules once.

![Five stations in one room](lab/pictures/lab_row.jpg)

**The lab itself.** The same seed gives the same episode bit for bit, alone or in a row of five, and after saving and loading a state. Speed grows with the
number of stations: 110 physics steps/s for one, 485 for five (140 to 700 MB). Scripted cube and bottle tasks succeed 20 of 20 times each. A sensor study
asked which kind of touch notices slip first: a simulated gel skin caught 89 % of slides within 5 mm, plain fingertip force 53 %, all senses together 99 %,
each with at most 2 % false alarms. Details, the sensor table and the API: [lab/README.md](lab/README.md).

### Hold it just firmly enough

Thumb and three fingertips hold a block of unknown weight (120-400 g) and friction (0.35-0.9). During the hold, weight may be poured in and the arm may shake.
A small network sets the grip force 50 times a second from touch (fingertip force, gel skin) and joint sensors only, with no object pose, weight or friction. It first imitates a teacher that knows the weight and friction (DAgger), then PPO trims the force.
The rules, the seeds and the final test were fixed before training; the final test was run once, 300 episodes, the same for every method.

[Watch: fixed 3 N vs learned grip, two test episodes](lab/videos/grip_learned_vs_fixed3.mp4) (22 s, half speed). The fixed grip drops the block both times, the learned grip holds.

| Method | Dropped | Force / smallest force that holds |
|---|---|---|
| **Learned grip (imitation + PPO)** | **0.7 % [0.2-2.4]** | **1.51** |
| Imitation only | 0.7 % [0.2-2.4] | 1.63 |
| Teacher that knows weight and friction | 0.7 % [0.2-2.4] | 1.61 |
| Fixed 3 N | 29.3 % [24.5-34.7] | 1.55 |
| Fixed 5 N | 1.7 % [0.7-3.8] | 2.53 |
| Fixed 8 N | 0.0 % [0.0-1.3] | 4.02 |

Brackets are 95 % intervals. A firm grip never drops anything, so drops and force are always reported together.

* **Same drops as a fixed 5 N grip, with 40 % less force.** The paired difference in drops is -1.0 points [-2.3, 0.0], so no clear difference there;
  the force saving is clear. A fixed 3 N grip uses about as little force as the network and drops 29 % of the blocks.
* **PPO lowered the force but not the drops** compared with imitation alone (force ratio 1.51 vs 1.63, drops equal).
* **Every kind of touch helps.** Networks that imitate with one sense only drop more: gel skin 3.0 %, joints 5.7 %, fingertip force 9.0 %, no touch at all 15.3 %.

**A fair rematch against a hand-written reflex.** My first reflex dropped 81 % of the blocks, worse than a constant 3 N, so beating it meant nothing.
I rebuilt it to grip in proportion to the load on the wrist, tuned it, and tested everything again once on 300 new episodes:

| Method (new test seeds) | Dropped | Force / smallest force that holds |
|---|---|---|
| **Learned grip** | **0.3 % [0.1-1.9]** | **1.45** |
| Repaired reflex (grip in proportion to the load) | 33.3 % [28.2-38.8] | 2.05 |
| Old reflex | 83.0 % [78.3-86.8] | 1.52 |
| Fixed 5 N | 1.7 % [0.7-3.8] | 2.37 |

The learned grip drops 33 points fewer blocks than the repaired reflex and needs 30 % less force. One honest limit: the reflex settings were picked by reward on
tuning episodes, and the winning setting does not use the slip boost; tuning it on drops instead might give a stronger reflex.

### Two hands loosen a screw cap (round 1)

The left hand holds a 48 mm bottle, the right hand pinches the 50 mm cap with thumb, index and middle finger and turns it in strokes of 55 degrees.
Success: a full turn within 40 s with the bottle upright. Thread friction changes every episode; the simulator has no screw joint, so the cap does not rise.
The motion is scripted. The network decides how firmly the right hand pinches, 50 times a second, from fingertip force, joint torque and joint position.

| Method (100 test episodes) | Loosened | Tipped or lost | Mean grip |
|---|---|---|---|
| Learned grip (imitation + PPO) | 64 % [54-73] | 16 % | 3.9 N |
| Imitation only | 50 % [40-60] | 28 % | 4.3 N |
| Teacher that knows friction and thread | 43 % [34-53] | 26 % | 4.5 N |
| Fixed 3 N | 60 % [50-69] | 13 % | 3.0 N |
| **Fixed 8 N** | **91 % [84-95]** | 5 % | 8.0 N |
| Fixed 12 N | 98 % [93-99] | 2 % | 12.0 N |

**No gain.** Training beat imitation (+14 points) and the privileged teacher, but not a plain fixed grip: fixed 8 N loosened 91 % of the caps and also scored
the higher reward (difference -1.8 [-3.3, -0.4]). The reward made grip force expensive, so the network learned to hold lightly and lost strokes to slip.
The data is small (0.6 M PPO steps, choice on 48 episodes, final test on 100), and two one-sense comparisons were lost to a machine restart.

### Two hands loosen a screw cap (round 2)

Same task, new idea: keep the fixed 8 N grip and let the network learn only a small correction on top of it (a residual).
The choice between checkpoints used 32 episodes; the final test used 100 new episodes (seeds from 310000), the same for every method.

| Method (100 new test episodes) | Loosened | Tipped or lost | Mean grip | Reward |
|---|---|---|---|---|
| **Learned correction on fixed 8 N** | **96 % [90-98]** | 1 % | 8.1 N | **17.09** |
| Fixed 8 N | 93 % [86-97] | 1 % | 8.0 N | 16.87 |
| Fixed 12 N | 99 % [95-100] | 1 % | 12.0 N | 14.42 |
| Teacher that knows friction and thread | 50 % [40-60] | 15 % | 4.3 N | 13.34 |

**Passed, but the gain is small.** The rule written before training was: reward difference with a 95 % interval above zero, and no more than 3 points fewer caps loosened.
Against fixed 8 N the reward is higher by +0.22 [+0.02, +0.47], and 3 more caps of 100 came loose (interval 0 to 7 points), about 0.4 s faster.
Against fixed 12 N the reward is higher by +2.67 [+2.38, +2.89] because it uses about 3.9 N less force, while loosening 3 fewer caps.
The lower end of the interval against fixed 8 N is close to zero, so this is a modest improvement over a well-chosen fixed grip, not a new behaviour.

All trained runs ran on a cloud CPU machine; the lab itself runs on the laptop. Rules written before training: [lab/reflex/rules.md](lab/reflex/rules.md),
[lab/cap/rules.md](lab/cap/rules.md). Full tables: `lab/reflex/logs/SUMMARY.txt`, `SUMMARY2_colab.txt`, `lab/cap/logs/SUMMARY_colab.txt`, `lab/cap/logs/SUMMARY2_colab.txt`.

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
    grasp_carry_env.py      touch-only fingertip grasp + shaky carry (floating Wuji hand)
    train_grasp.py          PPO for the grasp, with baseline comparison
    fingertip_slide_env.py  fingertip tile slide with fingertip / knuckle / palm contact labels
    fingertip_slide_scripted.py  scripted fingertip baselines
    train_fingertip.py      PPO for the tile slide
    render_hand_results.py  baseline-vs-learned videos with contact colouring
    fingertip_puzzle_solver.py  whole puzzle: planner + learned fingertip draws + per-step contact check
    render_fingertip_puzzle.py  puzzle video with live board and contact panel
    scene_style.py          shared render room: wood-grain table, plank floor, painted walls, window, shelf, plant (textures generated in code)
    bottle_pour_env.py      two-hand bottle task: particle water, cap thread, squeezable wall, touch-driven grip
    bottle_probe.py         milestone tests and full episodes for the bottle task
    render_bottle_pour.py   bottle task video and stills
    runs/insert/best/       trained insertion policy (SB3 zip + VecNormalize stats)
    runs/grasp/best/        trained grasp policy
    runs/fingertip_slide/best/  trained tile-slide policy
  models/                   trained material and slip models
methods-compare/            section 14: tasks, methods, protocols and results (MuJoCo)
lab/                        section 15: the two-arm lab (own README)
  lab.py, tasks.py          stations, make_lab, recording and states; tasks and the scripted hand
  sensors.py, config/       all seven senses and the station settings in one place
  grasp.py, kin.py          fingertip grasps, arm and finger kinematics
  showroom.py, slip_*.py    sensor showroom and the slip study
  reflex/                   hold it just firmly enough: task, training, report, rules, chosen network, final-test episodes
  cap/                      two hands loosen a screw cap: task, scripted teacher, training (round 1 and 2), rules, results
  pictures/, videos/        stills and clips of the lab
results/                    evaluation results behind the tables above
media/                      videos and stills
```

## Running it

1. Install the Python packages and the SuperDex version I used:
   ```
   pip install -r requirements.txt
   pip install superdex==1.0.1
   ```
2. Get the SuperDex assets (robots and puzzle pieces) by cloning its repository. The scripts look for it beside this repository, in `../superdex/project_superdex`:
   ```
   git clone https://github.com/facebookresearch/project_superdex ../superdex/project_superdex
   ```
   If you keep it somewhere else, set `SUPERDEX_ASSETS_PATH` to its `assets` folder.
3. Examples:
   ```
   python src/openarm_pick_place.py                      # one pick-and-place episode
   python src/puzzles/train_insert.py                    # train the insertion policy (resumes if stopped)
   python src/puzzles/train_insert.py --eval-only        # evaluate the saved best policy
   python src/puzzles/train_grasp.py --eval-only         # learned fingertip grasp vs hand-tuned grasps
   python src/puzzles/train_fingertip.py --eval-only     # learned tile slide vs scripted baselines
   python src/puzzles/tower_of_hanoi.py --log            # run the Tower of Hanoi, save the episode
   python src/puzzles/render_hanoi.py src/puzzles/data_hanoi/run_0.npz   # render it to MP4
   python lab/test_lab.py                                # lab checks: same seed, same episode
   python lab/reflex/hold.py lab/reflex/runs/learned.npz 300000 4   # four holds with the learned grip
   ```

The `--eval-only` numbers in this README come from a fresh copy on a Linux machine. Contact-rich results shift a little between machines: on an earlier 24-episode grasp test, my Windows laptop got 22 and the Linux machine 21. The Tower of Hanoi run completed two moves there instead of three.

Training is built to be stopped and resumed at any point. A `PAUSE` file or a crash leaves `runs/<name>/latest` and `state.json`, and the next start continues from there.

## Credits and licences

This repository contains only original code, results and renders. Robot models, the simulator and puzzle assets are **not** redistributed here; they come from their own projects:

- **SuperDex** physics and tools: Meta Platforms, Apache-2.0
- **OpenArm v2.0** robot model: Enactic, Apache-2.0
- **Wuji Hand 2** model: Wuji Technology, MIT
- **Shape-sorter box**, other puzzle assets and the OpenArm-to-Wuji hand mount: Meta Platforms, CC-BY-4.0. The renders in `media/` show these assets.
- **MuJoCo** (rendering): Google DeepMind, Apache-2.0
- **Stable-Baselines3** (MIT), **PyTorch** (BSD-3), **Gymnasium** (MIT)
- **SciPy** (BSD-3) for the water's neighbour search

### Credits and concepts used
All code is original. Ideas from others used in the bottle task (section 13):
- Precision and tripod grasp types: Napier 1956, Cutkosky 1989, Feix et al. 2016.
- Grip force scaled to the load with a safety margin, raised on slip, and anticipatory grip force: Johansson and Westling 1984, Flanagan and Wing 1997.
- Position-based dynamics: Mueller et al. 2007. XSPH velocity smoothing: Monaghan 1989. Torricelli's law for the outflow speed.
- Stick-slip friction as a saturated spring with a dragged anchor: Dahl 1968.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The original code here is under the [MIT License](LICENSE).

## Purpose and disclaimer

This is a personal learning and research project. It is not a product and is not affiliated with any company or university named here.

- **Simulation only.** Nothing here has been tested or approved for use on real robots. Please do not rely on it for safety, medical or traffic decisions.
- **Third-party work.** The code is my own. The libraries, robot models and assets it uses belong to their authors and keep their own licences, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Product names and trademarks belong to their owners, who do not sponsor or endorse this project.
- **Something not credited correctly?** Please open an issue and I will fix it quickly.
