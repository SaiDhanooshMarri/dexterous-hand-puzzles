# A robot lab for touch: five two-armed stations and a sensor showroom

**One tidy, reusable place for every dexterous-hand task I build, and a fair answer to a simple question: which kind of
touch notices first that something is slipping out of the hand?**

![Five stations in one room](pictures/lab_row.jpg)

## Why I made this

My earlier hand projects each had their own bench, their own robot setup and their own idea of a touch sensor. That made
every new task slow to start and hard to compare with the last one. So I built one station and made everything else use it:
an OpenArm v2.0 torso with both arms, two Wuji Hand 2 hands and a workbench. Up to five of them stand side by side in a
furnished lab. There are no floating hands. A task that needs one hand parks the other arm beside the bench.

A new task now brings only three things: its objects, its start and its success test.

## What came out

- **The same seed gives the same episode, bit for bit**, alone, in a row of five, after other episodes, and after saving
  and loading a state (also into a fresh station). `test_lab.py` checks this.
- **Two example tasks work with a scripted controller**: a 5 cm cube is pinched with thumb, index and middle finger and set on a
  field, 20 of 20 times; a 250 g bottle goes onto a coaster, 20 of 20, with the success rule of my earlier
  comparison benchmark (section 14 of the main README; 20 fresh starts each, 95 % interval 84-100 %). The scripts are told where the object is and nothing is learned here. They show that the station
  works and give a teacher to learn from.
- **Skin that feels sideways drag notices slip first.** The simulated gel sensor caught 89 % of slides within 5 mm, plain
  fingertip force 53 %. Details below.

![One station](pictures/lab_station.jpg)

## The sensor showroom

![Five stations, one episode, five ways of sensing](pictures/sensors_row.jpg)

[Watch the clip](videos/sensors.mp4)

Five stations do the same thing: press a block, stroke it, lift it, hold it, loosen the grip until it slips a little, and catch it
again. Each shows another way of sensing. All five replay the same commands from the same seed, and the script stops if their
joint angles or block positions differ in a single bit. What differs between the panels is only the sensor.

<!-- sees -->
| Sensing | Sees | Cannot see |
|---|---|---|
| Fingertip force | how hard each finger presses, first touch, loss of contact | where on the pad the contact is, its shape, the direction of the force |
| Tactile grid | pressure map: place, size and shape of the contact, edges, rolling | sideways (shear) force, details smaller than a taxel |
| Vision-based tactile (gel) | fine contact shape and, through the markers, how far the skin is dragged sideways | anything before contact; slower than a force sensor (camera rate plus processing) |
| Wrist camera (RGB and depth) | the object before contact, its pose in the hand, visible sliding | forces; whatever the fingers hide |
| Head camera (RGB and depth) | the whole work area, both hands, all objects | contact, small movements, the side turned away |
| Joint position | where the hand is, fingers closing further than expected | contact by itself |
| Motor torque | contact force without any skin sensor, once it is well above friction and noise | light touch, the place of contact on the finger |
<!-- end -->

**The gel picture is an approximation.** A real sensor of this type films the back of a soft pad. The simulated fingertip is
rigid. I take its contact points, spread their pressure and drag over the pad, and draw what a camera behind a soft pad with
printed dots might show. There is no soft body, no light transport, and no wear or hysteresis.

### Who notices slip first?

A block is lifted and held, then the grip loosens to a random level. In about half of the episodes that is too weak and the
block starts to slide, in the others it still holds, so loosening alone is no sign of slip. Friction (0.35 to 0.9), weight (120 to
400 g), grip, loosening speed and all sensor errors change every time. All sensors watch the same episodes. Each detector is
one number and one threshold. I chose both on 120 separate episodes, allowing at most 2 % false alarms, and then judged
200 new ones with everything fixed.

<!-- slip -->
| Sensing | Noticed before 5 mm of sliding | Noticed at all | Delay, median | Travel at the alarm, median | False alarms |
|---|---|---|---|---|---|
| Fingertip force | 47/89 = 53 % [42-63] | 85/89 = 96 % [89-98] | 124 ms [79-183] | 4.4 mm [2.5-5.4] | 1/188 = 1 % [0-3] |
| Tactile grid | 59/89 = 66 % [56-75] | 86/89 = 97 % [91-99] | 112 ms [96-137] | 3.5 mm [3.1-4.3] | 1/188 = 1 % [0-3] |
| Gel camera | 79/89 = 89 % [80-94] | 86/89 = 97 % [91-99] | 62 ms [57-67] | 0.8 mm [0.6-1.1] | 3/188 = 2 % [0-5] |
| Wrist camera | 72/89 = 81 % [72-88] | 88/89 = 99 % [94-100] | 86 ms [79-90] | 1.4 mm [1.0-1.9] | 0/188 = 0 % [0-2] |
| Joint angle and torque | 61/89 = 69 % [58-77] | 87/89 = 98 % [92-99] | 127 ms [93-140] | 2.6 mm [1.9-3.0] | 3/188 = 2 % [0-5] |
| All together | 88/89 = 99 % [94-100] | 88/89 = 99 % [94-100] | 77 ms [67-84] | 1.1 mm [1.0-1.2] | 3/188 = 2 % [0-5] |
<!-- end -->

Brackets are 95 % intervals. Delay and travel are medians over the slides a sensor noticed; false alarms count over all test episodes.

- **The gel sensor is best** because it feels the drag directly: when the block starts to slide, the skin suddenly carries less
  weight. In the same episode it was earlier than plain force 69 times and later 19 times.
- **The wrist camera is better than I expected**, in spite of 30 pictures per second and 40 ms of delay. It has an easy job here: the block
  has printed rings, good light, and nothing covers it.
- **The tactile grid is not clearly better than plain force.** It caught more slides early (66 % against 53 %), but the intervals
  overlap, and in direct comparison it was earlier 42 times and later 39 times. A pressure map does not show sideways force.
- **Motor torque does about as well as the tactile grid** without any skin sensor, by feeling that the arm carries less weight.
  This assumes a well-calibrated arm that otherwise holds still.
- **Together they catch nearly everything**: 88 of 89 slides within 5 mm. The median delay is a little longer than for the gel alone,
  because more sensors need a stricter threshold for the same number of false alarms.

What this does not show: 12 of the 200 test episodes (and 4 of the 120) are left out, because the block crept a little without
clearly holding or sliding. The physics has no fine stick-slip vibration, which a fast real force sensor could hear, so plain force is
probably undervalued. The detectors are simple on purpose; a learned one could change the order. Noise and delays are plausible
values, not measurements of a product.

## How fast, and why one process per station

Before building the row I measured both ways of running it (cube task, touch and joint sensors on, no pictures):

<!-- speed -->
| Stations | One process each | One shared scene, 1 thread | One shared scene, 4 threads |
|---|---|---|---|
| 1 | 110 steps/s, 140 MB | 115 steps/s, 140 MB | 185 steps/s, 145 MB |
| 2 | 233 steps/s, 280 MB | 115 steps/s, 221 MB | 248 steps/s, 231 MB |
| 4 | 432 steps/s, 561 MB | 113 steps/s, 383 MB | 274 steps/s, 400 MB |
| 5 | 485 steps/s, 701 MB | 111 steps/s, 464 MB | 275 steps/s, 483 MB |
<!-- end -->

Steps are physics steps of 5 ms, summed over all stations; memory is the sum of the processes. With separate processes the
speed grows with the number of stations. In a shared scene every robot slows down the others, and four threads win back only part of it.
Separate processes cost about 50 MB more per station. They also keep every station independent of its neighbours, so
`make_lab(stations=5)` uses one process each. The numbers come from a laptop with the fan off; one station runs at about half of
real time.

Training uses the physics only. The room is loaded by `view.py` for pictures and never by `lab.py`.

## Using it

```python
from lab import make_lab

if __name__ == "__main__":                    # needed on Windows, stations are separate processes
    lab = make_lab(stations=2, task="cube", sensors=["fingertip_force", "joint_torque"], seed=0)
    obs = lab.reset()                         # one dictionary per station
    for _ in range(200):
        obs, reward, done, info = lab.step([o["target"] for o in obs])   # 54 joint targets per station, 50 times per second
    states = lab.save_state(); lab.load_state(states)
    lab.close()
```

| Call | Meaning |
|---|---|
| `reset(seeds=None)` | new episode in every station; the same seed gives the same episode |
| `step(actions)` | 20 ms; returns observations, rewards, done flags, infos |
| `save_state()`, `load_state(states)` | physics, servo targets, sensor delays and random numbers |
| `record()`, `save_episodes(folder)` | joint angles, targets, object poses and all sensor readings as .npz |

`obs["task"]` holds the true object pose, meant for teachers and scoring. A policy for a real robot should use the sensors only.

### Adding a task

```python
from lab import box_mesh
from tasks import TASKS, Task

class Tower(Task):
    name = "tower"                            # arms = ("left", "right") if both are needed
    def build(self, st):                      # once: the objects
        for n in "ab":
            self.objects[n] = st.add(n, box_mesh([.02, .02, .02]), [.4, 0, .77], mass=.08)
            st.set_friction(self.objects[n], .8)      # exact friction against the hands
    def reset(self, st, rng):                 # every episode: the start
        self.held = 0
        for n, y in zip("ab", (-.20, -.10)):
            st.place(self.objects[n], [rng.uniform(.33, .40), y, .7705])
    def success(self, st):                    # has to hold for 0.4 s
        a, b = (st.pose(self.objects[n])[0] for n in "ab")
        return abs(b[2] - a[2] - .04) < .003 and st.touching(self.objects["b"]) < .05

TASKS["tower"] = Tower
```

With several stations put the class into `tasks.py`, so that every process knows it. `grasp.design("top" or "side", width)` gives
a fingertip grasp for an object of that width, and `Hand` in `tasks.py` moves the wrist in straight lines.

### All sensors in one file

`config/sensors.json` is read by the code, and this table is made from it (`python docs.py`).

<!-- sensors -->
| Sensor (name in code) | Where | Size | Resolution | Range | Rate | Noise (1 sigma) | Delay | Units |
|---|---|---|---|---|---|---|---|---|
| Fingertip force (`fingertip_force`) | under each of the 5 fingertip pads, both hands | 15x20 mm | 1 value per pad, 0.02 N steps | 0 to 20 | 200 Hz | 0.03 | 5 ms | N |
| Tactile grid (`tactile_grid`) | on the palm side of each fingertip pad | 15x20 mm | 8 x 8 taxels, 1.9 x 2.5 mm each | 0 to 2 | 100 Hz | 0.006 | 10 ms | N per taxel |
| Vision-based tactile (gel) (`gel_camera`) | soft pad with a small camera behind it, in each fingertip | 15x20 mm | 72 x 96 pixels, 6 x 8 printed markers | 0 to 255 | 50 Hz | 2.0; markers 0.08 px, dent 0.01 mm | 30 ms | RGB image; marker shift in pixels, dent in mm |
| Wrist camera (RGB and depth) (`wrist_camera`) | on a short bracket at the palm side of the wrist, looking at the fingertips | 25x25 mm | 320 x 240 pixels, 75 deg vertical view | 0.05 to 1.5 m | 30 Hz | 2.0; depth 1.5 mm | 40 ms | RGB 0-255, depth in m |
| Head camera (RGB and depth) (`head_camera`) | above the torso, looking down on the bench | 90x25 mm | 320 x 240 pixels, 58 deg vertical view | 0.2 to 4.0 m | 30 Hz | 2.0; depth 3 mm | 40 ms | RGB 0-255, depth in m |
| Joint position (`joint_position`) | encoder in each of the 54 joints | - | 54 values, 0.0005 rad steps | -3.5 to 3.5 | 200 Hz | 0.0005 | 5 ms | rad |
| Motor torque (`joint_torque`) | estimated from motor current in each of the 54 joints | - | 54 values, 0.002 N m steps | -40 to 40 | 200 Hz | 0.006 (arm 0.06) | 5 ms | N m |
<!-- end -->

The two cameras are drawn on request by `view.py`, not during training. The hands work at `config/station.json`: bench size, robot
position, servo gains, rest pose.

### Training on a graphics card

`mjx_station.py` builds the station for MuJoCo from the same `config/station.json`. The arm and hand mount of both robot models agree to
0.001 mm after a fixed 1.5 mm shift of the hand frame (`mjx_check.py`). When I replay a recorded cube episode there, the arm follows within
0.01 rad and lifts the cube 83 mm, but loses it on the way: its simplified capsule fingers grip differently. So it is a start for
fast training, but grasps have to be tuned there and policies checked in the lab station. It has the right arm only,
and I have not run it on a graphics card yet.

## Files

| File | Content |
|---|---|
| `lab.py` | stations, `make_lab`, recording, states |
| `tasks.py` | cube, bottle, block, and the scripted hand |
| `sensors.py`, `config/sensors.json` | all senses |
| `grasp.py`, `kin.py` | fingertip grasps, arm and finger kinematics |
| `room.py`, `view.py`, `stills.py` | the room, drawing, pictures |
| `showroom.py`, `panels.py`, `film.py` | the sensor showroom |
| `slip_collect.py`, `slip_cam.py`, `slip_study.py` | the slip comparison |
| `speed.py`, `test_lab.py`, `demo.py`, `mjx_station.py`, `mjx_check.py` | measurements, checks, GPU variant |

To repeat everything: `demo.py cube 100 20`, `test_lab.py`, `speed.py`, `showroom.py`, `film.py cams`, `film.py clip`,
`slip_collect.py`, `slip_cam.py`, `slip_study.py`. The long ones continue where they stopped.

## What is next

The first trained tasks now run on this station: holding an object just firmly enough (`reflex/`) and two hands loosening a
screw cap (`cap/`). Their results are in section 15 of the main README.

- A second round of the cap task: a small learned correction on top of the fixed 8 N grip, which was the strongest baseline.
- Tuning the grip in the GPU variant, then many stations at once.

## Credits and concepts used

Camera-based tactile sensing follows the idea of GelSight (Yuan, Dong and Adelson 2017). Contact force from joint torque: Haddadin, De Luca and
Albu-Schaeffer 2017. Grip force with a safety margin: Johansson and Westling 1984. Kinematics as a product of exponentials: Brockett 1984.
Minimum-jerk motion: Flash and Hogan 1985. Image shift by phase correlation: Kuglin and Hines 1975. Robots, libraries and
licences are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Purpose and disclaimer

This is a personal learning and research project. It is not a product and is not affiliated with any company or university named here.

- **Simulation only.** Nothing here has been tested on a real robot. Please do not rely on it for safety decisions.
- **Third-party work.** The code is my own. The robot models, libraries and the font belong to their authors and keep their own licences, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Product names and trademarks belong to their owners, who do not sponsor or endorse this project.
- **Something not credited correctly?** Please open an issue and I will fix it quickly.
