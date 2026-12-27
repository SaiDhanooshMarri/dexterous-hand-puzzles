# Task C: stacking cups. Protocol

Written on 2026-12-23, before any method was scored. Only the hand-written controller had been tried by then, on tuning
starts, to find a bench layout the arm can reach and to set the size of the disturbances.

**Task.** Three cups (31 mm radius, 110 mm high, 0.15 kg, closed cylinders on small feet). The base stands on the right of the
bench; cup 1 has to go on it, then cup 2 on cup 1. Every cup starts up to 3 cm from its nominal place in x and y.

**Success rule**: both cups stand on the tower, each at most 10 mm off the one below, within 3 mm of the right height and
upright within 6 degrees, no hand contact, for 0.4 s in a row after the second release, within 24 s. A cup falling over ends the episode.

**Observation** (56 numbers): joints and tracking error, finger closures, six touch sensors, palm pose, pose and speed of the
cup that is next, the place it has to go to, the difference on a rough and a 10 mm scale, "was lifted", time, cups placed,
height of the goal, height of the palm over the tower. Poses come from the simulator through the class `PoseSource`; a
head-camera estimate can replace it there.

**Actions**: the 12 of the bottle task, at 25 Hz.

**Disturbances**: `base`: the base cup slides 4 cm in 0.4 s while cup 1 is in the air; `cup`: cup 2 slides 4 cm right after cup 1 was
placed; `pull`: cup 2 is pulled down with 8 N for 0.32 s in the air. `cup` and `pull` need the first cup to be placed; an episode that
never gets there counts as a failure, and the results give the share in which the disturbance was complete.

**Seeds.** Tuning 0-39. Demonstrations 210000+. Extra data for imitation 220000+. Validation 260000-260099.
Held-out test 270000-270099, used once per method after its settings are frozen.

**Tuning budget and reporting**: as in `PROTOCOL_A_INSERTION.md`.
