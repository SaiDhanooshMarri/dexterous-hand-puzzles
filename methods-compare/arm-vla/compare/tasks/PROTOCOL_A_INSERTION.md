# Task A: shape insertion by touch. Protocol

Written on 2026-12-23, before any method was scored. Only the hand-written controller had been tried by then, on a few
tuning seeds, to set the difficulty (hole clearance, size of the disturbances, solver settings).

**Task.** Pick up a plug (round handle, 36 mm square peg, 0.25 kg) and push the peg into a square hole 24 mm deep.
The hole is 1.5 mm wider than the peg on each side. Plug and hole start in random places (4 cm and 3 cm each way) and are
turned by up to 10 degrees each. The *reported* hole position is wrong by up to 3 mm and 1.5 degrees, so the last
millimetres have to be found by contact.

**Success rule** (the same for every method, never changed afterwards): the plug has been lifted at least 4 cm, its centre is
within 4 mm of the true hole centre in x and y, it is less than 4 mm above the bottom, upright within 8 degrees, and no part of the hand
touches it, for 0.4 s in a row, within 16 s.

**Observation** (59 numbers): arm joints and their tracking error, finger closures, six touch sensors, palm pose, plug
pose and speed, reported hole pose, a flag for "was lifted", time, peg depth, offset of
the peg from the reported hole on a fine scale, time since the peg first rested on the block and a 0.7 Hz rhythm started then.
Object poses come from the simulator through the class `PoseSource`; a head-camera estimate can replace it there.
The error of the hole report is never observed, and no method is allowed to read it.
MPC rolls out a copy of the simulator in which the hole is where the report says it is.

**Actions**: the 12 of the bottle task, at 25 Hz.

**Disturbances** (each starts once the plug is 3 cm up): `block`: the block slides 4 cm in 0.4 s and the report follows;
`blind`: the block is knocked 3 mm and the report does not follow; `pull`: 8 N downwards on the plug for 0.32 s.
Every result file stores how much of the disturbance was applied. Episodes where the plug never got up are counted as failures and listed.

**Seeds.** Tuning 0-39. Demonstrations 110000+. Extra data for imitation 120000+. Validation 160000-160099.
Held-out test 170000-170099, used once per method after its settings are frozen.

**Tuning budget.** At most 4 hours of machine time per method on 4 CPU cores and 0.42 of a T4 GPU, all starts from the tuning seeds:
- hand-written controller, used by the planner: random search, about 100 settings on 24 starts;
- rule-based planner: the same motions, rules adjusted on the tuning starts only;
- MPC: random search over its sampling and cost settings, up to 4 hours;
- imitation: 3 training seeds, up to 3 rounds of extra data, best round chosen on validation starts;
- PPO from the same demonstrations: 3 training seeds where time allows, snapshot chosen on validation starts;
- planner with learned skills: learned skills from the same data, rules adjusted on the tuning starts.

**Reported.** Success on 100 starts, plain and per disturbance, with 95 % Wilson intervals; time; share of the carry with the
thumb tip on the plug; number of fingertips on it; contact with other parts of the hand; peak force between peg and block.
