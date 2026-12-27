# Task B: pouring a wanted amount. Protocol

Written on 2026-12-24, before any method was scored. Only the hand-written controller had been tried by then, on tuning
starts, to find a bench layout, a wrist direction and friction settings with which the hand can hold the jug on its side at
all, and to set the size of the disturbances (8 N pulls exceed what the fingertips can hold on a full jug, so 4 N is used).

**Task.** An open jug (31 mm radius, 170 mm high, 0.10 kg) holds 220-290 ml; the amount is not told to the controller. 80-130 ml
have to go into a cup (72 mm inside, 85 mm high), then the jug goes back on its mat. Jug and cup start up to 3 cm from their nominal places.

**The water is a flow model, not a fluid simulation**: the volume a leaning cylinder can hold decides what runs over the lip
(up to 120 ml/s, 0.25 s delay), the stream lands on a ballistic curve, its weight acts on the jug at the middle of
the water column. There is no sloshing.

**Success rule**: within 10 ml of the wanted amount in the cup, at most 10 ml spilled, the jug standing within 4 cm of where it was,
upright within 6 degrees, no hand contact, no flow, 0.4 s in a row, within 20 s.

**Observation** (66 numbers): the 51 of the bottle task (jug, and the cup as the goal) plus lean of the jug, amount in the cup and still
missing (as from a kitchen scale), flow, spilled amount, landing point of the stream relative to the cup, lip relative to the rim,
jug relative to its mat. Poses come from the simulator through `PoseSource`; a head-camera estimate can replace it there.

**Actions**: the 12 of the bottle task, at 25 Hz.

**Disturbances**: `cup`: the cup slides 4 cm in 0.4 s once the jug leans by 30 degrees; `more`: the wanted amount rises by 30 ml once
40 ml have arrived; `pull`: the jug is pulled down with 4 N for 0.32 s once it is 3 cm up.

**Seeds.** Tuning 0-39. Demonstrations 310000+. Extra data for imitation 320000+. Validation 360000-360099.
Held-out test 370000-370099, used once per method after its settings are frozen.

**Tuning budget and reporting**: as in `PROTOCOL_A_INSERTION.md`.

**What the hand can hold.** With the jug on its side a pull of 1.5 N for 0.16-0.5 s is enough to draw it out of the fingertips, so neither the test nor
the practice episodes pull on a leaning jug. This is a limit of the grasp, found with the hand-written controller before scoring.
