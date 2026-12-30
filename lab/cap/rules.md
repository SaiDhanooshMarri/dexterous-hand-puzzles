# Rules fixed on 2026-12-28, before the training
Task and reward: turn.py on cap_task.py, unchanged after the start. Teacher check (seeds 100-119) is not part of any result below.
Seeds: training from 1,000,000 (imitation) and 5,000,000 (reinforcement learning); choice 200,000 (48 episodes); final test 300,000 (100 episodes, once).
1. Fixed grips 3, 5, 8 (= the scripted teacher) and 12 N and the privileged teacher are always reported.
2. Learned driver = the network with the highest mean reward on the choice seeds among the last imitation network and the last 4 reinforcement learning checkpoints.
3. Final test: the same 100 episodes for all. "Better" only if the 95 % interval of the paired difference leaves out zero. Loosened share, time and grip force are always reported together, because a firm grip alone may loosen every cap.
4. Networks with one kind of sensor are trained by imitation only and compared with the imitation network that has all senses.
5. No change to the success rule (360 degrees, upright 0.97, 0.4 s, 40 s limit) after the start.
