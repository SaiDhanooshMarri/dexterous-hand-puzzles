# Rules fixed on 2026-12-28, before the training
Task and reward: hold.py, unchanged after the start. Training seeds from 1,000,000 and 5,000,000; tuning 100,000 (64 episodes); choice 200,000 (120); final test 300,000 (300, once).
1. Fixed grips 3, 5, 8 and 12 N are always reported. The hand-written reflex gets the best of 12 settings on the tuning seeds.
2. Learned driver = the network with the highest mean reward on the choice seeds among imitation and the reinforcement learning checkpoints.
3. Final test: the same 300 episodes for all. "Better" only if the 95 % interval of the paired difference in reward leaves out zero; dropped share and force are reported next to it, always both, because a firm grip alone never drops anything.
4. Networks with one kind of sensor are trained by imitation only and compared with the imitation network that has all senses.
