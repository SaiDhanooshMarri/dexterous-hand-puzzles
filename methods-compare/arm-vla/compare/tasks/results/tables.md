## Overview: undisturbed / disturbed

| Method | Insertion by touch | Stacking cups | Pouring |
|---|---|---|---|
| Rule-based planner | 99 % [95-100] / **96 % [93-99]** | 100 % [96-100] / **98 % [96-99]** | 100 % [96-100] / **100 % [99-100]** |
| Planner + learned skills | 96 % [93-98] / **74 % [70-78]** | 100 % [96-100] / **96 % [93-98]** | 100 % [96-100] / **100 % [99-100]** |
| Imitation | 96 % [93-98] / **77 % [73-80]** | 100 % [96-100] / **95 % [92-97]** | 98 % [96-99] / **95 % [94-97]** |
| PPO from demonstrations | 100 % [96-100] / **100 % [99-100]** | 100 % [99-100] / **100 % [99-100]** | 100 % [96-100] / **96 % [94-97]** |
| Model predictive control | 4 % [1-20] / **1 % [0-4]** | 0 % [0-13] / **0 % [0-5]** | 0 % [0-13] / **0 % [0-5]** |
| Hand-written controller (teacher) | 97 % [92-99] / **96 % [93-99]** | 100 % [96-100] / **98 % [96-99]** | 100 % [96-100] / **100 % [99-100]** |
| PPO without demonstrations | 0 % [0-4] / **-** | 0 % [0-4] / **-** | 0 % [0-4] / **-** |

## Insertion by touch

| Method | Undisturbed | Block slides | Unreported knock | 8 N pull | Disturbed, all | Starts per test | Time |
|---|---|---|---|---|---|---|---|
| Rule-based planner | 99 % [95-100] | 93 % [86-97] | 96 % [90-98] | 99 % [95-100] | **96 % [93-99]** | 100 | 6.3 s |
| Planner + learned skills | 96 % [93-98], seeds 94-98 | 88 % [83-93], seeds 84-90 | 68 % [61-75], seeds 65-73 | 67 % [61-72], seeds 56-80 | **74 % [70-78], seeds 71-79** | 100 | 6.4 s |
| Imitation | 96 % [93-98], seeds 94-97 | 85 % [80-90], seeds 79-93 | 66 % [59-73], seeds 63-72 | 79 % [74-84], seeds 76-82 | **77 % [73-80], seeds 73-82** | 100 | 6.5 s |
| PPO from demonstrations | 100 % [96-100], seeds 100-100 | 100 % [96-100], seeds 100-100 | 100 % [99-100], seeds 99-100 | 99 % [98-100], seeds 98-100 | **100 % [99-100], seeds 99-100** | 100 | 1.9 s |
| Model predictive control | 4 % [1-20] | 0 % [0-13] | 4 % [1-20] | 0 % [0-13] | **1 % [0-4]** | 25 | 9.6 s |
| Hand-written controller (teacher) | 97 % [92-99] | 95 % [89-98] | 94 % [88-97] | 99 % [95-100] | **96 % [93-99]** | 100 | 6.6 s |
| PPO without demonstrations | 0 % [0-4] | - | - | - | **-** | 100 | - |

| Handling, undisturbed successes, medians | Thumb tip on it | Fingertips on it | Other hand parts | Peak finger force | Palm jerk | Peak push on the block (N) | Search time (s) | Compute per action | Disturbance complete |
|---|---|---|---|---|---|---|---|---|---|
| Rule-based planner | 100 % | 4.0 of 4 | 0 % | 7.8 N | 39 m/s³ | 3.3 | 2.3 | 1.5 ms | 300/300 |
| Planner + learned skills | 100 % | 4.0 of 4 | 0 % | 7.8 N | 33 m/s³ | 4.0 | 2.3 | 0.3 ms | 900/900 |
| Imitation | 100 % | 4.0 of 4 | 0 % | 7.8 N | 33 m/s³ | 4.0 | 2.4 | 0.2 ms | 900/900 |
| PPO from demonstrations | 100 % | 3.9 of 4 | 0 % | 8.1 N | 70 m/s³ | 14.6 | 0.7 | 0.1 ms | 900/900 |
| Model predictive control | 96 % | 2.4 of 4 | 0 % | 6.8 N | 23 m/s³ | 16.6 | 0.0 | 461.8 ms | 21/75 |
| Hand-written controller (teacher) | 100 % | 4.0 of 4 | 0 % | 7.8 N | 39 m/s³ | 4.1 | 2.4 | 1.4 ms | 300/300 |

## Stacking cups

| Method | Undisturbed | Base cup slides | Next cup slides | 8 N pull | Disturbed, all | Starts per test | Time |
|---|---|---|---|---|---|---|---|
| Rule-based planner | 100 % [96-100] | 93 % [86-97] | 100 % [96-100] | 100 % [96-100] | **98 % [96-99]** | 100 | 14.6 s |
| Planner + learned skills | 100 % [96-100], seeds 100-100 | 91 % [85-95], seeds 90-91 | 96 % [93-98], seeds 92-98 | 100 % [96-100], seeds 100-100 | **96 % [93-98], seeds 94-96** | 100 | 14.8 s |
| Imitation | 100 % [96-100], seeds 100-100 | 88 % [82-93], seeds 84-91 | 96 % [93-99], seeds 94-99 | 100 % [96-100], seeds 100-100 | **95 % [92-97], seeds 94-95** | 100 | 14.8 s |
| PPO from demonstrations | 100 % [99-100], seeds 99-100 | 99 % [98-100], seeds 99-100 | 100 % [99-100], seeds 99-100 | 100 % [99-100], seeds 99-100 | **100 % [99-100], seeds 99-100** | 100 | 4.5 s |
| Model predictive control | 0 % [0-13] | 0 % [0-13] | 0 % [0-13] | 0 % [0-13] | **0 % [0-5]** | 25 | - |
| Hand-written controller (teacher) | 100 % [96-100] | 94 % [88-97] | 100 % [96-100] | 100 % [96-100] | **98 % [96-99]** | 100 | 14.8 s |
| PPO without demonstrations | 0 % [0-4] | - | - | - | **-** | 100 | - |

| Handling, undisturbed successes, medians | Thumb tip on it | Fingertips on it | Other hand parts | Peak finger force | Palm jerk | Largest offset (mm) | Compute per action | Disturbance complete |
|---|---|---|---|---|---|---|---|---|
| Rule-based planner | 82 % | 3.1 of 4 | 0 % | 7.4 N | 34 m/s³ | 2.8 | 2.0 ms | 300/300 |
| Planner + learned skills | 82 % | 3.1 of 4 | 0 % | 7.3 N | 27 m/s³ | 2.9 | 0.3 ms | 900/900 |
| Imitation | 84 % | 3.2 of 4 | 0 % | 7.3 N | 27 m/s³ | 2.6 | 0.3 ms | 900/900 |
| PPO from demonstrations | 84 % | 2.9 of 4 | 4 % | 6.8 N | 51 m/s³ | 2.2 | 0.1 ms | 898/900 |
| Hand-written controller (teacher) | 83 % | 3.2 of 4 | 0 % | 7.4 N | 30 m/s³ | 2.2 | 1.8 ms | 300/300 |

## Pouring

| Method | Undisturbed | Cup slides | More is wanted | 4 N pull | Disturbed, all | Starts per test | Time |
|---|---|---|---|---|---|---|---|
| Rule-based planner | 100 % [96-100] | 100 % [96-100] | 100 % [96-100] | 100 % [96-100] | **100 % [99-100]** | 100 | 12.0 s |
| Planner + learned skills | 100 % [96-100], seeds 100-100 | 99 % [98-100], seeds 98-100 | 100 % [96-100], seeds 100-100 | 100 % [96-100], seeds 100-100 | **100 % [99-100], seeds 99-100** | 100 | 12.4 s |
| Imitation | 98 % [96-99], seeds 95-99 | 90 % [87-94], seeds 82-100 | 98 % [96-99], seeds 94-100 | 98 % [97-100], seeds 95-100 | **95 % [94-97], seeds 90-100** | 100 | 12.4 s |
| PPO from demonstrations | 100 % [96-100], seeds 100-100 | 99 % [98-100], seeds 97-100 | 100 % [96-100], seeds 100-100 | 88 % [83-92], seeds 77-98 | **96 % [94-97], seeds 91-99** | 100 | 4.4 s |
| Model predictive control | 0 % [0-13] | 0 % [0-13] | 0 % [0-13] | 0 % [0-13] | **0 % [0-5]** | 25 | - |
| Hand-written controller (teacher) | 100 % [96-100] | 100 % [96-100] | 100 % [96-100] | 100 % [96-100] | **100 % [99-100]** | 100 | 12.2 s |
| PPO without demonstrations | 0 % [0-4] | - | - | - | **-** | 100 | - |

| Handling, undisturbed successes, medians | Thumb tip on it | Fingertips on it | Other hand parts | Peak finger force | Palm jerk | Off the wanted amount (ml) | Spilled (ml) | Compute per action | Disturbance complete |
|---|---|---|---|---|---|---|---|---|---|
| Rule-based planner | 100 % | 3.6 of 4 | 0 % | 8.6 N | 58 m/s³ | 1.9 | 0.0 | 1.9 ms | 300/300 |
| Planner + learned skills | 100 % | 3.7 of 4 | 0 % | 8.6 N | 55 m/s³ | 1.7 | 0.0 | 0.3 ms | 900/900 |
| Imitation | 100 % | 3.6 of 4 | 0 % | 8.6 N | 55 m/s³ | 1.2 | 0.0 | 0.2 ms | 900/900 |
| PPO from demonstrations | 100 % | 3.5 of 4 | 0 % | 7.5 N | 29 m/s³ | 2.7 | 3.8 | 0.1 ms | 894/900 |
| Hand-written controller (teacher) | 100 % | 3.6 of 4 | 0 % | 8.6 N | 57 m/s³ | 1.0 | 0.0 | 1.8 ms | 300/300 |
