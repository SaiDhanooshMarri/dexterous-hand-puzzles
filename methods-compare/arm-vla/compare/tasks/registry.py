"""What the shared scripts (record_demos.py, learn_imitation.py, learn_ppo.py, test_methods.py, render_tasks.py) need to know about each task.

Adding a task = one entry here. Seeds: tuning 0-39 everywhere; `base` + 10000 demonstrations, + 20000 practice episodes of
imitation, + 60000 validation, + 70000 held-out test. The three ranges of different tasks never overlap.
"""
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


class Entry:
    def __init__(self, name, base, task, events, random_events, skills, planner, mjx, names, tests):
        self.name, self.base, self._w, self.names, self.tests = name, base, dict(task=task, events=events, random_events=random_events, skills=skills, planner=planner, mjx=mjx), names, tests

    def __getattr__(self, k):
        if k.startswith("_"):
            raise AttributeError(k)
        module, cls = self._w[k].split(":")
        return getattr(import_module(module), cls)

    @property
    def planner_module(self):
        return import_module(self._w["planner"].split(":")[0])


TASKS = dict(
    insert=Entry("insert", 100000, "insert:InsertTask", "insert:Events", "insert_demos:RandomEvents", "insert_skills:InsertSkills", "insert_planner:Planner", "insert_mjx:InsertMjx",
                 ("fetch", "insert", "let_go"), ("none", "block", "blind", "pull")),
    stack=Entry("stack", 200000, "stack:StackTask", "stack:Events", "stack_events:RandomEvents", "stack_skills:StackSkills", "stack_planner:Planner", "stack_mjx:StackMjx",
                ("fetch", "place", "let_go"), ("none", "base", "cup", "pull")),
    pour=Entry("pour", 300000, "pour:PourTask", "pour:Events", "pour_events:RandomEvents", "pour_skills:PourSkills", "pour_planner:Planner", "pour_mjx:PourMjx",
               ("fetch", "pour", "bring_back", "let_go"), ("none", "cup", "more", "pull")),
)


def snapshot(t):
    """Simulator state of an episode for PPO start states; the last entry collects what is special to the task."""
    if hasattr(t, "hole_xy"):
        extra = np.r_[t.hole_xy, t.hole_yaw, t.err, t.clock]
    elif hasattr(t, "stage"):
        extra = np.r_[t.stage, t.free, t.ok]
    else:
        extra = np.r_[t.goal, t.home, t.V, t.q, t.got, t.want, t.spilled]
    return t.d.qpos.copy(), t.d.qvel.copy(), t.q_t.copy(), t.c.copy(), extra, t.lifted


def read(f):
    """rows of a .jsonl file; a line that was cut off when a machine stopped is skipped (its episode is run again)"""
    out = []
    for x in open(f).read().splitlines():
        try:
            out.append(json.loads(x))
        except ValueError:
            pass
    return out
