import sys, numpy as np, superdex.physics as sdp
import openarm_pick_place as opp
from openarm_touch import OpenArmPickPlaceTouch
from materials import MATERIALS, spawn_cube
opp.FINGER_STIFF = float(sys.argv[1]) if len(sys.argv) > 1 else opp.FINGER_STIFF
class Env(OpenArmPickPlaceTouch):
    mat = None
    def setup_objects(self, rng):
        self.pick = np.array([0.40, -0.24, opp.TABLE_Z + opp.BLOCK / 2])
        self.place = np.array([0.40, -0.06, opp.TABLE_Z + opp.BLOCK / 2])
        self.block = spawn_cube(self.scene, MATERIALS[self.mat], self.pick + [0, 0, 0.001])
    def block_pos(self):
        bb = self.block.get_aabb_world(); return (np.asarray(bb.min) + np.asarray(bb.max)) / 2
sdp.initialize(num_worker_threads=0)
for k in MATERIALS:
    Env.mat = k
    e = Env(np.random.default_rng(0)); log, info = e.run(verbose=False); e.close()
    lift = log["block"][:, 2].max() - (opp.TABLE_Z + opp.BLOCK / 2)
    print(f"{k:8s} success={info['success']!s:5s} max lift={lift*100:5.1f} cm  err={info['place_error']*100:5.1f} cm  peak touch={log['touch_force'].max(0).round(1)}", flush=True)
sdp.shutdown()
