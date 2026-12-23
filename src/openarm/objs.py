import os
os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../../superdex/project_superdex/assets")))
import numpy as np, superdex.physics as sdp
from superdex.physics.paths import resolve_asset, get_assets_root
sdp.initialize(num_worker_threads=0)
for pf in ["prefabs/paper_cups/paper_cup.mochi_prefab","prefabs/box_and_blocks/block_red.mochi_prefab"]+[str(x.relative_to(get_assets_root())) for x in (get_assets_root()/"prefabs"/"sphere").glob("*.mochi_prefab")]:
    sc=sdp.create_scene("o")
    r=sdp.prefab.add_to_scene(prefab_path=str(resolve_asset(pf)),root_path=str(get_assets_root()),scene=sc,params=sdp.prefab.PrefabParams(name="o",translation=[0,0,0]))
    print(pf, "actors", len(r.actors))
    for a in [r.actors[i] for i in range(min(3,len(r.actors)))]:
        print("  ", a.get_name(), "mass", a.get_mass() if hasattr(a,'get_mass') else '?', "com", np.round(np.asarray(a.get_center_of_mass_transform().translation),4))
        print("  ", [m for m in dir(a) if 'bound' in m.lower() or 'aabb' in m.lower() or 'shape' in m.lower()])
sdp.shutdown()
