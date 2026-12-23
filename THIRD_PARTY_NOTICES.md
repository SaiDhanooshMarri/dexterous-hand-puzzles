# Third-party notices

This repository does not include third-party source code, robot description files or 3D assets.
It uses them at runtime from their own installations. Images and videos in `media/` are original
renders that show the assets listed below.

| Component | Copyright | Licence | Source |
|---|---|---|---|
| SuperDex (physics, robotics tools, asset library) | Meta Platforms, Inc. and affiliates | Apache-2.0 | https://github.com/facebookresearch/project_superdex |
| OpenArm v2.0 arm and torso models | Enactic, Inc. | Apache-2.0 | distributed with SuperDex / https://github.com/enactic/openarm |
| Wuji Hand 2 model | Wuji Technology (skin assets: Meta Platforms, Inc.) | MIT | https://github.com/wuji-technology/wuji-description |
| Shape-sorter box, puzzle and benchmark prefabs; mount between the OpenArm and the Wuji hand | Meta Platforms, Inc. and affiliates | CC-BY-4.0 | distributed with SuperDex |
| Franka FR3 v2 model (first baseline, `src/pick_place.py`) | Franka Robotics GmbH | Apache-2.0 | distributed with SuperDex |
| Robotiq 2F-85 gripper model (first baseline) | ROS-Industrial | BSD-2-Clause | distributed with SuperDex |
| MuJoCo | Google DeepMind | Apache-2.0 | https://github.com/google-deepmind/mujoco |
| Stable-Baselines3 | Antonin Raffin et al. | MIT | https://github.com/DLR-RM/stable-baselines3 |
| PyTorch | Meta Platforms, Inc. and contributors | BSD-3-Clause | https://github.com/pytorch/pytorch |
| Gymnasium | Farama Foundation | MIT | https://github.com/Farama-Foundation/Gymnasium |
| NumPy | NumPy Developers | BSD-3-Clause | https://github.com/numpy/numpy |
| Pillow (video captions) | Jeffrey A. Clark and contributors | MIT-CMU (HPND) | https://github.com/python-pillow/Pillow |
| imageio / imageio-ffmpeg (video writing; FFmpeg binary) | imageio contributors; FFmpeg developers | BSD-2-Clause; FFmpeg: LGPL-2.1+ | https://github.com/imageio/imageio |
| trimesh (mesh conversion for rendering) | Michael Dawson-Haggerty | MIT | https://github.com/mikedh/trimesh |
| SciPy | SciPy Developers | BSD-3-Clause | https://github.com/scipy/scipy |
| OpenCV (`opencv-python`, key detection) | OpenCV team | Apache-2.0 | https://github.com/opencv/opencv |
| Matplotlib (also supplies the DejaVu fonts used in renders) | Matplotlib developers | Matplotlib licence (PSF-based) | https://github.com/matplotlib/matplotlib |
| h5py | h5py contributors | BSD-3-Clause | https://github.com/h5py/h5py |
| Rerun (optional 3D replay) | Rerun Technologies AB | MIT / Apache-2.0 | https://github.com/rerun-io/rerun |
| psutil (RAM guard) | Giampaolo Rodola | BSD-3-Clause | https://github.com/giampaolo/psutil |

**CC-BY-4.0 attribution.** The shape-sorter box and other puzzle assets were created by Meta Platforms, Inc.
and are licensed under CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/). They are used unmodified
in simulation. Renders of them appear in `media/`. `shape_box_holes.json` and `shape_box_holes.png`
(hole outlines and positions) were measured from the shape-sorter mesh, so the same attribution applies to them.

**Reference.** The binary touch representation follows the idea in "Rotating without Seeing: Towards
In-hand Dexterity through Touch" (Yin et al., RSS 2023).

**Whiteboard task references (ideas only, no code used).** Tripod / precision grasp from the human grasp taxonomies (Napier 1956; Cutkosky 1989; Feix et al. 2016); force control (Raibert and Craig 1981; Hogan 1985); grip-force slip reflex (Johansson and Westling 1984); residual RL (Johannink et al. 2019; Silver et al. 2018); PPO (Schulman et al. 2017); domain randomisation (Tobin et al. 2017); single-stroke lettering as in the Hershey vector fonts (Hershey 1967): the letter paths in `whiteboard_strokes.py` are original.
