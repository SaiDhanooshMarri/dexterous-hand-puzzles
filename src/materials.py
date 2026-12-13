"""Material library for Project 2's touch tasks: 5 cm cubes made of different materials.

Each material is a set of physical properties SuperDex really simulates:
  density      -> weight the fingers must hold
  friction     -> Coulomb friction coefficient (how slippery: glass/steel low, rubber high)
  youngs       -> stiffness in Pa; None = rigid. Soft objects are FEM (neo-Hookean)
                  tetrahedral meshes, so rubber/foam really squash under the fingers.
Values are rounded textbook figures; soft stiffnesses are scaled down so a small
hand can visibly deform them (real rubber is ~1e6 Pa).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import superdex.physics as sdp


@dataclass(frozen=True)
class Material:
    name: str
    density: float          # kg/m^3
    friction: float         # Coulomb coefficient
    youngs: float | None    # Pa (None = rigid)
    poisson: float = 0.45
    colour: tuple = (0.5, 0.5, 0.5)


MATERIALS = {
    "steel":   Material("steel", 7850, 0.35, None, colour=(0.62, 0.64, 0.68)),
    "glass":   Material("glass", 2500, 0.25, None, colour=(0.70, 0.88, 0.95)),
    "plastic": Material("plastic", 1050, 0.45, None, colour=(0.95, 0.80, 0.15)),
    "wood":    Material("wood", 650, 0.55, None, colour=(0.65, 0.45, 0.25)),
    "rubber":  Material("rubber", 1150, 1.00, 6.0e4, 0.45, colour=(0.15, 0.15, 0.15)),
    "foam":    Material("foam", 60, 0.80, 8.0e3, 0.30, colour=(0.95, 0.55, 0.65)),
}


def box_tri_mesh(half):
    hx, hy, hz = half
    v = np.array([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                  [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], np.float32)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], np.int32)
    return v, f


def box_tet_mesh(half, n=3):
    """Cube split into n^3 hexes, each into 6 tetrahedra (consistent diagonal)."""
    xs = [np.linspace(-h, h, n + 1) for h in half]
    idx = lambda i, j, k: (i * (n + 1) + j) * (n + 1) + k  # noqa: E731
    v = np.array([[xs[0][i], xs[1][j], xs[2][k]] for i in range(n + 1) for j in range(n + 1)
                  for k in range(n + 1)], np.float32)
    tets = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                c = [idx(i + a, j + b, k + d) for a in (0, 1) for b in (0, 1) for d in (0, 1)]
                # corners: c[0]=000 c[1]=001 c[2]=010 c[3]=011 c[4]=100 c[5]=101 c[6]=110 c[7]=111
                for t in ((0, 4, 6, 7), (0, 6, 2, 7), (0, 2, 3, 7), (0, 3, 1, 7), (0, 1, 5, 7), (0, 5, 4, 7)):
                    tets.append([c[t[0]], c[t[1]], c[t[2]], c[t[3]]])
    tets = np.array(tets, np.int32)
    # make every tet positively oriented
    p = v[tets]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    tets[vol < 0] = tets[vol < 0][:, [0, 2, 1, 3]]
    return v, tets


def contact_params(mat: Material):
    c = sdp.ContactParams()
    c.coulomb_friction_coefficient = float(mat.friction)
    return c


def spawn_cube(scene, mat: Material, centre, size=0.05, name=None):
    """Create a cube of the given material with its centre at `centre` (world)."""
    half = [size / 2] * 3
    name = name or f"cube_{mat.name}"
    tf = sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[float(c) for c in centre])
    if mat.youngs is None:
        v, f = box_tri_mesh(half)
        shape = sdp.create_tri_mesh_shape(coordinates=v.flatten(), connectivity=f.flatten())
        return scene.create_rigid_actor(name=name, shape=shape, world_from_local=tf,
                                        density=float(mat.density), contact=contact_params(mat))
    v, t = box_tet_mesh(half)
    shape = sdp.create_tet_mesh_shape(coordinates=v.flatten(), connectivity=t.flatten())
    sm = sdp.SoftMaterialParams()
    sm.type = sdp.SoftMaterialType.NEO_HOOKEAN
    sm.neo_hookean.youngs_modulus = float(mat.youngs)
    sm.neo_hookean.poisson_ratio = float(mat.poisson)
    sm.density = float(mat.density)
    sm.mass_damping_coefficient = 1.0
    return scene.create_soft_actor(name=name, world_from_local=tf, shape=shape, material=sm,
                                   contact=contact_params(mat))
