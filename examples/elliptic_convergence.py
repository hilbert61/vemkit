r"""Convergence study of the conforming VEM for a general elliptic problem.

Example::

    python elliptic_convergence.py --soln 5 --perm 0 --kxx 1 --kyy 0.01 \
        --k 2 --mesh 101 --n 4 8 16 32

solves ``-div(K grad u) + b . grad u + c u = f`` on a sequence of meshes
of the unit square with the gradient-projection scheme
(``vemkit.elliptic``), prints the convergence table and writes
``err.dat`` (columns of the C++ code) and ``err.csv``. The tensor is
selected by ``--perm`` (``perm_flag`` of the C++ ``data.lap``), the
advection and reaction fields by ``--pblm`` (``pblm_flag``: 0, 2, 3)
and switched on by ``--adve 1`` and ``--reac 1``. Meshes as in
``poisson_convergence.py``.
"""

import argparse
from pathlib import Path

from meshmanager.generators import builtin_mesh, voronoi_mesh
from meshmanager.io import write_mesh_durham

from vemkit.coefficients import permeability, reaction, velocity
from vemkit.elliptic import solve_elliptic
from vemkit.errors import (
    compute_errors,
    format_table,
    write_csv,
    write_err_dat,
)
from vemkit.problems import EllipticProblem, solution


def main(argv=None):
    """Run the study (command-line arguments in ``argv``)."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--soln", type=int, default=3, help="solution flag")
    p.add_argument("--a", type=float, default=1.0)
    p.add_argument("--b", type=float, default=1.0)
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--m", type=int, default=2)
    p.add_argument("--perm", type=int, default=0, help="tensor flag")
    p.add_argument("--kxx", type=float, default=1.0)
    p.add_argument("--kyy", type=float, default=1.0)
    p.add_argument("--kxy", type=float, default=0.0)
    p.add_argument("--alpha", type=float, default=0.0,
                   help="rotation angle in degrees (perm 1)")
    p.add_argument("--pblm", type=int, default=0,
                   help="advection/reaction fields (0, 2, 3)")
    p.add_argument("--adve", type=int, default=0)
    p.add_argument("--vx", type=float, default=0.0)
    p.add_argument("--vy", type=float, default=0.0)
    p.add_argument("--reac", type=int, default=0)
    p.add_argument("--reac-coef", type=float, default=0.0)
    p.add_argument("--k", type=int, default=1, help="degree")
    p.add_argument("--mesh", default="100",
                   help="MeshManager mesh flag, or 'voronoi'")
    p.add_argument("--wx", type=float, default=0.0)
    p.add_argument("--wy", type=float, default=0.0)
    p.add_argument("--n", type=int, nargs="+", default=[4, 8, 16, 32])
    p.add_argument("--stab", default="dofi")
    p.add_argument("--projector", default="nabla")
    p.add_argument("--moment-basis", default="monomial",
                   choices=("monomial", "orthonormal"))
    p.add_argument("--projection-basis", default="monomial",
                   choices=("monomial", "orthonormal"))
    p.add_argument("--stab-scaling", default="trace")
    p.add_argument("--advection-form", default="ext")
    p.add_argument("--reaction-stab", type=int, default=0)
    p.add_argument("--l2", default="zero")
    p.add_argument("--h1", default="nabla")
    p.add_argument("--out", default="err")
    p.add_argument("--write-meshes", default=None)
    args = p.parse_args(argv)

    u = solution(args.soln, args.a, args.b, args.c, args.m, args.kxx,
                 args.kyy)
    pb = EllipticProblem(
        u, permeability(args.perm, args.kxx, args.kyy, args.kxy,
                        args.alpha),
        velocity(args.pblm, args.vx, args.vy) if args.adve else None,
        reaction(args.pblm, args.reac_coef) if args.reac else None)
    records = []
    for n in args.n:
        if args.mesh == "voronoi":
            mesh = voronoi_mesh(n, seed=1, lloyd=20)
        else:
            mesh = builtin_mesh(int(args.mesh), n, wx=args.wx, wy=args.wy)
        if args.write_meshes:
            folder = Path(args.write_meshes)
            folder.mkdir(parents=True, exist_ok=True)
            write_mesh_durham(mesh, folder / f"mesh_{args.mesh}_{n}.mesh")
        sol = solve_elliptic(mesh, args.k, pb, stab=args.stab,
                             projector=args.projector,
                             stab_scaling=args.stab_scaling,
                             advection_form=args.advection_form,
                             reaction_stab=bool(args.reaction_stab),
                             moment_basis=args.moment_basis,
                             projection_basis=args.projection_basis)
        records.append(compute_errors(sol, u, l2=args.l2, h1=args.h1))
    print(f"u = {u.name}, K = {pb.diffusion.name}, k = {args.k}, "
          f"mesh = {args.mesh}")
    print(format_table(records))
    write_err_dat(f"{args.out}.dat", records)
    write_csv(f"{args.out}.csv", records)


if __name__ == "__main__":
    main()
