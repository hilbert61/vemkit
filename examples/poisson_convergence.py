"""Convergence study of the conforming VEM for the Poisson problem.

Example::

    python poisson_convergence.py --soln 3 --k 2 --mesh 101 --n 4 8 16 32

solves ``-Delta u = f`` on a sequence of meshes of the unit square,
prints the convergence table and writes ``err.dat`` (columns of the C++
code) and ``err.csv``. The meshes are built from the MeshManager mesh
flags (``--mesh``, as ``mesh_flag`` in the C++ ``data.lap``) or are
centroidal Voronoi meshes (``--mesh voronoi``, ``--n`` = number of
cells). With ``--write-meshes DIR`` every mesh is also written in the
Durham ``.mesh`` format, so that other codes can run on the same
meshes.
"""

import argparse
from pathlib import Path

from meshmanager.generators import builtin_mesh, voronoi_mesh
from meshmanager.io import write_mesh_durham

from vemkit.errors import (
    compute_errors,
    format_table,
    write_csv,
    write_err_dat,
)
from vemkit.problems import PoissonProblem, solution
from vemkit.solve import solve_poisson


def main(argv=None):
    """Run the study (command-line arguments in ``argv``)."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--soln", type=int, default=3, help="solution flag")
    p.add_argument("--a", type=float, default=1.0)
    p.add_argument("--b", type=float, default=1.0)
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--m", type=int, default=2)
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
    p.add_argument("--l2", default="zero")
    p.add_argument("--h1", default="nabla")
    p.add_argument("--out", default="err")
    p.add_argument("--write-meshes", default=None)
    args = p.parse_args(argv)

    u = solution(args.soln, args.a, args.b, args.c, args.m)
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
        sol = solve_poisson(mesh, args.k, PoissonProblem(u),
                            stab=args.stab, projector=args.projector,
                            moment_basis=args.moment_basis,
                            projection_basis=args.projection_basis)
        records.append(compute_errors(sol, u, l2=args.l2, h1=args.h1))
    print(f"u = {u.name}, k = {args.k}, mesh = {args.mesh}")
    print(format_table(records))
    write_err_dat(f"{args.out}.dat", records)
    write_csv(f"{args.out}.csv", records)


if __name__ == "__main__":
    main()
