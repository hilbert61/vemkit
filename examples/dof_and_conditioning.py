"""Degree-of-freedom counts and condition numbers (book, Sections 7.3-7.4).

Examples::

    python dof_and_conditioning.py --table dofs --mesh quads --n 32
    python dof_and_conditioning.py --table dofs --mesh voronoi --n 1000
    python dof_and_conditioning.py --table cond --mesh quads --n 4 8 16 32

``--table dofs`` prints, for k = 1, ..., kmax on one mesh (the first
value of ``--n``), the unknowns of the space, the unknowns left by
static condensation, and the size and number of nonzeros of the global
matrix (Dirichlet unknowns removed) without and with condensation.
``--table cond`` prints the condition number of the global matrix for
each mesh of the sequence and each k, without and with condensation.
Both tables are also written as CSV (``--out``). ``--mesh quads`` is the
uniform ``n x n`` mesh, ``--mesh voronoi`` a centroidal Voronoi mesh
with ``n`` cells, and any other value a MeshManager mesh flag.
"""

import argparse
import csv

from meshmanager.generators import builtin_mesh, quad_mesh, voronoi_mesh

from vemkit.diagnostics import condition_number, dof_counts, reduced_matrix
from vemkit.problems import PoissonProblem, solution


def make_mesh(kind, n, wx=0.0, wy=0.0):
    """Build a mesh of the requested family."""
    if kind == "quads":
        return quad_mesh(n)
    if kind == "voronoi":
        return voronoi_mesh(n, seed=1, lloyd=20)
    return builtin_mesh(int(kind), n, wx=wx, wy=wy)


def dofs_table(mesh, kmax, problem, options):
    """Rows of the degree-of-freedom table."""
    rows = []
    for k in range(1, kmax + 1):
        c = dof_counts(mesh, k)
        full = reduced_matrix(mesh, k, problem, **options)
        cond = reduced_matrix(mesh, k, problem, condense_interior=True,
                              **options)
        rows.append(dict(k=k, total=c["total"], vertex=c["vertex"],
                         edge=c["edge"], interior=c["interior"],
                         skeleton=c["skeleton"],
                         reduction=round(c["reduction"], 2),
                         n_full=full.shape[0], nnz_full=full.nnz,
                         n_condensed=cond.shape[0],
                         nnz_condensed=cond.nnz))
    return rows


def cond_table(meshes, kmax, problem, options):
    """Rows of the condition-number table."""
    rows = []
    for n, mesh in meshes:
        for k in range(1, kmax + 1):
            full = reduced_matrix(mesh, k, problem, **options)
            cond = reduced_matrix(mesh, k, problem, condense_interior=True,
                                  **options)
            rows.append(dict(n=n, h=mesh.h_max(), k=k,
                             n_full=full.shape[0],
                             cond_full=condition_number(full),
                             n_condensed=cond.shape[0],
                             cond_condensed=condition_number(cond)))
    return rows


def main(argv=None):
    """Run the study (command-line arguments in ``argv``)."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--table", choices=("dofs", "cond"), default="dofs")
    p.add_argument("--mesh", default="quads")
    p.add_argument("--n", type=int, nargs="+", default=[32])
    p.add_argument("--wx", type=float, default=0.0)
    p.add_argument("--wy", type=float, default=0.0)
    p.add_argument("--kmax", type=int, default=5)
    p.add_argument("--stab", default="dofi")
    p.add_argument("--projector", default="nabla")
    p.add_argument("--moment-basis", default="monomial",
                   choices=("monomial", "orthonormal"))
    p.add_argument("--projection-basis", default="monomial",
                   choices=("monomial", "orthonormal"))
    p.add_argument("--out", default=None, help="CSV file")
    args = p.parse_args(argv)

    problem = PoissonProblem(solution(3))
    options = dict(stab=args.stab, projector=args.projector,
                   moment_basis=args.moment_basis,
                   projection_basis=args.projection_basis)
    if args.table == "dofs":
        mesh = make_mesh(args.mesh, args.n[0], args.wx, args.wy)
        rows = dofs_table(mesh, args.kmax, problem, options)
        print(f"mesh {args.mesh}, n = {args.n[0]}: nR = {mesh.n_region()}"
              f", nF = {mesh.n_face()}, nV = {mesh.n_vertex()}")
    else:
        meshes = [(n, make_mesh(args.mesh, n, args.wx, args.wy))
                  for n in args.n]
        rows = cond_table(meshes, args.kmax, problem, options)
    keys = list(rows[0])
    print(" ".join(f"{key:>13}" for key in keys))
    for row in rows:
        print(" ".join(f"{row[key]:13.4e}" if isinstance(row[key], float)
                       else f"{row[key]:>13}" for key in keys))
    if args.out:
        with open(args.out, "w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
