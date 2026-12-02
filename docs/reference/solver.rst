Global Poisson solver
=====================

Modules ``vemkit.problems``, ``vemkit.assembly``, ``vemkit.solve``,
``vemkit.errors`` and the script ``examples/poisson_convergence.py``.

vemkit.problems
---------------

- ``Solution(name, value, gradient, hessian, flag=None)``: frozen
  dataclass; callables on points ``(n, 2)`` returning ``(n,)``,
  ``(n, 2)``, ``(n, 2, 2)`` (Hessian since 0.0.7).

  - ``laplacian(x)`` -> trace of the Hessian; ``source(x)`` ->
    ``-laplacian(x)``.
  - ``u + v`` -> sum of two solutions.

- ``solution(flag, a=1, b=1, c=1, m=2, kxx=1, kyy=1)``: C++
  catalogue (``soln_flag``, ``soln_a``, ``soln_b``, ``soln_c``,
  ``soln_m``, ``perm_kxx``, ``perm_kyy``):

  - ``0``: ``a x + b y + c``; ``1``: ``a x^2 + b y^2 + c``;
    ``10``: ``a x^m + b y^m + c``; ``11``: ``a x^b y^c`` (``b``, ``c``
    integer exponents).
  - ``2``: ``16 x(1-x) y(1-y)``; ``20``: ``16 x(1-x) y(1-y)
    arctan(5x + 3y - 5)``.
  - ``3``: ``sin(2 pi x) sin(2 pi y)``; ``30``: ``sin(pi x) sin(pi
    y)``; ``31``: ``exp(x + y)``; ``32``: ``log((1+x)^2 + (1+y)^2) - x
    y^3 + x^3 y``; ``33``: ``cos(2 pi x) cos(2 pi y)``.
  - ``6``: flag 3 + flag 1; ``60``: flag 3 + flag 10.
  - ``8``: ``r^2 [log r sin 2 theta + theta cos 2 theta]``
    (harmonic).
  - ``80``: ``r^0.6``; ``81``: ``r^0.6 + sin sin``; ``82``: ``r^0.6
    sin sin``; ``83``: ``r^0.6 cos cos``.
  - ``9``: ``r^(2/3) sin(2/3 (theta + pi/2))`` (L-shape, harmonic;
    correct cross derivative, the C++ ``der_xy`` is zero).
  - ``90``: ``log log(2 / r)``.
  - ``4``: ``exp(-2 pi sqrt(kxx/kyy) y) sin(2 pi x)``; ``40``: flag 4
    + flag 1; ``5``: ``exp(-2 pi sqrt(kyy/kxx) x) sin(2 pi y)``
    (harmonic for ``K = diag(kxx, kyy)``).
  - ``7``: ``(x - exp(2(x-1)/kxx)) (y^2 - exp(3(y-1)/kyy))``
    (boundary layers, velocity ``(2, 3)``).
  - ``ValueError`` for an unknown flag or ``kxx, kyy <= 0``.
  - ``FLAGS``: dictionary ``flag -> (description, builder)``.

- ``polynomial_solution(k, seed=0)``: random polynomial of degree
  ``k`` in the scaled monomials centred at ``(0.5, 0.5)`` (patch test).
- ``PoissonProblem(exact, dirichlet=None)``:

  - ``dirichlet(midpoints) -> bool``: Dirichlet faces; default: whole
    boundary; the other boundary faces are Neumann.
  - ``f(x)``, ``g_dirichlet(x)``, ``g_neumann(x, normal)``.
  - ``dirichlet_faces(mesh)``, ``neumann_faces(mesh)``.

vemkit.assembly
---------------

- ``assemble_poisson(mesh, k, f=None, *, stab="dofi",
  projector="nabla", tau=1.0, floor=1.0, constant="vertex_average",
  quad_degree=None)`` -> ``(K, F, gdofs)``; ``K`` CSR ``(N, N)``,
  ``F`` ``(N,)``, ``gdofs`` a ``GlobalDofs``; options as in
  ``LocalElement``.
- ``neumann_load(mesh, gdofs, faces, g_neumann, quad_points=k+3)`` ->
  ``(N,)`` vector of ``int_F g_N v``; trace = Lagrange interpolant on
  the ``k + 1`` Gauss-Lobatto nodes; normal ``mesh.face_nor_array``
  (outward on the boundary).
- ``face_dofs(gdofs, face)`` -> global indices of vertex 0, edge nodes
  of levels ``1 .. k-1``, vertex 1.
- ``lagrange_basis(nodes, s)`` -> ``(len(s), len(nodes))``.

vemkit.solve
------------

- ``solve_poisson(mesh, k, problem, *, stab, projector, tau, floor,
  constant, quad_degree)`` -> ``DiscreteSolution``.

  - Dirichlet: strong, by elimination; nodal dofs of the Dirichlet
    faces = ``g_D`` at ``gdofs.node_coords``.
  - Reduced SPD system; ``scipy.sparse.linalg.spsolve``.
  - ``ValueError`` if no face is Dirichlet.

- ``DiscreteSolution``: ``mesh``, ``k``, ``gdofs``, ``u`` ``(N,)``,
  ``residual`` (relative, reduced system; C++ ``resd``), ``options``.

  - ``n_dofs``, ``local_dofs(region)``, ``element(region)``,
    ``vertex_values()``.
  - ``projection(region, kind="zero" | "nabla")`` -> coefficients of
    ``Pi^0_k u_h`` or ``Pi^nabla_k u_h`` in the scaled monomials.

- ``dirichlet_dofs(gdofs, faces)`` -> sorted nodal dofs on the faces.

vemkit.errors
-------------

- ``compute_errors(sol, exact, l2="zero", h1="nabla",
  quad_degree=2k+4)`` -> ``ErrorRecord``.

  - ``L2``: ``||u - Pi u_h||``, ``Pi = Pi^0_k`` (default) or
    ``Pi^nabla_k``.
  - ``H1``: ``||grad u - grad Pi u_h||``, ``Pi = Pi^nabla_k``
    (default, book) or ``Pi^0_k`` (C++).
  - ``Li``: ``max_V |u(V) - u_h(V)|``; relative to ``max_V |u(V)|``.
  - Relative errors divide by the same norm of ``u``.

- ``ErrorRecord``: ``n_region, n_face, n_vertex, n_dofs, h_max,
  residual, h1_abs, h1_rel, l2_abs, l2_rel, li_abs, li_rel``;
  ``as_dict()``.
- ``convergence_rates(records, error="l2_rel", against="h" |
  "dofs")`` -> rates, ``nan`` first; ``"dofs"`` uses ``N^{-1/2}``.
- ``format_table(records, against="h")`` -> text table.
- ``write_csv(path, records)``: header + one line per run.
- ``write_err_dat(path, records)``: C++ ``err.dat`` columns ``nR nF nV
  ndofs h_max resd H1_abs H1_rel L2_abs L2_rel Li_abs Li_rel``.

Comparison with the C++ code
----------------------------

- Relative errors directly comparable.
- C++ absolute errors larger by ``sqrt(dim P_k)`` (error loop).
- C++ ``H1`` uses ``Pi^0_k``: run with ``h1="zero"`` to compare.
- C++ stabilizing term uses ``I - Pi^0``: run with
  ``projector="zero"`` to compare.
- C++ CG tolerance ``1e-4`` (relative): small differences at fine
  meshes are expected; vemkit uses a direct solver.

examples/poisson_convergence.py
-------------------------------

- ``--soln --a --b --c --m``: solution; ``--k``: degree.
- ``--mesh``: C++ mesh flag (``meshmanager.generators.builtin_mesh``)
  or ``voronoi``; ``--wx --wy``: map parameters; ``--n``: sequence.
- ``--stab --projector --l2 --h1``: options.
- ``--out err``: writes ``err.dat`` and ``err.csv``.
- ``--write-meshes DIR``: each mesh in Durham ``.mesh`` format.

Tests
-----

- Derivatives of every catalogue solution vs finite differences.
- Patch test ``k = 1 .. 4``, 8 mesh families, Dirichlet and mixed.
- Patch test with every stabilization, projector, constant condition
  and error projection.
- ``K`` symmetric, constants in the kernel; Neumann term exact on
  traces.
- Optimal rates (``k + 1`` in ``L2``, ``k`` in ``H1``) on perturbed
  quadrilaterals (``k = 1 .. 3``) and Voronoi meshes (``k = 1, 2``).
