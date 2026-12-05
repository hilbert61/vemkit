Static condensation and diagnostics
===================================

Modules ``vemkit.condensation`` and ``vemkit.diagnostics``; script
``examples/dof_and_conditioning.py``.

vemkit.condensation
-------------------

- ``n_skeleton(mesh, k)`` -> ``n_V + (k - 1) n_F`` (global indices
  ``>= n_skeleton`` are interior moments).
- ``condense(local_systems, n_skeleton, n_dofs)`` ->
  ``CondensedSystem``; ``local_systems`` yields ``(g, ke, fe)``.

  - Per element: ``S = K_ss - K_si K_ii^{-1} K_is``, ``g = F_s - K_si
    K_ii^{-1} F_i``; no symmetry assumed.

- ``CondensedSystem``: ``K`` (CSR, ``n_skeleton x n_skeleton``), ``F``,
  ``n_dofs``, ``blocks`` (``(g_i, g_s, X, y)`` per element);
  ``n_skeleton``; ``recover(u_skeleton)`` -> full vector,
  ``u_i = y - X u_s``.

Solvers
-------

- ``solve_poisson(..., condense=False)``, ``solve_elliptic(...,
  condense=False)``: ``True`` solves the skeleton system and recovers
  the moments; no effect for ``k = 1``.
- ``DiscreteSolution.info``: ``n_dofs``, ``n_system`` (assembled size),
  ``n_unknowns`` (after Dirichlet elimination), ``nnz`` (solved
  matrix), ``condensed``.
- ``vemkit.assembly.poisson_local_systems(mesh, k, f, gdofs, **opts)``,
  ``vemkit.elliptic.elliptic_local_systems(mesh, k, problem, gdofs,
  **opts)``: generators of ``(g, ke, fe)``.
- ``vemkit.assembly.assemble_global(local_systems, n)`` -> ``(K, F)``.
- ``vemkit.solve.solve_local_systems(mesh, gdofs, local_systems,
  problem, condense)`` -> ``(u, residual, info)``.
- ``vemkit.solve.solve_with_boundary_conditions(mesh, K, F, gdofs,
  problem)`` -> ``(u, residual, stats)``; ``K`` full or skeleton.

vemkit.diagnostics
------------------

- ``dof_counts(mesh, k)`` -> ``vertex``, ``edge``, ``interior``,
  ``total``, ``skeleton``, ``reduction`` (percent of unknowns removed
  by condensation).
- ``reduced_matrix(mesh, k, problem, *, solver="poisson" | "elliptic",
  condense_interior=False, **options)`` -> CSR matrix without the
  Dirichlet unknowns.
- ``condition_number(a, method="auto" | "dense" | "sparse",
  dense_max=3000)``:

  - symmetric: ``max |lambda| / min |lambda|``; otherwise ratio of the
    extreme singular values.
  - ``dense``: LAPACK; ``sparse``: ``eigsh`` (largest), ``eigsh`` with
    shift-invert (smallest); non-symmetric: ``svds`` of ``A`` and of
    ``A^{-1}`` (sparse LU).

- ``global_condition_number(mesh, k, problem, *, solver,
  condense_interior, method, **options)``.
- ``local_indicators(el, stiffness=None)`` -> ``cond_H``, ``cond_G``,
  ``lambda_max``, ``lambda_min`` (smallest nonzero), ``stiffness_ratio``.
- ``mesh_local_indicators(mesh, k, constant, **stiffness_options)`` ->
  arrays over the elements.

examples/dof_and_conditioning.py
--------------------------------

- ``--table dofs``: counts, size and nonzeros without and with
  condensation, ``k = 1 .. kmax``, one mesh.
- ``--table cond``: condition numbers without and with condensation,
  mesh sequence ``--n``, ``k = 1 .. kmax``.
- ``--mesh quads | voronoi | <mesh flag>``, ``--wx --wy``, ``--stab
  --projector``, ``--out`` (CSV).
- Section 7.4 table: ``--mesh quads --n 32`` and ``--mesh voronoi --n
  1000``, ``kmax = 5``.

Sample results (Poisson, dofi, ``I - Pi-nabla``)
------------------------------------------------

- 32 x 32 squares, ``k = 5``: 19777 unknowns, 9537 after
  condensation (51.8 percent removed); nonzeros 811465 -> 314745.
- 1000 Voronoi cells, ``k = 5``: 24006 -> 14006 (41.7 percent).
- Condition number, 32 x 32, ``k = 1 .. 5``: full 2.1e2, 8.1e3, 6.2e5,
  5.0e7, 3.2e9; condensed 2.1e2, 8.3e2, 1.2e3, 1.8e3, 2.0e3; both grow
  like ``h^{-2}``.

Tests
-----

- Schur complement and recovery vs dense elimination.
- Condensed = full solution (``k = 2 .. 5``, 8 mesh families, Poisson;
  general problem with advection, Dirichlet and mixed).
- Counts vs closed formulas; ``info`` vs ``reduced_matrix``.
- ``condition_number`` dense and sparse vs known spectra (symmetric
  and not); ``h^{-2}`` growth on quadrilaterals.
