# Changelog

All notable changes to `vemkit` are recorded here. Versions follow
semantic versioning.

## [0.0.46] - 2026-12-12

Figure for Chapter 25 (Step 27c).

### Added
- `book/ch25/fig_eigen.py`, `book/ch25/_style.py`: `figs/eigen.pdf`,
  (a) largest relative error of the twelve smallest eigenvalues against
  the number of unknowns, (b) number of discrete eigenvalues below
  10.5 pi^2 against the stabilization factor tau.

### Changed
- `book/README.md` (Chapter 25 entry), `tests/test_import.py`
  (expected version 0.0.46).

## [0.0.45] - 2026-12-12

Runs for Chapter 25: the two-dimensional Maxwell eigenproblem (Step
27b).

### Added
- `book/ch25/run_eigen.py` (`convergence`, `tau`, `summary`): unit
  square, zero tangential trace, eps = mu = 1, edge space of
  `vemkit.edge2d`; Voronoi and perturbed quadrilateral meshes,
  n = 4 ... 64, k = 1, 2, tau = 1; tau = 1e-3 ... 1e3 on the meshes with
  n = 16; shift-invert `eigsh` at 5.5 pi^2, certified by the presence of
  a zero eigenvalue among the returned values; dense checks and counts
  of zero and positive eigenvalues for n = 4, 8; output files in
  `book/ch25/output/`.

### Changed
- `book/README.md` (Chapter 25 entry), `tests/test_import.py`
  (expected version 0.0.45).

## [0.0.44] - 2026-12-12

Two-dimensional edge virtual elements (Step 27a, book Section 16.2 and
Chapter 25).

### Added
- `vemkit.edge2d`: `EdgeLocalElement2D` (edge space of degree k >= 1
  with tangential, x* and rotation moments; exact rotation; L2
  projections onto [P_k]^2 and [P_{k+1}]^2 through the Koszul
  decomposition and the Green formula; stiffness, mass consistency and
  the stabilization of Beirao da Veiga-Mascotto-Meng, mass with factor
  tau; interpolant), `edge_global_map`, `assemble_edge2d`
  (`EdgeSystem2D` with K, Mc, Ms and the unknowns of V^e_{h,0}),
  `edge_interpolant`, `edge_dimension`, `nodal_dimension`,
  `nodal_free_dofs`, `nodal_interpolant`, `discrete_gradient`.
- `tests/test_edge2d.py` (31 tests): dimensions, projections on
  polynomials and their nesting, rotation, mass consistency, rank and
  definiteness, scaling, orientation of shared faces, discrete gradient
  on polynomials, exact sequence (K G = 0 and ranks), zero and positive
  eigenvalue counts, first eigenvalues on the unit square, monotonicity
  in tau.
- `docs/narrative/edge2d.rst`, `docs/reference/edge2d.rst`.

### Changed
- `tests/test_import.py` (expected version 0.0.44).

## [0.0.43] - 2026-12-11

Runs and figure for Chapter 19 (Step 26b).

### Added
- `book/ch19/run_curved.py` (`degree`, `refinement`, `summary`):
  Poisson problem on the unit disc, curved boundary (mapped traces) and
  straight boundary (polygon), k = 1 ... 6 on a fixed mesh and
  refinement for k = 2, 3; output files in `book/ch19/output/`.
- `book/ch19/fig_curved.py`, `book/ch19/_style.py`: `figs/curved.pdf`.
- The output files were produced with vemkit 0.0.42 (same library code).

### Changed
- `book/README.md` (Chapter 19 entry), `tests/test_import.py` (expected
  version 0.0.43).

## [0.0.42] - 2026-12-11

Curved edges with mapped polynomial traces (Step 26a, book Chapter 19).

### Added
- `vemkit.curved`: edge maps `SegmentArc` and `CircleArc`, polar disc
  meshes `disc_mesh` (`DiscMesh` with the circular boundary edges),
  quadrature `fan_rule` on regions with curved edges, `CurvedElement`
  (traces polynomial in the parameter, nodes at the images of the
  Gauss-Lobatto nodes, energy projection by Green's formula with the
  exact Gram matrix, enhanced L2 projection, dofi stiffness, load),
  `solve_disc` (methods `curved` on the disc and `straight` on the
  polygon with the data transferred by radial projection),
  `DiscExact`, `CurvedSolution`, `compute_curved_errors`,
  `write_curved_csv`.
- `tests/test_curved.py` (23 tests): mesh and arcs, area and perimeter
  of the disc, exactness of the fan rule, integrals on a half disc,
  equality with `LocalElement` for straight arcs, constants, symmetry
  and kernel, polynomials not reproduced on curved elements, exact
  solution, convergence, saturation of the straight method, CSV.
- `docs/narrative/curved.rst`, `docs/reference/curved.rst`.

### Changed
- `tests/test_import.py` (expected version 0.0.42).

## [0.0.41] - 2026-12-11

Runs and figure for Chapter 18, Section 18.4 (Step 25b).

### Added
- `book/ch18/run_c1.py` (`convergence`, `summary`): clamped plate with
  u = sin^2(pi x) sin^2(pi y), C1 elements r = 2, 3, 4, dofi and
  diagonal stabilizations, Voronoi and perturbed quadrilateral meshes,
  n = 4 ... 64; output files in `book/ch18/output/`.
- `book/ch18/fig_c1.py`, `book/ch18/_style.py`: `figs/c1.pdf`
  (deflection on the Voronoi mesh with 256 cells, r = 3; H2 and L2
  errors against h_max, dofi) and `output/c1_table.txt`.
- The output files were produced with vemkit 0.0.40 (same library code).

### Changed
- `book/README.md` (Chapter 18 entry), `tests/test_import.py` (expected
  version 0.0.41).

## [0.0.40] - 2026-12-11

C^1 virtual elements for the clamped plate (Step 25a, book Chapter 18).

### Added
- `vemkit.c1`: `C1Element` (element of minimal degree r = 2 and family
  r >= 3, enhanced; edge reconstruction of the trace and of the normal
  derivative, Hessian projection by Green's formula with the kernel
  fixed by vertex averages, L2 projection of the load, dofi
  stabilization h^-2 and the option `stab="diagonal"`), `C1Dofs`
  (vertices, edges in their global orientation, cells), `interpolate`,
  `solve_plate`, `C1Solution`, `PlateProblem`, `SineSquared`,
  `PolynomialPlate`, `compute_c1_errors`, `write_c1_csv`,
  `vertex_lengths`.
- `tests/test_c1.py` (82 tests): dimensions, numbering, edge
  reconstruction, polynomial reproduction, local forms with both
  stabilizations, exact solutions, patch tests r = 2, 3, 4 on five mesh
  families, interpolation orders, convergence on squares, CSV.
- `docs/narrative/c1.rst`, `docs/reference/c1.rst`.

### Changed
- `tests/test_import.py` (expected version 0.0.40).

## [0.0.39] - 2026-12-11

Runs for Chapter 17, Section 17.7 (Step 24b).

### Added
- `book/ch17/run_serendipity.py` with the subcommands `convergence`,
  `counts` and `timing`: enhanced and serendipity spaces on the Voronoi
  and perturbed quadrilateral meshes of Chapter 15, n = 4 ... 64,
  k = 2, 3, 4, problem of Section 5.7; output files in
  `book/ch17/output/`.
- The output files were produced before the version bump; their header
  reads vemkit 0.0.38, whose library code is identical to 0.0.39.

### Changed
- `book/README.md` (Chapter 17 entry), `tests/test_import.py` (expected
  version 0.0.39).

## [0.0.38] - 2026-12-11

Nodal serendipity space in two dimensions (Step 24a, book Chapter 17).

### Added
- `vemkit.serendipity`: `count_lines` (number eta_E of lines carrying
  the edges, optional stingy threshold theta0 on adjacent edges),
  `SerendipityElement` (matrix D, sigma_D check of property (S),
  serendipity projection by QR, lifting to the standard element, energy
  and L2 projections, dofi stiffness, load), `SerendipityDofs` (skeleton
  unknowns, then the reduced moments element by element),
  `SerendipitySolution`, `serendipity_local_systems`,
  `solve_serendipity` (Poisson, optional static condensation) and
  `serendipity_counts` (unknowns of the enhanced and serendipity spaces,
  local matrix sizes).
- `tests/test_serendipity.py` (97 tests): line counts, dimensions,
  sigma_D near collinear edges, polynomial reproduction, local forms,
  k = 1 against `LocalElement`, patch tests k = 1-4 on five mesh
  families with and without condensation, convergence on squares, CSV.
- `docs/narrative/serendipity.rst`, `docs/reference/serendipity.rst`.

### Changed
- `tests/test_import.py` (expected version 0.0.38).

## [0.0.37] - 2026-12-11

Stronger anisotropy in the Chapter 15 runs (Step 22c-1, revision).

### Changed
- `book/ch15/run_mixed.py`: the anisotropic permeability is now
  K = R diag(10, 1) R^T, R the rotation by pi/6 (function
  `anisotropic_tensor`), instead of [[2, 0.3], [0.3, 1]]; all runs
  repeated, output files regenerated.
- `book/ch15/fig_mixed.py`: panel (a) uses the new tensor (imported from
  `run_mixed.py`), arrows rescaled; `output/mixed_table.txt` also gives
  ||p - Pi^0_k p|| from the orthogonal split of the pressure error, with
  its rates and the share of ||Pi^0_k p - p_h|| on the finest mesh.
- `book/README.md`, `tests/test_import.py` (expected version 0.0.37).

## [0.0.36] - 2026-12-10

Figure for Chapter 15, Section 15.9 (Step 22c-1).

### Added
- `book/ch15/fig_mixed.py` and `book/ch15/figs/mixed.pdf`: (a) the
  discrete pressure and the projected flux on the Voronoi mesh with 256
  cells, k = 1, K = [[2, 0.3], [0.3, 1]]; (b) relative errors of the
  flux and of the projected pressure against h_max, anisotropic K,
  k = 0, 1, both mesh families, read from the output of `run_mixed.py`.
- `book/ch15/output/mixed_table.txt`: finest-mesh errors and rates
  between the last two meshes against h_max and against N^{-1/2}, N the
  number of flux and pressure unknowns, for all eight runs.
- `book/ch15/_style.py` (svmono text width) and the README entry.

### Changed
- `tests/test_import.py`: expected version 0.0.36.

## [0.0.35] - 2026-12-10

Book script for Chapter 15 (Step 22b).

### Added
- `book/ch15/run_mixed.py`: convergence of the mixed method,
  p = sin(pi x) sin(pi y) on the unit square, K = I and
  K = [[2, 0.3], [0.3, 1]], k = 0, 1, Voronoi and perturbed
  quadrilateral meshes (n = 4-64); patch test with a pressure of
  degree k + 1 on each family; orders against h_max and against
  N^{-1/2}. Output: `output/conv_<family>_k<k>_<K>.csv` and
  `output/mixed_summary.txt`.
- `book/README.md`: entry for the new script.

### Fixed
- `vemkit.mixed.compute_mixed_errors`: the fields of
  `MixedErrorRecord` are Python floats (NumPy scalars were written as
  `np.float64(...)` by `write_mixed_csv`); test added.

### Changed
- `tests/test_import.py`: expected version 0.0.35.

## [0.0.34] - 2026-12-10

Mixed virtual elements for the Darcy problem, Chapter 15 (Step 22a).

### Added
- `src/vemkit/mixed.py`: the local space V_k(E) of Section 15.2,
  k >= 0, with the degrees of freedom (F1)-(F3); divergence and L2
  projection onto [P_k]^2 from Green's formula and the split
  grad P_{k+1} + x_perp P_{k-1}; local form with the dof
  stabilization scaled by |E| and the mean eigenvalue of K^{-1};
  global flux unknowns oriented by the faces; assembly and sparse
  solution of the saddle-point system with the pressure prescribed on
  the boundary; problems `SinePressure` and `PolynomialPressure`;
  errors of the flux, the divergence, the pressure and the projected
  pressure; CSV writer.
- `tests/test_mixed.py`: local checks, patch test (k = 0, 1, 2, six
  mesh families), flux continuity and conservation, convergence on
  Voronoi meshes (k = 0, 1).
- `docs/narrative/mixed.rst` and `docs/reference/mixed.rst`.

### Changed
- `tests/test_import.py`: expected version 0.0.34.

## [0.0.33] - 2026-12-10

Figure for Chapter 11, Section 11.7.4 (Step 21b).

### Added
- `book/ch11/fig_stabfree.py` and `book/ch11/figs/stabfree.pdf`
  (Figure 11.3): beta_E of the divergence-free enrichment at l_rank and
  of the macro-element space, k = 1, 2, against N on regular polygons
  and against the short-edge length on the cut square, read from
  `output/stabfree.txt`.
- `book/README.md`: entry for the new script.

### Changed
- `tests/test_import.py`: expected version 0.0.33.

## [0.0.32] - 2026-12-10

Book script for Chapter 11, Section 11.7 (Step 21a).

### Added
- `book/ch11/run_stabfree.py`: local inf-sup constants beta_E of the
  stabilization-free methods (eq:stb-free-infsup), enhanced space,
  k = 1, 2, for the divergence-free enrichment (degree l from the rank
  test, reported at l_rank, l_rank + 1, l_rank + 2, with the count
  l_count of eq:stb-free-count) and for the macro-element space on the
  fan. The matrix of the projected gradients is exact (Green's formula
  on the degrees of freedom); the energy comes from the reconstruction
  of `virtual_fem.py` (regular N-gons, N = 4-12; stretched hexagon,
  a = 1-8) or, on the unit square with a short edge eps = 1e-1 to
  1e-4, from two Delaunay meshes graded towards the short edge.
  Checks: dimension of the macro space against an independent count,
  [P_k]^2 contained in it, largest ratio <= 1. Output:
  `output/stabfree.txt`.
- `book/README.md`: entry for the new script.

### Changed
- `tests/test_import.py`: expected version 0.0.32.

## [0.0.31] - 2026-12-10

Book scripts for Chapter 10, Section 10.6.5 (Step 20a).

### Added
- `book/ch10/run_advection.py` with the commands `run` and `summary`:
  the problem of Section 5.8 (K of BLS test case 3, b of problem 3,
  u = sin(2 pi x) sin(2 pi y)) with the advection scaled by beta = 1,
  10 and a constant reaction equal to 0, to the nominal coercivity
  threshold c_thr = |b|_inf^2 / kappa_* = 36 beta^2 (constants C_0 and
  min(1, c_*) set to 1), and to 10 c_thr. Both advection forms of
  `vemkit.elliptic` (`ext`, `int`), Voronoi meshes n = 8-64,
  k = 1, 2, 3. Output: `output/advection.csv` and
  `output/advection_summary.txt`.
- `book/README.md`: entries for the new script.

### Changed
- `tests/test_import.py`: expected version 0.0.31.

## [0.0.30] - 2026-12-10

Book scripts for Chapter 10, Section 10.3 (Step 19b).

### Added
- `book/ch10/run_load.py` with the commands `shifted`, `symmetric`,
  `voronoi` and `summary`: Poisson problem with u = sin(pi x)
  sin(pi y), k = 1, 2, 3, n = 8-128, original and enhanced load terms
  (`vemkit.loads.solve_poisson_load`). Mesh families: squares with one
  extra vertex on each horizontal edge at the fraction t = 1/2 +
  0.3 sin(2 pi x) of the edge (vertex centroid offset from the
  barycentre, varying smoothly), the same with t = 1/2 (no offset), and
  the Voronoi meshes of Section 5.7. Output: `output/load_*.csv` and
  `output/summary.txt`, with the offset sum that controls the k = 1
  loss.
- `book/README.md`: section for Chapter 10.

### Changed
- `tests/test_import.py`: expected version 0.0.30.

## [0.0.29] - 2026-12-10

Load terms of the original space (Step 19a, book Section 10.3).

### Added
- `vemkit.loads`: `load_vector(el, f, kind)` with `kind="enhanced"`
  (`int_E f Pi^0_k phi_i`) or `kind="original"` (vertex average of
  Section 3.6 for k = 1, `Pi^0_{k-2}` of Section 4.3 for k >= 2);
  `original_projection(el)`; `solve_poisson_load(mesh, k, problem,
  load=...)`, which reuses the stiffness matrices of `solve_poisson`.
- `tests/test_loads.py` (13 tests).

### Changed
- `tests/test_import.py`: expected version 0.0.29.
- Documentation: `docs/narrative/loads.rst`, `docs/reference/loads.rst`.

## [0.0.28] - 2026-12-10

Figure for Chapter 24, Section 24.7 (Step 18c).

### Added
- `book/ch24/fig_heat.py` and `book/ch24/_style.py`: figure
  `book/ch24/figs/heat.pdf`, three panels: (a) relative H1 and L2
  errors at T against N, Crank-Nicolson, Voronoi meshes, k = 1, 2, 3;
  (b) time error against dt on the Voronoi mesh n = 16, k = 3,
  backward Euler and Crank-Nicolson, and the Crank-Nicolson error
  against the exact solution; (c) lambda_max h_min^2 with the mass
  stabilization and lambda_max h_max^2 without it, Voronoi meshes.
  Reads the run records of 0.0.27; no new runs.

## [0.0.27] - 2026-12-10

Book scripts for Chapter 24, Section 24.7 (Step 18b).

### Added
- `book/ch24/run_heat.py` with the commands `space` (Crank-Nicolson,
  Voronoi and perturbed quadrilateral meshes, n = 4-32, k = 1, 2, 3,
  time step chosen so that the spatial error dominates, checked by
  halving it on the finest mesh), `time` (backward Euler and
  Crank-Nicolson, dt = 1/2-1/256, Voronoi n = 16, k = 3, errors
  against the exact solution and against a reference with
  dt = 1/16384), `mass` (largest pencil eigenvalue and accuracy with
  `tau_mass` = 0 and 1), `explicit` (explicit Euler at 0.9, 0.99, 1.01
  and 1.1 times the limit 2/lambda_max) and `summary`
  (`book/ch24/output/summary.txt`); run records in `book/ch24/output`
  (headers vemkit 0.0.26; the `mass` run used the eigensolver of this
  release).

### Fixed
- `pencil_max_eigenvalue`: without mass stabilization the reversed
  pencil has a cluster of tiny eigenvalues and ARPACK did not converge
  at the shift `-1e-2 tr(M)/tr(A)` (Voronoi mesh with 256 cells,
  k = 3). The shift is now `-s tr(M)/tr(A)` with `s = 1e-6, 1e-10,
  1e-14` tried in turn (`ncv = 40`, `maxiter = 1000`); `RuntimeError`
  if none converges. New test with a singular mass matrix.

### Findings (for Section 24.7)
- lambda_max h_min^2 (h_min the smallest element diameter) stays
  bounded with the mass stabilization (Voronoi k = 3: 114, 140, 142,
  140); without it lambda_max h_max^2 grows by orders of magnitude
  under refinement (Voronoi k = 2: 1.8e5 to 3.1e12; k = 3 singular to
  round-off from n = 16), while the Crank-Nicolson errors are the same
  to 0.06 percent.

## [0.0.26] - 2026-12-10

The heat equation (Step 18a, book Chapter 24).

### Added
- `vemkit.parabolic`: `HeatProblem` (`f = u_t - Delta u`, Dirichlet
  data on the whole boundary), `heat_sine_problem` (`u = exp(-c t)
  sin(pi x) sin(pi y)`), `heat_polynomial_problem` (`(a + b t) p(x)`,
  patch test); `heat_matrices` (stiffness, mass with factor `tau_mass`
  of the mass stabilization, sparse load operator `Q` with
  `F(t) = Q f(xq, t)`); `pencil_max_eigenvalue` (largest eigenvalue of
  `(A, M)` on the interior unknowns, as the inverse of the smallest
  eigenvalue of `(M, A)` by shift-invert; valid for singular `M`);
  `solve_heat` (theta-scheme, one factorization, initial value by the
  discrete elliptic projection or by interpolation, optional energy
  record) and `HeatResult`.
- Documentation `docs/narrative/parabolic.rst`,
  `docs/reference/parabolic.rst`; tests `tests/test_parabolic.py`.
- Observation: on a 40-cell Voronoi mesh the pencil eigenvalue without
  mass stabilization is larger by factors of about 1.4e2, 3.4e4 and
  1.6e6 for k = 1, 2, 3 (mass matrix close to singular, not singular).

## [0.0.25] - 2026-12-10

Book scripts for Chapter 23, Section 23.7 (Step 17c).

### Added
- `book/ch23/run_porous.py` (layered Darcy problem, four layers,
  permeability (1, 10^p, 1, 10^p), p = 0, 2, 4, 6, k = 1, 2, 3, dofi
  stabilization scaled by the mean eigenvalue of K or unscaled, layered
  Voronoi and perturbed layered quadrilateral meshes; K-weighted and
  per-layer relative energy errors) and `book/ch23/fig_porous.py`
  (figure `book/ch23/figs/porous.pdf`, `book/ch23/output/summary.txt`);
  run records in `book/ch23/output` (vemkit 0.0.24, library unchanged).

## [0.0.24] - 2026-12-10

Darcy flow in layered media (Step 17b, book Chapter 23).

### Changed
- `meshmanager` pin moved to 3cd804c (meshmanager 0.0.16, layered
  meshes).

### Added
- `vemkit.layered`: `layered_interfaces`, `layer_index`,
  `layered_tensor` (permeability `kappa_j I` per layer),
  `layered_sine_solution` (`u = sin(pi x) sin(L pi y) / kappa(y)`,
  continuous with continuous flux, source independent of `kappa`),
  `layered_problem`, `weighted_energy_error` (energy error weighted by
  `K`, the norm of Theorem 23.1) and `layer_energy_errors` (relative
  energy error of each layer, cells selected by region flag).
- Finding: the weighted error is dominated by the layers with small
  permeability; with contrast 1e4 the unscaled stabilization leaves it
  unchanged while the relative error in the layers with large
  permeability grows by a factor of 3 to 5 on Voronoi meshes; hence
  `layer_energy_errors`, added to the plan.

## [0.0.23] - 2026-12-10

Book scripts for Chapter 22, Section 22.9 (Step 16c).

### Added
- `book/ch22/run_stokes.py` (convergence of the divergence-free method,
  its reduced form and the componentwise method, k = 2, 3, Voronoi and
  perturbed quadrilateral meshes; hydrostatic problems with sine and
  polynomial pressures, nu = 1, 1e-2, 1e-4) and `book/ch22/fig_stokes.py`
  (figure `book/ch22/figs/stokes.pdf`, `book/ch22/output/summary.txt`);
  run records in `book/ch22/output` (written with vemkit 0.0.22, library
  unchanged since).
- Deviation from the plan: k = 3 stops at n = 32; with n = 64 the
  SciPy direct solver ran out of the 7 GB of memory of the machine.

## [0.0.22] - 2026-12-10

Global solver for the Stokes problem in 2D (Step 16b, book Chapter 22).

### Added
- `vemkit.stokes`: exact solutions on the unit square
  (`StreamVelocity`, `ZeroVelocity`, `SinePressure`,
  `PolynomialPressure`, `StokesProblem`); `solve_stokes` for both
  methods (Dirichlet velocity, zero pressure mean by a Lagrange
  multiplier, sparse direct solve), `solve_saddle`,
  `stokes_local_systems`, `pressure_mean_row`,
  `boundary_velocity_dofs`; reduced problem of Proposition 22.11
  (`DivFreeLocalElement.reduction_matrix`, `reduced=True`); map of
  Proposition 22.12 (`componentwise_dof_map`); errors
  (`compute_stokes_errors`, `StokesErrorRecord`, `write_stokes_csv`).
- 30 tests: patch test, hydrostatic tests, reduced problem,
  Proposition 22.12 (local identities for k = 2, 3, 4, global solution
  for k = 2, 3), convergence on squares.

## [0.0.21] - 2026-12-10

Local elements for the Stokes problem in 2D (Step 16a, book Chapter 22).

### Added
- `vemkit.stokes.DivFreeLocalElement`: the divergence-free element of
  Beirao da Veiga, Lovadina and Vacca (2017), `k >= 2`; unknowns
  ordered as nodal values of `u_x`, of `u_y`, moments against
  `G_{k-2}^perp` (L2-orthogonal complement of the gradients, built per
  element) and divergence moments; exact divergence, moments against
  `[P_{k-2}]^2`, energy projection, dofi stabilization, load with
  `Pi^0_{k-2}`, divergence matrix, interpolation.
- `vemkit.stokes.ComponentwiseStokesElement`: componentwise scalar
  space with the divergence projected onto `P_{k-1}`; consistency with
  `Pi^0_{k-1}` of the gradient (default) or with `Pi^nabla`.
- `divfree_dimension`; 48 tests in `tests/test_stokes.py`; documentation
  pages `docs/narrative/stokes.rst` and `docs/reference/stokes.rst`.

## [0.0.20] - 2026-12-10

Book scripts for Chapter 21, Section 21.4 (Step 15c), and a second
stopping test for the hyperelastic solver.

### Added
- `solve_hyperelastic(..., criterion="increment")`: a step also stops
  when the last Newton update satisfies `||du|| <= tol * ||u -
  u_prev||`. For nu = 0.4999 the residual stalls at a round-off floor
  of about 1e-6, above `tol` times the load, and the residual test
  cannot be met. The step record gains `increments`; `info` gains
  `criterion`. One new test.
- `book/ch21/run_hyperelastic.py` (Cook's membrane, neo-Hookean, k = 1,
  Voronoi and quadrilateral meshes, three stabilizations, nu = 0.3 and
  0.4999, 20 load steps, increment test with tol = 1e-8; reference on
  a Voronoi mesh with n = 64 and 40 load steps) and
  `book/ch21/fig_hyperelastic.py` (figure `book/ch21/figs/hyperelastic.pdf`
  and `book/ch21/output/summary.txt`); run records in
  `book/ch21/output`.

## [0.0.19] - 2026-12-10

Global solver for plane-strain hyperelasticity (Step 15b).

### Added
- `vemkit.hyperelasticity`: `HyperelasticProblem` (material, Dirichlet
  displacement, nominal dead tractions, Dirichlet faces);
  `solve_hyperelastic` (k = 1; load stepping, Newton's method with the
  Dirichlet increment in the first iteration of each step, frozen
  "trace" scaling, halving of updates that invert an element);
  `HyperelasticSolution` (vertex values, Newton record per step).
- 19 new tests (patch tests, quadratic convergence, small-load
  agreement with the linear problem, path independence, errors).

### Changed
- `NeoHookean.vol_d1` and `vol_d2` reject `J <= 0`.

## [0.0.18] - 2026-12-10

Lowest-order local element for plane-strain hyperelasticity (Step 15a,
book Chapter 21).

### Added
- `vemkit.hyperelasticity`: `NeoHookean` (compressible neo-Hookean law
  split into a shear part and a volumetric part; energy, first
  Piola-Kirchhoff stress and tangent); `HyperelasticLocalElement`
  (k = 1; shear part on the projected deformation gradient, volumetric
  part on the element volume change; dofi stabilization of
  `(I - Pi^nabla_1) u` scaled by `2 mu + lam`, `mu`, or one quarter of
  the trace of the tangent at a frozen state; energy, residual,
  tangent).
- `tests/test_hyperelasticity.py`: 25 tests (finite differences,
  affine deformations, small-strain limit against the split form of
  Chapter 20, objectivity).
- Documentation: `docs/narrative/hyperelasticity.rst`,
  `docs/reference/hyperelasticity.rst`.

## [0.0.17] - 2026-12-10

Book scripts for Chapter 20, Section 20.9 (Step 14c). The run records
were written with the 0.0.16 library, which this release leaves
unchanged.

### Added
- `book/ch20/run_elasticity.py`: convergence (Voronoi and perturbed
  quadrilaterals, k = 1, 2, 3), lambda sweep and refinement at
  lambda = 1e8 (standard and split forms, including triangles with one
  diagonal), Cook's membrane with a k = 3 reference; run records in
  `book/ch20/output`.
- `book/ch20/fig_elasticity.py`: figure `book/ch20/figs/elasticity.pdf`
  and `book/ch20/output/summary.txt`.

## [0.0.16] - 2026-12-10

Global solver for plane linear elasticity (Step 14b).

### Added
- `vemkit.elasticity`: `SeparableField`, `polynomial_field`,
  `smooth_field` (exact fields with closed-form derivatives);
  `ElasticProblem` (load, stress, traction, pressure, Dirichlet and
  traction faces); `elastic_local_systems`, `solve_elasticity`,
  `ElasticSolution` (unknowns ordered by component);
  `compute_elastic_errors`, `ElasticErrorRecord`, `write_elastic_csv`
  (book, Chapter 20).
- Tests: polynomial reproduction with Dirichlet and traction data,
  rigid-motion patch test, convergence on squares, loss of one L2
  order of the k = 2 load of the book, robustness of the split form
  and locking of the standard form, equivalence with the mixed
  displacement-pressure system (Proposition 20.10).

## [0.0.15] - 2026-12-10

Local element for plane linear elasticity (Step 14a).

### Added
- `vemkit.elasticity`: `ElasticLocalElement` (componentwise space of
  degree k on the scalar `LocalElement`; vector basis with the rigid
  motions first; strain-energy projection and projection orthogonal for
  the elastic energy, rigid motion fixed by the boundary means of the
  components and of the tangential component; projected divergence;
  standard and split local stiffness; load with `Pi^0_{k-2}` or the
  enhanced projection; projected strain and stress) and
  `lame_from_young` (book, Chapter 20, Sections 20.2-20.3).

### Note
- The standard form uses the projection orthogonal for the elastic
  energy: with the strain-energy projection its volumetric term is not
  exact on `[P_k]^2` for `k >= 3` (a test measures the defect).

## [0.0.14] - 2026-12-09

Book scripts for Chapter 14, Section 14.6 (Step 13b).

### Added
- `book/ch14/run_adaptive.py`: adaptive and uniform refinement on the
  L-shaped domain with the corner singularity, Voronoi initial mesh,
  k = 1, 2; run records in `book/ch14/output`.
- `book/ch14/fig_adaptive.py`: figure `book/ch14/figs/adaptive.pdf`
  and `book/ch14/output/summary.txt`.

## [0.0.13] - 2026-12-09

Residual a posteriori error estimator and adaptive loop (Step 13a).

### Added
- `vemkit.estimators`: `residual_estimator` (element residual of
  `Pi^nabla_k u_h`, jumps of its normal derivative, Neumann residual,
  stabilization of the nonpolynomial part, returned separately in an
  `EstimatorRecord`), `dorfler_mark`, `max_collinear_run` and
  `adaptive_solve` (solve, estimate, mark, refine with
  `meshmanager.refine.refine_polygonal`; one `AdaptiveStep` per
  iteration with the error and the effectivity index when the exact
  solution is given) (book, Chapter 14).
- `vemkit.problems.lshape_solution`: the corner singularity of the
  L-shaped domain of `meshmanager.generators.lshaped_domain_mesh`.
- Tests `tests/test_estimators.py`, documentation
  `docs/narrative/estimators.rst`, `docs/reference/estimators.rst`.

## [0.0.12] - 2026-12-09

Nonconforming virtual element method in 2D (Step 12a).

### Added
- `vemkit.nonconforming`: local element `NCLocalElement`, global
  numbering `NCGlobalDofs`, solver `solve_poisson_nc`, errors
  `compute_errors_nc`, helper `edge_moments` (book, Chapter 13).
  Degrees of freedom: edge moments of degree at most `k - 1` and
  interior moments of degree at most `k - 2`; any `k >= 1`.
- Option `edge_basis` ("monomial" default, as in the book;
  "legendre", orthonormal on the edge, which scales the dofi
  stabilization better and gives optimal rates from coarse meshes).
- Option `load` ("enhanced" default; "original" uses the
  `L^2` projection onto `P_{k-2}`).
- Tests `tests/test_nonconforming.py` (83 tests), documentation
  `docs/narrative/nonconforming.rst`, `docs/reference/nonconforming.rst`.

## [0.0.11] - 2026-12-07

### Changed
- `meshmanager` dependency pinned to commit `00c1d46` (version 0.0.15),
  which adds the distorted mesh families `small_edge_mesh` and
  `collapsing_quad_mesh` used in Section 7.1 of the book.

## [0.0.10] - 2026-12-07

Mesh quality indicator available (end of Step 10).

### Changed
- `meshmanager` dependency pinned to commit `2c39661` (version 0.0.14),
  which adds `meshmanager.quality` (2D mesh quality indicator).

## [0.0.9] - 2026-12-06

Orthonormal polynomial bases (Step 9b).

### Added
- Options `moment_basis` and `projection_basis` ("monomial" default,
  "orthonormal") in `LocalElement`, both solvers, assembly, diagnostics
  and example scripts: orthonormal polynomials for
  `(1/|E|) int_E p q` by modified Gram-Schmidt twice.
- `vemkit.polynomials.TransformedBasis`.
- `LocalElement.monomials`, `H_monomials`, `orthonormal_transform`,
  `moment_transform`, `dof_values`.

### Changed
- `LocalElement.basis` is a `TransformedBasis` (the identity transform
  by default); `vemkit.elliptic.gradient_projection` uses the moments
  in the projection basis.

## [0.0.8] - 2026-12-03

Static condensation and diagnostics (Step 9a).

### Added
- `vemkit.condensation`: element-by-element elimination of the
  interior moments (Schur complements, recovery); option `condense` of
  `solve_poisson` and `solve_elliptic` (off by default).
- `vemkit.diagnostics`: degree-of-freedom counts, reduced global
  matrix, spectral condition number (eigenvalue ratio, singular values
  if not symmetric; dense or sparse), local indicators.
- `DiscreteSolution.info` (system sizes and nonzeros).
- `examples/dof_and_conditioning.py` (tables of Sections 7.3-7.4).

### Changed
- Assembly through generators of local systems
  (`poisson_local_systems`, `elliptic_local_systems`,
  `assemble_global`); `solve_with_boundary_conditions` returns
  `(u, residual, stats)` and accepts the skeleton system.

## [0.0.7] - 2026-12-02

General second-order elliptic problems (Step 8).

### Added
- `vemkit.coefficients`: diffusion tensors of the C++ catalogue
  (`perm_flag` 0, 1, 2, 4, 5, 60-64) with the divergence of their
  columns; advection and reaction fields of the C++ problems
  (`pblm_flag` 0, 2, 3); constant fields.
- `vemkit.elliptic`: L2 projection of the gradient onto P_{k-1},
  K-weighted diffusion matrix with stabilization scaled by the mean
  eigenvalue of K (or unscaled, as in the C++ code), advection term in
  the "ext" (default) and "int" forms, reaction term with optional
  stabilization, `assemble_elliptic`, `solve_elliptic`.
- `vemkit.problems.EllipticProblem` (source from the Hessian, conormal
  Neumann data); solutions 4, 40, 5 (anisotropic) and 7 (boundary
  layers).
- `examples/elliptic_convergence.py`.

### Changed
- `Solution` stores the Hessian instead of the Laplacian
  (`laplacian()` is now a method); the cross derivative of solution 9
  is computed (it is zero in the C++ code).
- `vemkit.solve.solve_with_boundary_conditions` factors out the
  boundary conditions and the linear solve.

## [0.0.6] - 2026-12-01

Global 2D Poisson solver (Step 7).

### Added
- `vemkit.problems`: exact solutions of the C++ catalogue (flags 0, 1,
  10, 11, 2, 20, 3, 30, 31, 32, 33, 6, 60, 8, 80-83, 9, 90),
  `polynomial_solution` for the patch test, `PoissonProblem` with
  Dirichlet and Neumann boundary parts.
- `vemkit.assembly`: sparse global stiffness matrix and load vector,
  Neumann boundary term.
- `vemkit.solve`: `solve_poisson` (strong Dirichlet conditions by
  elimination, sparse direct solver), `DiscreteSolution`.
- `vemkit.errors`: L2 error with the L2 projection and H1 error with
  the energy projection (defaults; both projections available),
  vertex maximum error, convergence rates in h and in the number of
  dofs, text table, CSV and `err.dat` writers (columns of the C++ code).
- `examples/poisson_convergence.py`: convergence study on the C++ mesh
  flags or on Voronoi meshes; optional output of the meshes in the
  Durham format.
- `vemkit.quadrature`: `ear_clipping`, `triangulated_rule`;
  `region_rule` falls back to them on cells that are not star-shaped
  with respect to their centroid.

## [0.0.5] - 2026-12-01

Local stiffness, mass and load (Step 6).

### Added
- `vemkit.stabilization`: Euclidean (`dofi`), diagonal (D-recipe with a
  floor) and boundary (tangential derivatives plus interior moments)
  stabilizations; projector `nabla` (default) or `zero`.
- `LocalElement.consistency`, `stiffness`, `mass`, `load`.

## [0.0.4] - 2026-12-01

Local element of any degree (Step 5).

### Added
- `vemkit.dofs`: `LocalDofs` (local numbering of `VEM_Region`, node
  coordinates, Gauss-Lobatto edge rules), `GlobalDofs` (global layout of
  the C++ solver, local-to-global maps, boundary dofs), `dof_values`.
- `vemkit.local2d`: `LocalElement` with the matrices D, B, G, H, C, the
  energy projection and the enhanced L2 projection; constant condition
  by vertex average (default) or boundary mean (k = 1).

## [0.0.3] - 2026-12-01

Quadrature (Step 4).

### Added
- `vemkit.quadrature`: Gauss-Legendre and Gauss-Lobatto rules on
  `[0, 1]` for any number of points, `segment_rule`; collapsed Gauss
  rule on triangles for any degree, `map_triangle`; centroid
  sub-triangle rule on polygons (`polygon_rule`, `region_rule`);
  exact boundary integration of scaled monomials
  (`monomial_integrals`) and the Gram matrices `gram_matrix` and
  `stiffness_gram`.

## [0.0.2] - 2026-12-01

Polynomial layer (Step 3).

### Added
- `vemkit.polynomials`: `n_poly`, `exponents`, `index` (2D and 3D,
  order of the book); `ScaledMonomials` with values, gradients,
  Hessians, Laplacians, exact derivative and Laplacian matrices on
  coefficients, change of centre and scaling, `from_region` for
  `meshmanager` meshes; `orthonormalize` (modified Gram-Schmidt with two
  passes, Cholesky, eigenvalue route).

### Changed
- `meshmanager` dependency pinned to commit `ac96c77` (version 0.0.13).

## [0.0.1] - 2026-11-29

### Added
- Package skeleton: `src/` layout, BSD-3-Clause licence, README.
- Configuration of ruff (PEP 8, line length 79, NumPy docstrings) and
  pytest; a trivial import test.
- GitHub Actions workflow: style check and tests on Python 3.11, 3.12
  and 3.13; documentation build.
- Sphinx skeleton with a narrative part and a reference part.
