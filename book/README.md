# Scripts for the book

One folder per chapter of *The Virtual Element Method* (G. Manzini).
Each script reproduces one table, figure or worked example of the
chapter, using only `vemkit` and `meshmanager` (plus matplotlib for the
figures and SymPy for the exact matrices of the worked examples).
Figures are written to `chNN/figs/` as vector PDF and text results to
`chNN/output/`.

Run a script from the repository root, for example

    python book/ch05/square_k2_matrices.py

## Chapter 5

| Script | Produces |
|---|---|
| `square_k2_matrices.py` | exact matrices of the unit square, k = 2 (Sections 5.1-5.2), `output/square_k2.txt` |
| `fig_local_matrices.py` | Figure 5.1, `figs/local-matrices.pdf` |
| `fig_subtriangulation.py` | Figure 5.2, `figs/subtriangulation.pdf` |
| `fig_edge_orientation.py` | Figure 5.3, `figs/edge-orientation.pdf` |
| `fig_mesh_families.py` | Figure 5.4, `figs/mesh-families.pdf` |
| `run_tests.py patch`, `patch-reversed` | Table 5.2 and the test with the wrong edge orientation (Section 5.7) |
| `run_tests.py convergence voronoi quads octagons hanging` | the CSV files `output/conv_*.csv` (about 20 minutes on two cores) |
| `fig_convergence.py` | Figure 5.5, Table 5.3 (`output/summary.txt`) |
| `run_tests.py general` | Table 5.4 (Section 5.8), `output/general_voronoi_k*.csv` |

The four mesh families of Section 5.7 are defined in `meshes.py`.
Scripts that import `_style` or `meshes` must be run from
`book/ch05` (for example `cd book/ch05; python run_tests.py patch`).

## Chapter 6

| Script | Produces |
|---|---|
| `fig_polyhedron.py` | Figure 6.1, `figs/polyhedron-face.pdf` |
| `fig_dofs_3d.py` | Figure 6.2, `figs/dofs-3d.pdf` |
| `fig_nonplanar.py` | Figure 6.3, `figs/nonplanar-face.pdf` |

The results of Section 6.7 will be added with the three-dimensional
solver.

## Chapter 7

| Script | Produces |
|---|---|
| `run_distortion.py refinement`, `sweep` | refinement at fixed distortion and distortion sweeps (Section 7.1), `output/refine_*`, `output/sweep_*` |
| `fig_distortion.py` | Figures 7.1-7.2, Table 7.1 (`output/summary_distortion.txt`) |
| `run_stabilization.py compare`, `tau`, `coefficients` | stabilizations and projectors, factor tau, coefficients (Section 7.2), `output/stab_*`, `output/tau.txt`, `output/coef_*.txt` |
| `run_conditioning.py h`, `k`, `small_edges`, `projections` | condition numbers and projection round-off (Sections 7.2-7.3), `output/cond_*.txt`, `output/projection_roundoff.txt` |
| `fig_stabilization.py` | Figures 7.3-7.4, Tables 7.2-7.4 (`output/summary_stabilization.txt`) |
| `run_practice.py cost`, `condensation`, `quadrature`, `fan` | unknowns and condensation (Section 7.4), pitfalls (Section 7.5), `output/cost.txt`, `output/condensation.txt`, `output/quad_*`, `output/fan.txt` |
| `fig_cost.py` | Figure 7.5 (uses `../ch05/output/conv_*.csv`), Table 7.5 (`output/summary_practice.txt`) |

The distorted mesh families of Section 7.1 and the two families of
Section 5.7 used in Sections 7.2-7.4 are defined in `meshes.py`. As for
Chapter 5, the scripts must be run from their folder (for example
`cd book/ch07; python run_distortion.py sweep`).

## Chapter 8

| Script | Produces |
|---|---|
| `fig_geometry.py` | Figures 8.1 and 8.3, `figs/assumption-examples.pdf`, `figs/fan-triangulation.pdf`; constants quoted in Sections 8.1-8.2 (`output/geometry.txt`) |
| `fig_pyramid.py` | Figure 8.4, `figs/pyramid-tetrahedra.pdf` (Section 8.8) |

`geometry.py` holds the elementary polygon geometry (diameter, largest
ball in the kernel by a linear program, fan sub-triangulation,
inradius). Figure 8.2 is drawn in TikZ in the book. Run from the
folder (`cd book/ch08; python fig_geometry.py`).

## Chapter 9

| Script | Produces |
|---|---|
| `fig_regularity.py` | Figure 9.1, `figs/corner-regularity.pdf`; refinement study of the gradient near a reflex vertex (`output/regularity.txt`) |
| `fig_quasi.py` | Figure 9.2, `figs/quasi-interpolant.pdf` (Section 9.4) |

`fem_local.py` is the auxiliary linear finite element solver of the
local problems (fan triangulation refined uniformly), used only for
figures. The script imports `geometry.py` from `book/ch08`. Run from the
folder (`cd book/ch09; python fig_regularity.py`).

## Chapter 10

| Script | Produces |
|---|---|
| `run_load.py shifted`, `symmetric`, `voronoi` | the CSV files `output/load_*.csv` (Section 10.3, Table 10.1): L2 and H1 errors of the original and enhanced load terms, k = 1, 2, 3, n = 8-128 (about 45 minutes on two cores) |
| `run_load.py summary` | `output/summary.txt`, rates between consecutive meshes |
| `run_advection.py run` | `output/advection.csv` (Section 10.6.5): the problem of Section 5.8 with the advection scaled by beta = 1, 10 and constant reaction 0, c_thr, 10 c_thr (c_thr = 36 beta^2, nominal threshold of eq:conv-variant-coercive), both advection forms (`ext`, `int`), Voronoi meshes n = 8-64, k = 1, 2, 3 |
| `run_advection.py summary` | `output/advection_summary.txt`, rates and the ratio of the errors of the two forms on the finest mesh |

Scripts must be run from `book/ch10`.

## Chapter 11

| Script | Produces |
|---|---|
| `fig_stability_constants.py` | Figure 11.1, `figs/stability-constants.pdf`; computed constants of the dofi stabilization (Section 11.2), `output/stability_constants.txt` (about 8 minutes) |
| `run_stabfree.py` | inf-sup constants of the stabilization-free methods (Section 11.7): divergence-free enrichment and macro-element space, k = 1, 2, regular N-gons, stretched hexagons and squares with a short edge, `output/stabfree.txt` (about 7 minutes) |
| `fig_stabfree.py` | Figure 11.3, `figs/stabfree.pdf`, from `output/stabfree.txt` (run `run_stabfree.py` first) |
| `fig_stabilization_compare.py` | Figure 11.2, `figs/stabilization-compare.pdf`; computed constants of the dofi, diagonal and boundary stabilizations (Sections 11.3-11.4), `output/stabilization_compare.txt` (about 3 minutes) |

`virtual_fem.py` reconstructs the local basis functions of degree `k`
(original or enhanced space) by linear finite elements on a refined fan
triangulation, with Lagrange multipliers for the moment conditions, and
returns their exact energies. It is used only for figures. Run from the
folder (`cd book/ch11; python fig_stability_constants.py`).

## Chapter 13

| Script | Produces |
|---|---|
| `run_nonconforming.py refinement` | conforming and nonconforming methods on squares and Voronoi meshes, n = 8 ... 64, k = 1, 2, 3, `output/refine_<family>_<method>_k<k>.csv` (about 4 minutes) |
| `run_nonconforming.py edge_basis` | nonconforming method with the Legendre edge basis, k = 2, 3, `output/refine_<family>_nc-legendre_k<k>.csv` (about 1.5 minutes) |
| `run_nonconforming.py small_edges` | small-edge meshes of Section 7.1, n = 8, eps = 1e-1 ... 1e-8: errors and condition numbers, `output/sweep_small_edges_nc.txt` (about 20 seconds) |
| `fig_nonconforming.py` | Figure for Section 13.7, `figs/nonconforming.pdf`; rates, edge-basis comparison and sweep ratios, `output/summary.txt` |

The meshes come from `book/ch07/meshes.py`, which the run script imports
by path. Run from the folder (`cd book/ch13; python run_nonconforming.py
refinement`).

## Chapter 14

| Script | Produces |
|---|---|
| `run_adaptive.py` | adaptive (Dorfler, theta = 0.5) and uniform refinement on the L-shaped domain, Voronoi initial mesh of 48 cells, k = 1, 2, up to about 15000 unknowns: `output/adaptive_k<k>.csv`, `output/uniform_k<k>.csv`, and the adaptive mesh of k = 1 with about 2000 unknowns, `output/mesh_adaptive_k1.txt` (about 6 minutes) |
| `fig_adaptive.py` | Figure for Section 14.6, `figs/adaptive.pdf`; rates, effectivity indices, parts of the estimator and longest chains of hanging nodes, `output/summary.txt` |

Run from the folder (`cd book/ch14; python run_adaptive.py`).

## Chapter 15

| Script | Produces |
|---|---|
| `run_mixed.py convergence` | convergence of the mixed method (Sections 15.2-15.3), p = sin(pi x) sin(pi y), K = I and K = R diag(10, 1) R^T with R the rotation by pi/6, k = 0, 1, Voronoi and perturbed quadrilateral meshes of Section 5.7 with n = 4-64, patch test, `output/conv_<family>_k<k>_<K>.csv` and `output/mixed_summary.txt` (about 3 minutes) |
| `fig_mixed.py` | Figure for Section 15.9, `figs/mixed.pdf`: (a) p_h and the projected flux on the Voronoi mesh with 256 cells, k = 1, anisotropic K (computed by the script); (b) relative errors of the flux and of the projected pressure against h_max, read from the output of `run_mixed.py`; table of finest errors and rates r_h, r_N (N = flux and pressure unknowns) and the orthogonal split of the pressure error, `output/mixed_table.txt` |

Run the scripts from `book/ch15`, `run_mixed.py` first.

## Chapter 17

| Script | Produces |
|---|---|
| `run_serendipity.py convergence` | Section 5.7 problem, enhanced and serendipity spaces, Voronoi and perturbed quadrilaterals, n = 4 ... 64, k = 2, 3, 4, `output/conv_<family>_k<k>_<space>.csv` and `output/serendipity_summary.txt` (orders, error and unknown ratios, patch test; about 7 minutes) |
| `run_serendipity.py counts` | n = 64: unknowns, interior moments, local matrix sizes, size and nonzeros of the solved matrices with and without condensation, `output/counts.txt` (about 6 minutes) |
| `run_serendipity.py timing` | n = 64: stage timings (local matrices, assembly or condensation, solve), one thread, 5 repetitions after a warm-up, `output/timing.txt` and `output/timing.csv` (about 40 minutes; run it alone) |

Run from the folder (`cd book/ch17; python run_serendipity.py convergence`).

## Chapter 18

| Script | Produces |
|---|---|
| `run_c1.py convergence [voronoi\|quads]` | clamped plate, u = sin^2(pi x) sin^2(pi y), C1 elements r = 2 (minimal degree), 3, 4, dofi and diagonal stabilizations, Voronoi and perturbed quadrilaterals, n = 4 ... 64, `output/conv_<family>_r<r>_<stab>.csv` (about 8 minutes per family) |
| `run_c1.py summary` | patch test, rates against h_max and N^(-1/2), verdicts, ratios of the two stabilizations, `output/c1_summary.txt` |
| `fig_c1.py` | Figure for Section 18.4, `figs/c1.pdf`; finest-mesh errors and rates, `output/c1_table.txt` |

Run from the folder (`cd book/ch18; python run_c1.py convergence`), `run_c1.py` first.

## Chapter 19

| Script | Produces |
|---|---|
| `run_curved.py degree` | unit disc, u = (1 - x^2 - y^2) e^x, curved boundary (mapped traces) and straight boundary (polygon), disc mesh n = 4 (49 cells), k = 1 ... 6, `output/degree.csv` |
| `run_curved.py refinement` | n = 2, 4, 8, 16, k = 2, 3, both boundaries, `output/refinement.csv` |
| `run_curved.py summary` | ratios straight/curved, decrease per degree, rates against h_max and N^(-1/2), `output/curved_summary.txt` |
| `fig_curved.py` | Figure for Chapter 19, `figs/curved.pdf` (errors against the degree) |

Run from the folder (`cd book/ch19; python run_curved.py degree`), `run_curved.py` first (about 35 seconds in all).

## Chapter 20

| Script | Produces |
|---|---|
| `run_elasticity.py convergence` | smooth solution, lambda = mu = 1, split form, Voronoi and perturbed quadrilaterals, n = 4 ... 32, k = 1, 2, 3 (enhanced load; k = 2 also with the load of the book), `output/conv_<family>_k<k>_<load>.csv` (about 8 minutes) |
| `run_elasticity.py locking` | lambda = 1 ... 1e8 on fixed meshes (Voronoi, perturbed quadrilaterals, triangles with one diagonal), k = 1, 2, standard and split forms, `output/locking_<mesh>_k<k>_<form>.csv`; refinement at lambda = 1e8, `output/locking_refine_<mesh>_k<k>.csv` (about 8 minutes) |
| `run_elasticity.py cook` | Cook's membrane (E = 250, nu = 0.4999, total shear load 100), mapped Voronoi meshes, n = 4 ... 32, k = 1, 2, 3, standard and split forms, `output/cook.csv`; reference with k = 3, n = 64, `output/cook_reference.txt` (about 8 minutes) |
| `fig_elasticity.py` | Figure for Section 20.9, `figs/elasticity.pdf`; rates, lambda ratios and Cook displacements, `output/summary.txt` |

Run from the folder (`cd book/ch20; python run_elasticity.py convergence`).

## Chapter 21

| Script | Produces |
|---|---|
| `run_hyperelastic.py cook`, `reference` | Cook's membrane with the neo-Hookean law, k = 1, three stabilizations, nu = 0.3 and 0.4999 (Section 21.4), `output/cook.csv`, `output/cook_reference.txt` |
| `fig_hyperelastic.py` | Figure 21.2, `figs/hyperelastic.pdf`, `output/summary.txt` |

Run the scripts from `book/ch21` (for example
`cd book/ch21; python run_hyperelastic.py cook`).

## Chapter 22

| Script | Produces |
|---|---|
| `run_stokes.py convergence` | divergence-free (full and reduced) and componentwise methods, k = 2, 3, Voronoi and perturbed quadrilateral meshes, n = 4-64 (Section 22.9), `output/conv_*.csv` |
| `run_stokes.py robustness` | hydrostatic problems with sine and polynomial pressures, nu = 1, 1e-2, 1e-4, `output/hydro_*.csv` |
| `fig_stokes.py` | Figure 22.3, `figs/stokes.pdf`, `output/summary.txt` |

Run the scripts from `book/ch22` (for example
`cd book/ch22; python run_stokes.py convergence`).

## Chapter 23

| Script | Produces |
|---|---|
| `run_porous.py voronoi` | layered Darcy problem, four layers with permeability (1, 10^p, 1, 10^p), p = 0, 2, 4, 6, k = 1, 2, 3, scaled and unscaled stabilization, layered Voronoi meshes with 16-1024 cells per layer (Section 23.7), `output/layers_voronoi.csv` |
| `run_porous.py quads` | same on perturbed layered quadrilaterals, n = 8-64, `output/layers_quads.csv` |
| `fig_porous.py` | Figure 23.4, `figs/porous.pdf`, `output/summary.txt` |

Run the scripts from `book/ch23` (for example
`cd book/ch23; python run_porous.py voronoi`). The two families can run
in parallel (about 30 minutes each on the machine used for the book).

## Chapter 24

| Script | Produces |
|---|---|
| `run_heat.py space` | heat equation, exact solution exp(-t) sin(pi x) sin(pi y), Crank-Nicolson with dt small enough for the spatial error to dominate, k = 1, 2, 3, Voronoi and perturbed quadrilateral meshes, n = 4-32 (Section 24.7), `output/space_*.csv`, `output/space_check.csv` |
| `run_heat.py time` | backward Euler and Crank-Nicolson, dt = 1/2-1/256, Voronoi n = 16, k = 3, errors against the exact solution and against a reference with dt = 1/16384, `output/time_*.csv` |
| `run_heat.py mass` | largest eigenvalue of the pencil (A, M) and accuracy with and without mass stabilization, `output/mass_*.csv` |
| `run_heat.py explicit` | explicit Euler at 0.9, 0.99, 1.01, 1.1 times the limit 2/lambda_max, Voronoi n = 8, 16, `output/explicit.csv` |
| `run_heat.py summary` | rates and quoted numbers, `output/summary.txt` |
| `fig_heat.py` | Figure of Section 24.7, `figs/heat.pdf` (space convergence, time convergence, lambda_max h^2 with and without mass stabilization) |

Run the scripts from `book/ch24` (for example
`cd book/ch24; python run_heat.py space`). The four runs are independent
and can be started in parallel; `summary` reads their output.

## Chapter 25

| Script | Produces |
|---|---|
| `run_eigen.py convergence` | Maxwell eigenproblem on the unit square, zero tangential trace, edge space of `vemkit.edge2d`, Voronoi and perturbed quadrilaterals, n = 4 ... 64, k = 1, 2, tau = 1; twelve smallest positive eigenvalues and their relative errors, dense checks for n = 4, 8; `output/conv_<family>_k<k>.csv` |
| `run_eigen.py tau` | stabilization factor tau = 1e-3 ... 1e3 on the meshes with n = 16; number of eigenvalues below 10.5 pi^2, monotonicity in tau; `output/tau_<family>_k<k>.csv` |
| `run_eigen.py summary` | orders against h_max and N^(-1/2), checks, `output/eigen_summary.txt` |
| `fig_eigen.py` | Figure for Chapter 25, `figs/eigen.pdf` (errors against N; eigenvalues below 10.5 pi^2 against tau) |

Run from the folder (`cd book/ch25; python run_eigen.py tau`); `summary` needs the two other runs.
