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
