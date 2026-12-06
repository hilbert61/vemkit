# Scripts for the book

One folder per chapter of *The Virtual Element Method* (G. Manzini).
Each script reproduces one table, figure or worked example of the
chapter, using only `vemkit` and `meshmanager` (plus matplotlib for the
figures and SymPy for the exact matrices of the worked examples).
Figures are written to `chNN/figs/` as vector PDF and text results to
`chNN/output/`.

Run a script from the repository root, for example

    python book/ch05/square_k2_matrices.py
