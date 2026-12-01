# vemkit

Companion code of the book The Virtual Element Method.

`vemkit` is a pure-Python implementation of the virtual element
method, written from the formulas and the notation of the book
*The Virtual Element Method* by G. Manzini (in preparation).
It produces the numerical tables and figures of the book.

Meshes are handled by the independent package
[`meshmanager`](https://github.com/hilbert61/meshmanager).

**Status:** early development (version 0.0.5). The polynomial layer,
the quadrature rules, the degrees of freedom and the local element of
any degree (projections, stiffness with three stabilizations, mass and
load) are in place; the global solver follows. The development plan
proceeds one step at a time.

## Installation

Python 3.11 or later is required.

```bash
git clone https://github.com/hilbert61/vemkit.git
cd vemkit
pip install -e ".[dev]"
```

## Running the checks

```bash
ruff check .
pytest
```

## Documentation

The documentation, in the `docs/` folder, has two parts: a narrative
part, in prose, and a reference part for users and developers. Build it
with

```bash
pip install -e ".[docs]"
sphinx-build -W -b html docs docs/_build/html
```

## Licence

BSD 3-Clause. See [LICENSE](LICENSE).
