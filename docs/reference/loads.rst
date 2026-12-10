Load terms of the original space
================================

Module ``vemkit.loads`` (book, Sections 3.6, 4.3 and 10.3, Lemma 10.7,
Table 10.1).

Functions
---------

- ``load_vector(el, f, kind="enhanced", quad_degree=None)`` -> local
  load vector, shape ``(n_dofs,)``:

  - ``kind="enhanced"``: ``int_E f Pi^0_k phi_i``, same as
    ``LocalElement.load``;
  - ``kind="original"``, ``k = 1``: ``|E| fbar_E / N_E`` on the vertex
    dofs, zero elsewhere (``eq:load-k1``);
  - ``kind="original"``, ``k >= 2``: ``int_E f Pi^0_{k-2} phi_i``
    (``eq:load-original-k``).

  ``quad_degree`` defaults to ``2 k + 4``. Raises ``ValueError`` for an
  unknown ``kind``.
- ``original_projection(el)`` -> ``Pi^0_{k-2}`` of the basis functions
  in the scaled monomials, shape ``(n_poly(k-2), n_dofs)``; from the
  interior moments and the Gram matrix of the monomials of degree
  ``<= k - 2``. Requires ``k >= 2``.
- ``solve_poisson_load(mesh, k, problem, *, load="enhanced",
  stab="dofi", projector="nabla", tau=1.0, floor=1.0,
  quad_degree=None)`` -> ``DiscreteSolution``; the stiffness matrices
  of ``solve_poisson``, the load vectors of ``load_vector``;
  ``options["load"]`` records the choice. Monomial bases and the
  vertex-average constant condition only.

Constants
---------

- ``LOADS = ("enhanced", "original")``.

Notes
-----

- The stiffness matrix is the same in the original and in the enhanced
  space; only the load vector changes.
- Measure the errors of an original-space solution with
  ``compute_errors(sol, exact, l2="nabla")``: ``Pi^0_k`` is not
  computable in the original space.

Tests
-----

``tests/test_loads.py``: constant and linear sources for ``k = 1``;
reproduction of ``P_{k-2}`` (``k = 2, 3, 4``); equality of the two loads
for sources of degree ``<= k - 2``; patch test in the original space
(``k = 2, 3``); equality with ``solve_poisson`` for the enhanced load;
``L^2`` rate of the original load for ``k = 2`` on Voronoi meshes
(``n = 16, 32``) between 1.5 and 2.3.
