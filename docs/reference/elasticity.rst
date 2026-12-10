Linear elasticity: the local element
====================================

Module ``vemkit.elasticity`` (book, Chapter 20, Sections 20.2-20.3).
Plane elasticity, Lame parameters ``lam >= 0``, ``mu > 0``, degree
``k >= 1``.

Degrees of freedom
------------------

- Each component: the dofs of ``vemkit.local2d.LocalElement`` (vertex
  values, ``k - 1`` Gauss-Lobatto values per edge, scaled moments of
  degree ``k - 2``).
- Local order: component by component, ``[0, n)`` for ``u_x``,
  ``[n, 2n)`` for ``u_y``; ``component_dofs(c)`` returns the slice.

Vector basis of ``[P_k]^2``
---------------------------

- 0, 1: translations; 2: rotation ``(m_y, -m_x)``; then ``(m_a, 0)``,
  ``|a| >= 1``, and ``(0, m_a)``, ``|a| >= 1``, ``a != (1, 0)``.
- ``T``: the basis in the component basis ``(m_a, 0), (0, m_a)``.

Functions
---------

- ``lame_from_young(E, nu)`` -> ``(lam, mu)``, plane strain,
  ``-1 < nu < 1/2``.

Classes
-------

- ``ElasticLocalElement(mesh, region, k, lam, mu)``

  - Sizes: ``n_scalar``, ``n_dofs = 2 n_scalar``, ``n_vpoly``.
  - Exact Gram matrices in the vector basis: ``G_eps`` (``int eps :
    eps``), ``G_div`` (``int div div``), ``G_C = 2 mu G_eps + lam
    G_div``.
  - ``D`` (dofs of the basis), ``R`` (rigid-motion conditions: boundary
    means of ``u_x``, ``u_y``, ``u . t``), ``B_green`` (``int eps(q_A) :
    eps(v)``, Green's formula), ``B_div`` (``int div q_A div v``).
  - ``B(energy)``, ``G(energy)``, ``pi_star(energy)``, ``pi(energy)``
    with ``energy="eps"`` (strain-energy projection,
    ``eq:ela-projection``) or ``energy="C"`` (projection orthogonal for
    the elastic energy).
  - ``pi_div_star``: ``L^2`` projection of ``div v`` onto ``P_{k-1}``
    (``eq:ela-div-proj``), scaled monomial coefficients.
  - ``stiffness(form="standard", tau=1.0)``:

    - ``"standard"``: ``Pi^C``, consistency ``G_C``, stabilization
      ``tau (2 mu + lam) (I - Pi^C)^T (I - Pi^C)``;
    - ``"split"``: ``2 mu (consistency G_eps with Pi^eps + tau (I -
      Pi^eps)^T (I - Pi^eps)) + lam pi_div_star^T H_{k-1}
      pi_div_star`` (``eq:ela-split-form``).

  - ``load(f, load="low", quad_degree=None)``, ``f(points) -> (m, 2)``:
    ``"low"`` (``eq:ela-load``: ``Pi^0_{k-2}``, vertex average for
    ``k = 1``) or ``"enhanced"`` (enhanced ``Pi^0_k`` per component).
  - ``dof_values(func)``, ``func(points) -> (m, 2)``.
  - ``projected_strain(u_local, points, energy="eps")`` -> ``(m, 3)``:
    ``eps_11, eps_22, eps_12``.
  - ``projected_stress(u_local, points, form="standard")`` -> ``(m,
    3)``: ``sigma_11, sigma_22, sigma_12``; split form with
    ``Pi^0_{k-1} div u`` in the volumetric part.

Notes
-----

- With ``Pi^eps`` in the standard form, (H1) holds for ``k <= 2`` and
  fails for ``k >= 3`` (test
  ``test_strain_projection_breaks_consistency_of_standard_form``).
- On triangles with ``k = 1``, both forms equal the linear finite
  element matrix (no stabilization).
