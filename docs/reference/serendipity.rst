Serendipity spaces
==================

Module ``vemkit.serendipity`` (book, Chapter 17, Sections 17.2-17.4,
two dimensions).

Notation
--------

- ``N``: number of vertices of the element; ``k >= 1``: degree.
- ``eta_E``: number of distinct lines that carry the edges.
- Reduced degrees of freedom ``Xi``: (D1) vertex values, (D2)
  Gauss-Lobatto edge nodes, then the scaled moments
  ``(1/|E|) int_E v m_a`` for ``|a| <= k - eta_E`` (none if
  ``k < eta_E``).
- ``S = k N + dim P_{k - eta_E}``: local number of degrees of freedom.

Functions
---------

- ``count_lines(mesh, region, theta0=None)`` -> ``int``.

  - Edges on the same line up to round-off (relative tolerance
    ``1e-10``, adjacent or not) count once.
  - ``theta0`` (radians): also merges *adjacent* edges whose
    directions differ by at most ``theta0`` (stingy count,
    Remark 17.10). Parallel opposite edges are never merged.

- ``solve_serendipity(mesh, k, problem, *, condense=False, theta0=None,
  tau=1.0, quad_degree=None)`` -> ``SerendipitySolution``.

  - ``problem``: ``vemkit.problems.PoissonProblem`` (at least one
    Dirichlet face).
  - ``condense=True``: static condensation of the reduced moments;
    ignored when no element has moments (``info["condensed"]`` is then
    ``False``).
  - ``tau``: factor of the stabilization; ``quad_degree``: rule of the
    load (default ``2 k + 4``).

- ``serendipity_local_systems(mesh, k, f, gdofs, *, tau=1.0,
  quad_degree=None)``: generator of ``(g, ke, fe)``, as
  ``vemkit.assembly.poisson_local_systems``.
- ``serendipity_counts(mesh, k, theta0=None)`` -> ``dict``:

  - ``n_skeleton``: ``nV + (k - 1) nF`` (size of both condensed
    systems);
  - ``n_enhanced``, ``n_serendipity``: all unknowns;
  - ``moments_enhanced``, ``moments_serendipity``: interior unknowns;
  - ``local_enhanced``, ``local_serendipity``: sum over the elements of
    the squared local sizes;
  - ``eta_min``, ``eta_max``.

Constant
--------

- ``SIGMA_MIN = 1e-8``: default lower bound of ``sigma_D``.

Class ``SerendipityElement``
----------------------------

``SerendipityElement(mesh, region, k, *, theta0=None,
sigma_min=SIGMA_MIN)``. Raises ``ValueError`` if
``sigma_D < sigma_min`` (property (S) fails); the message gives the
region, ``sigma_D``, ``eta_E`` and ``k``.

Attributes:

- ``base``: ``LocalElement`` of degree ``k`` (scaled monomials).
- ``dofs``, ``basis``, ``area``: those of ``base``.
- ``eta``, ``n_moments`` (``dim P_{k - eta_E}``), ``n_dofs`` (``S``),
  ``n_poly`` (``dim P_k``).
- ``D`` (``S x npoly``): ``Xi`` of the scaled monomials.
- ``sigma_D``: smallest singular value of ``D``.
- ``pi_s_star`` (``npoly x S``): serendipity projection, least squares
  by QR.
- ``moments`` (``npoly x S``): scaled moments of degree ``<= k``; the
  reduced ones copied, the others those of ``Pi^S v``.
- ``lift`` (``base.n_dofs x S``): degrees of freedom of the standard
  element from ``Xi``.
- ``G``, ``H``: those of ``base``.
- ``pi_nabla_star = base.pi_nabla_star @ lift``; ``pi_nabla = D
  pi_nabla_star``.
- ``pi_zero_star = H^{-1} |E| moments``; ``pi_zero = D pi_zero_star``.

Methods:

- ``moment_dofs()``: local indices of the reduced moments.
- ``dof_values(func, quad_degree=None)``: ``Xi`` of a function (moments
  by the rule of degree ``2 k``).
- ``consistency()``: ``pi_nabla_star^T G~ pi_nabla_star``.
- ``stabilization()``: ``(I - pi_nabla)^T (I - pi_nabla)``.
- ``stiffness(tau=1.0)``: ``consistency() + tau stabilization()``.
- ``load(f, quad_degree=None)``: ``pi_zero_star^T int_E f m``.

Class ``SerendipityDofs``
-------------------------

``SerendipityDofs(mesh, k, theta0=None)``, subclass of
``vemkit.dofs.GlobalDofs``.

- Numbering: vertices, edge nodes (as ``GlobalDofs``), then the reduced
  moments of region 0, region 1, ...
- ``eta``, ``n_moments`` (arrays over the regions), ``offset`` (first
  moment of each region; last entry ``n_dofs``).
- ``n_dofs``, ``n_skeleton``.
- ``interior(region, alpha)``: global index; ``IndexError`` if
  ``alpha >= n_moments[region]``.
- ``local_to_global(region)``: global indices of ``Xi`` (cached).
- Inherited: ``edge_node``, ``node_coords``, ``boundary_dofs``.

Class ``SerendipitySolution``
-----------------------------

Subclass of ``vemkit.solve.DiscreteSolution``; ``element(region)``
returns a ``SerendipityElement`` (with ``options["theta0"]``), so that
``vemkit.errors.compute_errors``, ``projection`` and ``vertex_values``
apply unchanged. ``options``: ``theta0``, ``tau``, ``stab="dofi"``.

Scope
-----

- Moments against ``P_{k - eta_E}`` in scaled monomials only (convex
  elements, Proposition 17.7); weighted moments (Proposition 17.8) not
  implemented. Nonconvex elements are accepted when ``sigma_D`` passes
  the check.
- Laplacian only; dofi stabilization only.
