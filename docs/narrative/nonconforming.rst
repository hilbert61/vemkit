The nonconforming method
========================

This part of the package implements the nonconforming virtual element
method of degree :math:`k=1,2,3,\ldots` for the Poisson problem in two
dimensions, following Chapter 13 of the book. The module is
``vemkit.nonconforming``. It is independent of the conforming solver,
and it shares with it only the polynomial tools, the quadrature rules,
the assembly of the global matrix and the error records.

The local space of an element prescribes the Laplacian, a polynomial of
degree :math:`k-2`, and the normal derivative on each edge, a
polynomial of degree :math:`k-1`. Its degrees of freedom are the
moments of the trace on each edge against the polynomials of degree at
most :math:`k-1`, and the moments on the element against the scaled
monomials of degree at most :math:`k-2`. The moments on an edge are
defined with the orientation of the mesh face, from its first to its
second vertex, so that the two elements that share the edge use the
same polynomials and the same unknowns. The global unknowns are
therefore numbered by face, :math:`k` per face, followed by the
interior moments, :math:`k(k-1)/2` per element.

The energy projection is computed from Green's formula. The normal
derivative of a scaled monomial of degree :math:`k` is a polynomial of
degree :math:`k-1` on each edge. It is written in the edge polynomials
by interpolation at :math:`k` Gauss points, and its integral against a
virtual function becomes a combination of the edge moments. The
integral against the Laplacian of the monomial uses the interior
moments, as in the conforming element. The constant is fixed by the
mean value on the boundary for :math:`k=1` and by the mean value on
the element for :math:`k\geq 2`. The projection depends only on the
moments, so that it is also defined for any function whose moments are
computed by quadrature, and the tests compare it with the exact
energy projection of a smooth function.

The local stiffness matrix is the sum of the consistency term and of
the stabilization on the degrees of freedom. The load term uses by
default the enhanced :math:`L^{2}` projection onto the polynomials of
degree :math:`k`, whose moments of degree :math:`k-1` and :math:`k`
are those of the energy projection. The option ``load="original"``
uses the projection onto the polynomials of degree :math:`k-2` for
:math:`k\geq 2`, and the energy projection for :math:`k=1`. With this
choice the method loses one order in :math:`L^{2}` for :math:`k=2`,
as the analysis of Chapter 10 predicts for the conforming method, and
a test records this behaviour. The Dirichlet condition is imposed on
the moments of the boundary faces, computed from the boundary data,
and the Neumann data enter through their projection onto the
polynomials of degree :math:`k-1` on each edge.

Two families of edge polynomials are available. The book defines the
edge moments with the scaled monomials of one variable, which take
values in :math:`[-1/2,1/2]` on the edge. With this choice the moments
of degree one and higher are small compared with the mean value, and
the stabilization on the degrees of freedom acts weakly in the
corresponding directions. On square meshes with :math:`k=2` and
:math:`k=3`, the error is then larger than that of the conforming
method, and the observed rates approach the optimal ones only on fine
meshes. The option ``edge_basis="legendre"`` uses the Legendre
polynomials scaled to be orthonormal on the edge. The two families
span the same space, so that the projections are the same, but the
stabilization is better scaled, and the method converges at the
optimal rates from the coarsest meshes, with errors comparable to
those of the conforming method.

The tests check the dimension of the spaces, the reproduction of the
polynomials of degree :math:`k` by the energy projection and by the
enhanced :math:`L^{2}` projection, the agreement of the projection
matrix with the integrals of the gradients of the monomials, the
symmetry of the stiffness matrices and their kernel, and the
orientation of the edge moments. The patch test is checked for
:math:`k=1,2,3` on six mesh families, including the nonconvex
octagons and the meshes with small edges, with both edge bases and
with mixed boundary conditions. On triangles with :math:`k=1` the
solution coincides to round-off with that of a hand-coded
Crouzeix--Raviart method, and the rates of convergence are optimal on
squares and on Voronoi meshes.
