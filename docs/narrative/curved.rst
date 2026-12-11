Curved edges
============

The module ``vemkit.curved`` implements the virtual element space with
curved edges of Section 19.2 of the book, due to Beirao da Veiga,
Russo and Vacca, for the Poisson problem on a disc. It also solves the
same problem on the polygon with the same vertices, so that the error
caused by the approximation of the boundary can be compared with the
error of the method on the exact domain.

Edge maps and the disc mesh
---------------------------

Every edge of an element is described by a map from the interval
:math:`[0,1]` to the plane. A straight edge is the segment between its
endpoints, and a curved edge is an arc of a circle parametrized by the
angle. The function ``disc_mesh`` builds a polar mesh of a disc: a
regular polygon in the centre, surrounded by rings of quadrilaterals.
The elements of the outer ring have one boundary edge each, which is
marked as an arc of the circle and run from the first to the second
vertex of the edge in the mesh. The same vertices define the polygonal
approximation of the disc, on which the straight method is solved.

The local space
---------------

On a curved edge, the traces of the functions of the space are the
polynomials of degree :math:`k` in the parameter of the edge. The
nodes of the edge are the images of the Gauss--Lobatto nodes of
:math:`[0,1]`, so that the degrees of freedom have the same layout as
in the standard element, and the global numbering of ``GlobalDofs``
applies without change. Since the Gauss--Lobatto nodes are symmetric,
the nodes of an edge do not depend on the direction in which the edge
is run, and the two elements that share an edge see the same nodes.

The energy projection is computed from Green's formula. The integral of
the trace against the normal derivative of a monomial is computed on
each edge in the parameter, with a Gauss rule of :math:`k+6` points, and
the trace is the Lagrange polynomial of the parameter on the
Gauss--Lobatto nodes. The integral against the Laplacian of a monomial
uses the moments in the element. On a curved element the space does
not contain the polynomials of degree :math:`k`, as Remark 19.2 of the
book states. The matrix of the projection is therefore the exact Gram
matrix of the gradients of the monomials, computed by quadrature on the
curved element, and not the product of the matrices of the right-hand
side and of the degrees of freedom, which coincide only when the
polynomials belong to the space. The constant is fixed as in the
standard element, by the vertex average for :math:`k=1` and by the mean
value for :math:`k\geq2`. The enhanced :math:`L^2` projection, the dofi
stabilization and the load term are those of ``LocalElement``.

The integrals over a curved element use a fan of curved triangles from
the average of its vertices. The triangle of an edge is the image of
the unit square by :math:`(s,t)\mapsto c+s(\gamma(t)-c)`, and a tensor
Gauss rule in :math:`s` and :math:`t` integrates over it with the
Jacobian of this map. The rule is exact for polynomials on the straight
edges and accurate to round-off on the arcs, where six more points are
used in the parameter. The element must be star-shaped with respect to
the average of its vertices, which holds for the polar meshes.

When every arc is replaced by the segment between its endpoints, the
curved element reproduces the stiffness matrix and the load vector of
``LocalElement`` up to round-off; the tests check this for
:math:`k=1,\dots,4`.

The two methods
---------------

The function ``solve_disc`` solves the problem with homogeneous or
nonhomogeneous Dirichlet data in two ways. With ``method="curved"`` the
domain is the disc, the elements of the outer ring are curved, and the
data are imposed at the boundary nodes, which lie on the circle. With
``method="straight"`` the domain is the polygon, all the elements are
standard, and the data are known on the circle only: the value at a
boundary node of the polygon is that of the circle at its radial
projection. This is the situation of Section 19.1 of the book, in which
the boundary condition is imposed on the wrong curve. The errors are
measured on the domain of each method, the disc or the polygon, in the
broken :math:`H^1` seminorm of the energy projection and in the
:math:`L^2` norm of the enhanced projection.

The test problem of the module has the exact solution
:math:`u=(1-x^2-y^2)\,e^{x}`, which vanishes on the unit circle. With
homogeneous data on the true boundary, the straight method imposes zero
on the chords, where :math:`u` does not vanish, and its error stops
decreasing when the degree is raised. With data equal to the exact
solution at the nodes of the polygon, the restriction of :math:`u` would
solve the problem on the polygon, and no error due to the geometry
would appear.

Scope
-----

The module covers circular arcs and the Laplacian. The
polynomial-preserving space of Section 19.3, curved interfaces and the
three-dimensional case are not part of it.
