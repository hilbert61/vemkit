Local forms
===========

The discrete problem is assembled from three local quantities on each
element: the stiffness matrix of the Laplacian, the mass matrix, and
the load vector. They are methods of the class ``LocalElement``, and
the stabilizations they use are collected in the module
``vemkit.stabilization``.

The local stiffness matrix is the matrix of the discrete bilinear form
of Section 4.2 of the book. Its first part, the consistency matrix,
is the energy product of the projections of the basis functions. It is
obtained from the matrix :math:`G` with its first row set to zero,
because that row holds the condition that fixes the constant and not
an energy product, and from the energy projection in the monomial
basis. The second part is the stabilization. It is written as
:math:`(I-P)^T S_0 (I-P)`, where :math:`P` is the matrix of a
projection onto the polynomials of degree :math:`k` in the basis of the
degrees of freedom and :math:`S_0` is a symmetric matrix on the degrees
of freedom. The factor :math:`I-P` makes the stabilization vanish on
the polynomials, so that the local form is exact whenever one of its
arguments is a polynomial of degree :math:`k`. The default projection is
the energy projection, as in the original presentation of the method.
The enhanced :math:`L^2` projection can be chosen instead; with the
Euclidean stabilization it reproduces the stiffness matrix of the C++
code. A factor multiplying the stabilization is available and is one by
default.

Three choices of :math:`S_0` are offered. The Euclidean choice is the
identity, the product of the vectors of degrees of freedom of
Section 4.2 of the book. Its scaling is correct in two dimensions
because every degree of freedom of a function of order one is of order
one. The diagonal choice, known as the D-recipe, replaces the identity
by the diagonal matrix whose entries are the diagonal entries of the
consistency matrix, bounded from below by a floor equal to one by
default. It adapts the weight of each degree of freedom to the energy
that the consistency term attributes to it, and the floor keeps at
least the control of the Euclidean choice where that energy is small.
A floor equal to zero gives the diagonal of the consistency matrix
alone. The boundary choice is the integral of the product of the
tangential derivatives along the boundary of the element, multiplied
by its diameter. On each edge, a function of the space is the
polynomial of degree :math:`k` that interpolates the values at the
Gauss-Lobatto nodes, so the integral is computed exactly from a
one-dimensional stiffness matrix on these nodes, scaled by the ratio of
the diameter to the length of the edge. For :math:`k \geq 2` the
boundary term does not see the interior moments, and the Euclidean
product of the moments is added.

The local mass matrix is the :math:`L^2` product of the enhanced
projections of the basis functions, plus the Euclidean stabilization
of the remainder multiplied by the area of the element, which gives the
scaling of the :math:`L^2` norm. The local load vector contains the
integrals of the source against the enhanced projections of the basis
functions. These integrals are the product of the transpose of the
projection matrix with the moments of the source against the scaled
monomials, which are computed with the centroid sub-triangle rule. This
is the load term of the C++ code and of Section 4.5 of the book.

The tests verify, for every stabilization and both projections, that
the stiffness matrix is symmetric, that it is exact on the
polynomials, and that its kernel is the space of constants and nothing
more. They verify that the mass matrix is symmetric, positive definite
and exact on the polynomials, and that the load vector is exact for
polynomial sources. Under a dilation of the element, the stiffness
matrix does not change and the mass matrix and the load vector of a
constant source are multiplied by the square of the factor. On the unit
square with :math:`k=1`, the stiffness matrix equals the matrix given
in Section 3.5 of the book, and the formula of the C++ code is
reproduced on Voronoi cells. The tests also show a limitation of the
scaled monomials. The interior moments against the monomials of high
degree are small numbers, and the basis functions dual to them have
large energy. On a Voronoi mesh the largest eigenvalue of the Euclidean
stiffness matrix grows from about :math:`2.5` for :math:`k=1` to about
:math:`1.7\cdot 10^{8}` for :math:`k=5`, while the smallest nonzero
eigenvalue stays of order :math:`0.1`. Orthonormal bases for the
moments, planned in a later step, address this growth. The boundary
stabilization is larger on cells with short edges, because of the
ratio between the diameter and the edge length.
