Serendipity spaces
==================

The module ``vemkit.serendipity`` implements the nodal serendipity
virtual element space in two dimensions, following Sections 17.2 to
17.4 of the book. It computes the local matrices of the Poisson
problem on this space, assembles and solves the global problem, and
counts the unknowns of the serendipity space and of the enhanced space
of Chapter 6, with and without static condensation. These counts are
the basis of the comparison of Section 17.7.

The reduced degrees of freedom
------------------------------

The construction starts from the enlarged space, whose functions have
a trace in the boundary space of degree :math:`k` and a Laplacian in
:math:`\mathbb{P}_k(E)`. On this space the vertex values, the values at
the Gauss-Lobatto nodes of the edges and the scaled moments against
all the monomials of degree at most :math:`k` are unisolvent. The
serendipity space keeps the nodal values and only the moments against
the scaled monomials of degree at most :math:`k-\eta_E`, where
:math:`\eta_E` is the number of distinct straight lines that carry the
edges of the element. When :math:`k<\eta_E` no moment is kept. On a
Voronoi mesh every edge lies on its own line, so that :math:`\eta_E`
equals the number of vertices and an element with five or more
vertices has no interior unknown up to :math:`k=4`. On a mesh of
quadrilaterals it has one interior unknown for :math:`k=4`, against
six in the enhanced space.

The number :math:`\eta_E` is computed by grouping the edges that lie
on the same line, up to round-off, with a union-find structure. Two
edges that are not adjacent may lie on the same line, as on the top
side of a U-shaped element, and the grouping accounts for this case. An
optional angle threshold :math:`\theta_0` implements the stingy count of
Remark 17.10. With the threshold, two adjacent edges whose directions
differ by at most :math:`\theta_0` are counted as one line. The
threshold applies to adjacent edges only, because two parallel edges
on opposite sides of an element, such as the sides of a square, lie on
distinct lines whatever the threshold.

The serendipity projection
--------------------------

Let :math:`\Xi(v)` be the vector of the reduced degrees of freedom of a
function :math:`v`, and let :math:`D` be the matrix whose columns are
the reduced degrees of freedom of the scaled monomials of degree at
most :math:`k`. Property (S) of the book states that :math:`D` has full
column rank. The module measures it by the smallest singular value
:math:`\sigma_D` of :math:`D`, and it rejects an element on which this
value falls below a threshold, with an error that names the element.
The value decreases linearly to zero when two adjacent edges become
collinear while they are counted as two lines, as described in Remark
17.19, and the stingy count removes this near failure.

The serendipity projection :math:`\Pi^S_k v` is the polynomial whose
reduced degrees of freedom are closest to :math:`\Xi(v)` in the
least-squares sense. Its coefficients solve the normal equations
:math:`D^T D c = D^T \Xi(v)`. The module computes them through a QR
factorization of :math:`D`, which gives the same solution without
forming :math:`D^T D` and squaring the condition number.

The lifting to the standard space
---------------------------------

The definition of the serendipity space prescribes the moments that
are not reduced degrees of freedom: they are those of the serendipity
projection. All the moments of degree at most :math:`k` are therefore
known as linear functions of :math:`\Xi(v)`. The moments of degree at
most :math:`k-2`, together with the nodal values, are the degrees of
freedom of the standard space of Chapter 6. The module assembles them
in a lifting matrix :math:`T`, which maps :math:`\Xi(v)` to the degrees
of freedom of the standard element. The energy projection is computed
from these degrees of freedom by Green's formula, exactly as in the
standard element, so that the energy projection of the serendipity
element is the product of the energy projection of
``vemkit.local2d.LocalElement`` and of :math:`T`. No part of the
projection code is duplicated.

The :math:`L^2` projection uses all the moments of degree at most
:math:`k`. It differs from the enhanced projection of the standard
element. In the enhanced space the moments of degree :math:`k-1` and
:math:`k` are those of the energy projection, while in the serendipity
space they are those of the serendipity projection, as the definition
of the space requires. For :math:`k=1` there is no moment, the lifting
is the identity, and the stiffness matrix coincides with that of the
standard element. The load vectors differ, because of the two
definitions of the :math:`L^2` projection.

The local forms
---------------

The local stiffness matrix is the sum of the consistency term, computed
from the energy projection, and of the dofi stabilization on the
reduced degrees of freedom. The stabilization is the Euclidean product
of :math:`(I-P)\Xi(v)` and :math:`(I-P)\Xi(w)`, where :math:`P` maps
the reduced degrees of freedom of a function to those of its energy
projection, so that it vanishes on the polynomials of degree :math:`k`.
The load term is the integral of the source against the :math:`L^2`
projection of the test function. The tests of the module check that
the three projections reproduce the polynomials of degree :math:`k`,
that the stiffness matrix gives the exact energy product of two
polynomials, and that the patch test is passed to round-off on
triangles, squares, distorted quadrilaterals, Voronoi cells and
elements with hanging nodes.

Global problem and static condensation
--------------------------------------

The global numbering keeps the skeleton unknowns of the standard
space, that is, the vertex values and the edge nodes, and appends the
reduced moments element after element. The number of moments may vary
from one element to another, since it depends on :math:`\eta_E`.
Because the moments come after the skeleton unknowns, the static
condensation of ``vemkit.condensation`` applies without change. After
condensation, the global system has the size of the skeleton for the
enhanced space and for the serendipity space alike, as stated in
Section 17.7. The difference between the two spaces then lies in the
size of the local matrices, which the function ``serendipity_counts``
reports together with the global counts. The solution object has the
same interface as the solution of the standard solver, so that the
error routines of ``vemkit.errors`` apply unchanged.

Scope
-----

The module implements the choice :math:`\mathcal{Q}=\mathbb{P}_{k-\eta_E}`
with the scaled monomials as basis of the moments, which satisfies
property (S) on convex elements by Proposition 17.7. The weighted
moments of Proposition 17.8, the diffusion tensors and the reduction
on the faces of a polyhedron are not part of it.
