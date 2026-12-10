The heat equation
=================

The module ``vemkit.parabolic`` supports the numerical illustration of
Chapter 24 of the book, which concerns time-dependent problems. The
model is the heat equation on a polygonal domain, with Dirichlet data
on the whole boundary and a given initial value. The discretization in
space is the one of the earlier chapters: the stiffness matrix collects
the local forms of Chapter 3, consistency plus stabilization, and the
new ingredient is the mass matrix. Its local form is the integral of
the product of the two enhanced :math:`L^2` projections, completed by a
stabilization of the part that the projection does not see. The
stabilization is the Euclidean product of the degrees of freedom scaled
by the area of the element, multiplied by a factor
:math:`\tau_{\mathrm{mass}}`, as in Section 11.6 of the book. With
:math:`\tau_{\mathrm{mass}} = 0` the local mass matrix has the rank of
the space of polynomials of degree :math:`k`, so it is singular on every
element with more degrees of freedom than this dimension; the test suite
checks this rank on a Voronoi mesh for :math:`k = 1, 2, 3`.

The semi-discrete system is integrated by the :math:`\theta`-scheme of
Section 24.2. The value :math:`\theta = 1` gives backward Euler,
:math:`\theta = 1/2` gives Crank-Nicolson, and :math:`\theta = 0` gives
explicit Euler. In the last case a linear system with the consistent
mass matrix remains to be solved at every step, since the virtual
element mass matrix is not diagonal. The load enters through the
:math:`\theta`-average of the projected loads at the two ends of the
step, which keeps the scheme exact for loads linear in time. The
Dirichlet values at the new time are imposed by elimination, and the
matrix of the reduced system, the same at every step, is factorized
once. To avoid an element loop at every step, the load is assembled
through a sparse matrix that maps the values of the source at the
quadrature points of all the elements to the global load vector, so
that a step costs one evaluation of the source and one solution with the
stored factors.

The initial value is by default the discrete elliptic projection of the
initial datum, that is, the virtual element solution of the Poisson
problem whose source is minus the Laplacian of the datum and whose
boundary values are those of the datum. This is the projection of Lemma
24.2 with the projected load, and it is the starting value assumed in
the proof of Theorem 24.3. The degrees of freedom of the datum can be
used instead.

The stability of explicit Euler is governed by the largest eigenvalue
of the pencil formed by the stiffness and mass matrices on the interior
unknowns: the step must be smaller than two divided by this eigenvalue
(Proposition 24.5). The function ``pencil_max_eigenvalue`` computes it
as the reciprocal of the smallest eigenvalue of the reversed pencil, in
which the stiffness matrix plays the role of the mass. The stiffness
matrix is positive definite on the interior unknowns, so the reversed
problem is well posed even when the mass matrix is singular, and a
shift-invert iteration at a negative shift finds the smallest
eigenvalue directly. When the mass matrix is nearly singular, as
without the mass stabilization for :math:`k \ge 2` on fine meshes, the
reversed pencil has a cluster of tiny eigenvalues that a shift far from
zero cannot separate; the shift is then moved closer to zero, from a
millionth of the ratio of the traces of the two matrices down to
:math:`10^{-14}` of it, until the iteration converges. A vanishing smallest eigenvalue is reported as an
infinite largest eigenvalue. On uniform square meshes with
:math:`k = 1` the eigenvalue multiplied by the square of the mesh size
tends to a constant, close to 12, as the mesh is refined, which the
test suite checks between the meshes of 32 and 64 squares per side. On
a Voronoi mesh of 40 cells the eigenvalue with the stabilized mass is
about 281, 1601 and 4030 for :math:`k = 1, 2, 3`, and about
:math:`3.9\cdot 10^4`, :math:`5.4\cdot 10^7` and :math:`6.4\cdot 10^9`
without the mass stabilization: the unstabilized mass matrix of this
mesh is not singular, but it is close to singular, and the explicit
scheme would need a step smaller by the same factors.

The tests verify the scheme on several levels. A solution that is a
polynomial of degree :math:`k` in space and linear in time is
reproduced to round-off by the three schemes, with both initial values,
on a Voronoi mesh and on a distorted quadrilateral mesh, for
:math:`k = 1, 2, 3`. On a fixed mesh the difference with a reference
computed with a very small step decreases at order one for backward
Euler and two for Crank-Nicolson. With zero data, the discrete energy
given by the mass matrix does not increase for
:math:`\theta \ge 1/2`. Explicit Euler with a step five percent below
the limit of the pencil eigenvalue keeps the solution bounded over 300
steps, and five percent above it lets the solution grow by more than
six orders of magnitude. Finally, Crank-Nicolson with a small step on a
sequence of Voronoi meshes gives the spatial orders of Theorem 24.3,
:math:`k` for the energy error and :math:`k + 1` for the :math:`L^2`
error, for :math:`k = 1, 2`.
