Stokes flow: the local elements
===============================

This part of the package implements the two local virtual elements for
the Stokes problem that the book compares in Chapter 22. The module is
``vemkit.stokes``. The first element is the divergence-free element of
Beirao da Veiga, Lovadina and Vacca, described in Section 22.2 of the
book. The second element takes the scalar space of Chapter 4 for each
velocity component and imposes the incompressibility through the
divergence projected onto the polynomials of degree :math:`k-1`, as in
Section 22.3. Both elements use discontinuous pressures of degree
:math:`k-1`, written in the scaled monomials of the element, and both
return the local matrix of the form
:math:`b(\mathbf{v},q)=-\int_E q\,\Pi^0_{k-1}\operatorname{div}\mathbf{v}`.
For the divergence-free element the projection is the identity, since
the divergence of every function of the space is a polynomial of degree
:math:`k-1`.

The divergence-free element is defined for :math:`k\ge 2`. Its local
unknowns are the values of the two components at the vertices and at
the interior Gauss--Lobatto nodes of the edges, the moments of the
velocity against the space :math:`\mathcal{G}_{k-2}^\perp`, and the
moments of the divergence against the scaled monomials of degree
between one and :math:`k-1`. The space :math:`\mathcal{G}_{k-2}^\perp`
is the :math:`L^2(E)`-orthogonal complement of the gradients of
:math:`\mathbb{P}_{k-1}` in :math:`[\mathbb{P}_{k-2}]^2`. The module
computes a basis of it on each element as the null space of the
products with the gradients, and it orthonormalizes this basis for the
scaled inner product :math:`|E|^{-1}\int_E`. The space is empty for
:math:`k=2`, so that the lowest-order element has only nodal unknowns
and divergence moments. The moments of the divergence are scaled by
:math:`h_E/|E|`, so that all the unknowns have the size of a velocity.

All the computations of the element rest on one identity. The
divergence of a virtual function is a polynomial of degree :math:`k-1`.
Its moment of degree zero is the boundary flux, which the nodal values
determine, and its other moments are unknowns; the module therefore
recovers the divergence exactly. A vector polynomial
:math:`\mathbf{q}` of degree :math:`k-2` splits into the gradient of a
polynomial :math:`\varphi` of degree :math:`k-1` and an element of
:math:`\mathcal{G}_{k-2}^\perp`. The integral of a virtual function
against the gradient part follows from Green's formula, as the boundary
integral of :math:`\varphi\,\mathbf{v}\cdot\mathbf{n}` minus the
integral of :math:`\varphi` times the divergence, and the integral
against the orthogonal part is an unknown. The module thus obtains the
moments of the velocity against :math:`[\mathbb{P}_{k-2}]^2`, and from
them the :math:`L^2` projection of degree :math:`k-2` used for the
load. The energy projection onto :math:`[\mathbb{P}_k]^2` then follows
as in the scalar element: the boundary term of Green's formula is
computed with the Gauss--Lobatto rule, which is exact for degree
:math:`2k-1`, and the interior term involves the Laplacian of a vector
polynomial, which has degree :math:`k-2`. The constants are fixed by
the cell means of the two components, which are moments against
:math:`[\mathbb{P}_0]^2`.

The local stiffness matrix is the viscosity times the consistency
term on the energy projection plus the Euclidean product of the
unknowns of the remainder, as in Section 22.2.3 of the book. The load
is the integral of the force against the :math:`L^2` projection of
degree :math:`k-2` of the test function, which is the choice of the
book and of the original paper. The interpolation of a given velocity
field computes the nodal values directly, the moments against
:math:`\mathcal{G}_{k-2}^\perp` by a quadrature rule on the element,
and the divergence moments by Green's formula, so that no derivative
of the field is needed.

The componentwise element is built on the elasticity element of
``vemkit.elasticity``, from which it takes the degrees of freedom, the
projected divergence and the load. Its consistency term is, by
default, the integral of the product of the :math:`L^2` projections of
degree :math:`k-1` of the gradients, which is the choice of Manzini and
Mazzia. The projection of the gradient of each component is computed by
Green's formula from the boundary values and the interior moments. The
alternative consistency term uses the energy projection of each
component; it is needed to compare the two families algebraically, as
in Proposition 22.12 of the book. In both cases the stabilization is the
Euclidean product of the unknowns of the remainder of the energy
projection of each component.

The tests check the number of unknowns against Eq. (22.12) of the book,
including the counts 22 and 36 on a pentagon; the orthogonality and the
normalization of the basis of :math:`\mathcal{G}_{k-2}^\perp`; the
agreement of the interpolation with the unknowns of vector polynomials;
the exactness of the projection, of the moments, of Green's formula and
of the divergence on :math:`[\mathbb{P}_k]^2`; the consistency of the
local form against arbitrary virtual functions; the kernel of the
stiffness matrix, which consists of the constant fields; the exactness
of the load on data of degree :math:`k-2`; and, for the componentwise
element, the consistency of both terms, the exactness of the projected
gradient, and the agreement of the two elements on the divergence of
polynomial fields.

The global solver
-----------------

The second part of the module solves the Stokes problem on a polygonal
mesh of the unit square, with the velocity prescribed on the whole
boundary. The velocity unknowns of the divergence-free method are
numbered with the nodal values of the first component, the nodal values
of the second component, and then the interior unknowns of each element
in blocks; the nodal values share the numbering of the scalar space.
The componentwise method uses the numbering of the elasticity solver.
The pressure is discontinuous, so its unknowns are numbered element by
element. The local stiffness matrices, the local divergence matrices
and the local loads are assembled into a symmetric saddle-point system.
The boundary values of the velocity are eliminated, and the mean of the
pressure is set to zero by one Lagrange multiplier. The system is solved
by a sparse direct method.

The reduced problem of Proposition 22.11 is available for the
divergence-free method. In the reduced space the divergence is constant
on each element and equal to the boundary flux divided by the area, so
the divergence moments are a linear function of the nodal values. The
element writes this relation as a rectangular matrix, which the solver
uses to restrict the local matrices, and the pressure is reduced to its
constant part. The tests confirm that the reduced and the full problems
give the same velocity and that the reduced pressure is the element
mean of the full one.

The module also provides the map of Proposition 22.12, which writes the
unknowns of the componentwise element in terms of those of the
divergence-free element. Its rows are the nodal values and the moments
of each component against the scaled monomials of degree :math:`k-2`,
which the divergence-free element computes from its own unknowns. The
tests verify the three identities of the proof for :math:`k=2,3,4`: the
consistency terms, with the energy projection in the componentwise
element, the divergence matrices and the loads coincide after the
change of unknowns. They also solve the componentwise problem with the
stabilization of the divergence-free element written in the new
unknowns, and recover the divergence-free velocity and pressure to
round-off.

The exact solutions are defined on the unit square. The smooth velocity
is the rotation of the stream function
:math:`\sin^2(\pi x)\sin^2(\pi y)`, which vanishes with its gradient on
the boundary. The pressures are :math:`A\sin(2\pi x)\cos(2\pi y)` and
the polynomials :math:`A(x^d+y^d-2/(d+1))`, both with zero mean. A
hydrostatic problem pairs the zero velocity with one of these pressures
and the force :math:`f=\nabla p`. The errors are measured through the
energy projection of the discrete velocity, in the :math:`H^1`
seminorm and in :math:`L^2`, and the pressure error in :math:`L^2`. The
record also reports the :math:`L^2` norm of the divergence: the exact
divergence for the divergence-free method, and the divergence of the
energy projection for the componentwise method, whose divergence is not
computable.
