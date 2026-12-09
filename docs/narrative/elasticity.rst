Linear elasticity: the local element
====================================

This part of the package implements the local virtual element of
degree :math:`k=1,2,3,\ldots` for plane linear elasticity, following
Sections 20.2 and 20.3 of the book. The module is
``vemkit.elasticity``. The displacement space is the componentwise
space of Chapter 4, so that each component has the degrees of freedom
of the scalar element: the values at the vertices, the values at the
interior Gauss--Lobatto nodes of each edge, and the moments of degree
:math:`k-2` on the element. The element of the module is built on top
of the scalar element, from which it takes the degrees of freedom, the
quadrature rules and the moments. The local unknowns are ordered
component by component, the degrees of freedom of the first component
before those of the second.

The vector polynomials of degree :math:`k` are written in a basis whose
first three fields are the two translations and the rotation. The
remaining fields are the scaled monomials of positive degree in each
component, with one field of degree one removed, so that the basis
spans :math:`[\mathbb{P}_k]^2`. With this choice, the kernel of the
strain is spanned by the first three fields, and the rigid motion of a
projection can be fixed by replacing three rows of the projection
system, as the constant is fixed in the scalar element. The three
conditions are the boundary means of the two components and the
boundary mean of the tangential component.

The integral of the strain of a basis field against the strain of a
virtual function is computed by Green's formula. The traction of a
basis field is a polynomial of degree :math:`k-1` on each edge, and its
product with the trace of a virtual function has degree :math:`2k-1`,
so that the Gauss--Lobatto rule with :math:`k+1` points is exact. The
divergence of the strain of a basis field has degree :math:`k-2`, and
its integral against a virtual function uses the interior moments. In
the same way, the integral of the divergence of a virtual function
against a polynomial of degree :math:`k-1` is computed by Green's
formula, and it gives the :math:`L^2` projection of the divergence onto
:math:`\mathbb{P}_{k-1}`.

Two projections are available. The strain-energy projection is
orthogonal for the integral of the product of the strains, and the
second projection is orthogonal for the elastic energy, which adds the
Lame parameter :math:`\lambda` times the integral of the product of
the divergences. The distinction matters for the consistency of the
local form. In the standard form, the consistency term is the elastic
energy of the projection, and it reproduces the exact form on the
vector polynomials only if the projection is orthogonal for the same
energy. With the strain-energy projection, the volumetric term remains
exact for :math:`k\le 2`, because every polynomial of degree at most
one is harmonic and a harmonic polynomial :math:`s` is such that
:math:`s\,\mathbf{I}` is the strain of a polynomial field of degree
:math:`k`, by the Cauchy--Riemann relations. For :math:`k\ge 3` it is
not exact, and a test of the package measures the defect. The standard
form therefore uses the projection orthogonal for the elastic energy,
as in the founding paper of Beirao da Veiga, Brezzi and Marini. The
split form of Section 20.3 uses the strain-energy projection in the
shear part and the projected divergence in the volumetric part. Both
parts are exact on the vector polynomials, the second because the
divergence of a polynomial of degree :math:`k` has degree :math:`k-1`.

The stabilization is the product of the degrees of freedom on the
complement of the projection. In the standard form it is multiplied by
:math:`2\mu+\lambda`, and in the split form by :math:`2\mu`, so that
the parameter :math:`\lambda` enters the split form only through the
projected divergence. The load term follows the book and uses the
:math:`L^2` projection onto the polynomials of degree :math:`k-2`, or
the vertex average for :math:`k=1`. The enhanced projection onto the
polynomials of degree :math:`k` of the scalar element is available as
an option. The strain and the stress are recovered element by element
from the projection, and in the split form the volumetric part of the
stress uses the projected divergence.

The tests compare every matrix with an exact value. The Gram matrix of
the strains computed through Green's formula agrees with the one
computed from the polygon integrals of the monomials. The projections
reproduce the vector polynomials, keep the three rigid-motion
conditions, and the projected divergence is exact on polynomials. The
stiffness matrices are symmetric, vanish on the rigid motions, and have
exactly three zero eigenvalues. Both forms reproduce the exact bilinear
form when one argument is a vector polynomial and the other an
arbitrary virtual function, and on triangles with :math:`k=1` both
coincide with the stiffness matrix of the linear finite element.
