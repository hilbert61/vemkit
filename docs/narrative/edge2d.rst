Two-dimensional edge virtual elements
=====================================

The module ``vemkit.edge2d`` implements the two-dimensional edge
virtual element space of Section 16.2 of the book, the nodal space that
precedes it in the discrete sequence, and the discrete gradient that
connects them. It provides the stiffness and mass matrices needed by
the Maxwell eigenproblem of Section 25.3. The edge space of degree
:math:`k\geq 1` contains the fields whose tangential component is a
polynomial of degree :math:`k` on each edge, whose divergence is a
polynomial of degree :math:`k` and whose rotation
:math:`\operatorname{rot}\mathbf{v}=\partial_1 v_2-\partial_2 v_1` is a
polynomial of degree :math:`k-1`. The nodal space has degree
:math:`k+1`, and its gradients lie in the edge space. The permittivity
:math:`\varepsilon` and the permeability :math:`\mu` are positive
constants.

The local element is described by its degrees of freedom only. The
first group consists of the moments of the tangential component on each
edge against the scaled monomials of one variable, up to degree
:math:`k`, with the counterclockwise tangent of the element. The second
group consists of the moments of the field against the position
:math:`\mathbf{x}^{\ast}=\mathbf{x}-\mathbf{x}_E` relative to the
centroid, times the scaled monomials of degree at most :math:`k`. The
third group consists of the moments of the rotation against the scaled
monomials of degree between one and :math:`k-1`. The scaling factors
make every degree of freedom of the size of the field. The interpolant
of a given field needs only its values, because the moments of the
rotation are computed through the Green formula.

The rotation is the first computable quantity. Its mean over the
element is the integral of the tangential component along the
boundary, which the edge moments determine, and its other moments are
the degrees of freedom of the third group. A solution with the Gram
matrix of the monomials gives its coefficients, so that the stiffness
matrix :math:`\int_E\mu^{-1}\operatorname{rot}\mathbf{v}\,
\operatorname{rot}\mathbf{w}` is exact.

The :math:`L^2` projections onto the polynomial fields of degree
:math:`k` and :math:`k+1` rest on the Koszul decomposition, in which a
polynomial field of degree :math:`m` is the sum of the rotated gradient
of a polynomial of degree :math:`m+1` and of :math:`\mathbf{x}^{\ast}`
times a polynomial of degree :math:`m-1`. The moments against the
second part are degrees of freedom of the second group, for both
:math:`m=k` and :math:`m=k+1`; this is the reason why the second group
goes up to degree :math:`k`. The moments against the first part follow
from the Green formula: the integral of the field against the rotated
gradient of a polynomial equals the integral of the rotation against
the polynomial minus the boundary integral of the tangential component
against it. Both terms are known. A linear solve with the matrix of the
decomposition gives the moments against the componentwise basis, and a
solve with the Gram matrix gives the projection.

The discrete inner product on the edge space is that of Section 25.1.
Its consistency part is the integral of :math:`\varepsilon` times the
product of the projections of degree :math:`k`. Its stabilization part
is the form of Beirao da Veiga, Mascotto and Meng, applied to the
difference between a field and its projection. That form sums the
boundary integral of the tangential components weighted by the
diameter, the integral of the rotations weighted by the square of the
diameter, and the integral of the projections of degree :math:`k+1`.
The module returns the two parts separately, so that the factor
:math:`\tau` of Section 25.3 multiplying the stabilization can be
varied without a new assembly.

The global unknowns are numbered as in the module ``vemkit.mixed``.
Each mesh face carries :math:`k+1` unknowns, defined with the tangent
from the first to the second vertex of the face. A local unknown of
degree :math:`b` equals the global one times :math:`\sigma^{b+1}`, where
:math:`\sigma=\pm1` records whether the element traverses the face in
its own direction. The interior unknowns follow, element by element.
The boundary unknowns are removed to obtain the space with zero
tangential trace.

The nodal space of degree :math:`k+1` is not assembled as a discrete
problem. It serves to build the discrete gradient, which is computed
exactly from the degrees of freedom. On a face, integration by parts
expresses the moments of the tangential derivative through the values
at the two endpoints and the moments of the function of one degree
less. The second group of edge unknowns of a gradient coincides, up to
the factor :math:`1/h_E`, with the interior nodal unknowns, which are
moments of the gradient against :math:`\mathbf{x}^{\ast}`. The third
group vanishes, because the rotation of a gradient is zero.

The tests check the exactness of the two projections on polynomial
fields and their compatibility, since projecting the projection of
degree :math:`k+1` onto degree :math:`k` must return the projection of
degree :math:`k`. They check the consistency of the mass form on
polynomial fields for several values of :math:`\tau`, the singularity
of the consistency part alone, and the positive definiteness of the
full form. They check that the discrete gradient of the interpolant of
a polynomial of degree :math:`k+1` equals the interpolant of its
gradient, that the stiffness matrix annihilates the discrete
gradients, and that the rank of the stiffness matrix equals the
difference between the dimensions of the edge space and of the nodal
space with zero boundary values. A dense generalized eigensolve
confirms that the number of zero eigenvalues equals the dimension of
the nodal space, as stated in Section 25.3, and that the first twelve
positive eigenvalues on the unit square approximate
:math:`\pi^2(m^2+n^2)` with the right multiplicities.
