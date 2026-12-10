Mixed virtual elements for the Darcy problem
============================================

The module ``vemkit.mixed`` implements the mixed virtual element method
of Chapter 15 of the book for the Darcy problem in two dimensions. The
unknowns are the flux :math:`\mathbf{u}=-\mathsf{K}\nabla p` and the
pressure :math:`p`, and the equations are
:math:`\mathsf{K}^{-1}\mathbf{u}+\nabla p=\mathbf{0}` and
:math:`\operatorname{div}\mathbf{u}=f`, with the pressure prescribed on
the boundary. The flux space is the space of Beirao da Veiga, Brezzi,
Marini and Russo introduced in Section 15.2, whose fields have
polynomial normal components of degree :math:`k` on the edges, a
polynomial divergence of degree :math:`k` and a polynomial rotation of
degree :math:`k-1`. The pressures are discontinuous polynomials of
degree :math:`k`. The permeability :math:`\mathsf{K}` is a constant
symmetric positive definite matrix.

The local element is described by its degrees of freedom only. The
first group consists of the moments of the normal component on each
edge against the scaled monomials of one variable, up to degree
:math:`k`. The second group consists of the moments of the field
against the gradients of the scaled monomials of degree between one and
:math:`k`. The third group consists of the moments against the rotated
position :math:`\mathbf{x}^{\perp}` times the scaled monomials of degree
at most :math:`k-1`. The scaling factors of the book make every degree
of freedom of the size of the field. For :math:`k=0` only the edge
moments are present, and the element has one unknown per edge.

Everything the method needs follows from Green's formula and from one
decomposition of the polynomial fields. The divergence of a field of
the space is a polynomial of degree :math:`k`. Its moments against the
scaled monomials equal the boundary integrals of the normal component
against these monomials minus the moments of the field against their
gradients. The first terms are known because the normal component on
each edge is the polynomial of degree :math:`k` whose moments are the
edge degrees of freedom, and the second terms are degrees of freedom of
the second group. A solution with the Gram matrix of the monomials
then gives the coefficients of the divergence.

The :math:`L^2` projection onto the polynomial fields of degree
:math:`k` rests on the decomposition of these fields into the gradients
of the polynomials of degree :math:`k+1` and the fields
:math:`\mathbf{x}^{\perp}` times the polynomials of degree :math:`k-1`.
The module writes the polynomial fields componentwise and builds the
square matrix whose columns are the members of this decomposition. The
moments of a field of the space against a gradient of degree at most
:math:`k` are degrees of freedom of the second group. The moments
against a gradient of degree :math:`k+1` follow again from Green's
formula, with the divergence just computed. The moments against the
fields of the second kind are degrees of freedom of the third group. A
solution with the transpose of the decomposition matrix gives the
moments against the componentwise basis, and a solution with the Gram
matrix gives the coefficients of the projection.

The local bilinear form is the integral of
:math:`\mathsf{K}^{-1}` applied to the projection of the trial field,
times the projection of the test field, plus a stabilization. The
stabilization is the scaled Euclidean product of the degrees of freedom
of the part of the field that the projection does not reproduce,
multiplied by the area of the element and by the mean eigenvalue of
:math:`\mathsf{K}^{-1}`, as in Section 15.3. The local divergence form
is minus the moment of the divergence against the scaled monomials of
the pressure.

The global flux unknowns are attached to the mesh faces and to the
elements. Each face carries :math:`k+1` unknowns, defined with the
normal and the tangent of the face, and each element carries its
interior unknowns. An element sees a face either in its own direction or
in the opposite one. In the second case both the outward normal and the
variable along the edge change sign, so that the local moment of degree
:math:`b` equals the global one times :math:`(-1)^{b+1}`. This sign
rule makes the normal component continuous across the faces and
makes the global flux space a subspace of :math:`H(\operatorname{div})`.
The boundary pressure enters the right-hand side through the integral of
the pressure times the normal component of the test field, which the
edge degrees of freedom determine. The function ``solve_mixed``
assembles the saddle-point system of Section 15.3 and solves it with a
sparse direct solver.

The function ``compute_mixed_errors`` measures four quantities: the
:math:`L^2` error of the projected flux, the :math:`L^2` error of the
divergence, the :math:`L^2` error of the pressure, and the distance
between the discrete pressure and the :math:`L^2` projection of the
exact pressure. The theory of Chapter 15 predicts order :math:`k+1` for
the first three and order :math:`k+2` for the last one.

The tests check the construction at three levels. On each local element
they verify the dimension count of the space, the reproduction of the
polynomial fields by the projection, the exactness of the divergence and
of the moments on these fields, the agreement of Green's formula with
the degrees of freedom of the second group, the symmetry, positivity and
polynomial consistency of the local form, and the commuting property of
the divergence with the interpolation. On the global level they verify
the continuity of the normal moments across the faces and the local
conservation. Finally, a patch test with a pressure of degree
:math:`k+1` and a constant permeability shows that the method reproduces
the exact flux and the projection of the pressure up to round-off on
triangular, quadrilateral, Voronoi, nonconvex and dual meshes, and a
convergence test on Voronoi meshes confirms the predicted orders for
:math:`k=0` and :math:`k=1`.
