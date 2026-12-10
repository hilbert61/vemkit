Hyperelasticity: the lowest-order local element
===============================================

This part of the package implements the local virtual element of
degree :math:`k=1` for plane-strain hyperelasticity, following Sections
21.1, 21.3 and 21.4 of the book. The module is
``vemkit.hyperelasticity``. The displacement is linear on each edge of
the polygon, and its degrees of freedom are the values of the two
components at the vertices. The local unknowns are ordered component by
component, as in the module for linear elasticity, so that the two
modules share the same conventions and can be compared directly.

The material is the compressible neo-Hookean law of the book, written
as the sum of a shear part and a volumetric part. The shear part is
:math:`W_s(\mathbf{F})=\tfrac{\mu}{2}(\mathrm{tr}\,\mathbf{F}^T
\mathbf{F}-2-2\ln\det\mathbf{F})`, and the volumetric part is
:math:`U(J)=\tfrac{\lambda}{2}(\ln J)^2`. For small displacement
gradients the sum reduces to linear elasticity with Lam\'e parameters
:math:`\lambda` and :math:`\mu`. The class ``NeoHookean`` returns the
energy, the first Piola--Kirchhoff stress and the fourth-order tangent
of each part and of the pointwise law :math:`W_s(\mathbf{F})+
U(\det\mathbf{F})`.

The element evaluates the two parts on different kinematic quantities.
The shear part is evaluated on the projected deformation gradient
:math:`\mathbf{F}_E=\mathbf{I}+\Pi^0_0\nabla\mathbf{u}_h`. Since the
displacement is linear on each edge, the boundary integral that defines
the projection reduces to a weighted sum of the vertex values, with one
vector of weights per vertex. The volumetric part is evaluated on the
element volume change :math:`J_E`, the ratio between the area of the
deformed polygon and the area of the element. This ratio is the exact
mean of :math:`\det\mathbf{F}` over the element, because the
determinant is a null Lagrangian; for :math:`k=1` the edges stay
straight and the deformed area is given by the shoelace formula. The
volumetric energy is therefore the finite-strain counterpart of the
term with :math:`\lambda` in the split form of Chapter 20, and the
element is free of volumetric locking without a pressure field. The
derivatives of :math:`J_E` are those of the shoelace formula: its
gradient is linear in the deformed coordinates and its second
derivative is a constant matrix.

The stabilization is the dofi product of the part of the displacement
that the energy projection does not see, with the projection of Chapter
3 applied to each component. It is multiplied by a scaling
:math:`\alpha_E`, and four choices are available. The first uses the
initial moduli, :math:`2\mu+\lambda`, as in the standard form of
Chapter 20. The second uses the shear modulus :math:`\mu` alone. The
third uses one quarter of the trace of the material tangent at a frozen
state, which is the trace-based choice of Chi, Beir\~ao da Veiga and
Paulino. The fourth switches the stabilization off and is used in the
tests. The frozen state of the third choice is passed by the caller,
typically the solution of the previous load step; the scaling is held
fixed when the tangent is computed, so that the element tangent is the
exact second derivative of the element energy at fixed scaling.

The tests check each ingredient separately. The stress and the tangent
of the material are compared with finite differences of the energy and
of the stress. The element residual is compared with finite differences
of the element energy, and the element tangent with finite differences
of the residual, for all four scalings and on six mesh families. An
affine deformation is reproduced exactly: the projected deformation
gradient is the prescribed matrix, the volume change is its determinant
and the stabilization vanishes. At the reference configuration and
without stabilization, the element tangent coincides with the
consistency and volumetric parts of the split form of the linear
element of degree one. Finally, the element energy is unchanged when a
rigid motion is superposed on the deformation, for all scalings; this
is the numerical counterpart of the objectivity remark of Section 21.3.
