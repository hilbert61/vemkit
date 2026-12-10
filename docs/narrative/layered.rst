Darcy flow in layered media
===========================

The module ``vemkit.layered`` supports the numerical illustration of
Chapter 23 of the book, which concerns flow in porous media whose
permeability jumps across the interfaces between geological layers.
The unit square is divided into horizontal layers, and the permeability
is a constant multiple of the identity in each of them. The meshes come
from the layered generators of ``meshmanager``. Their cells never cross
an interface, and the region flag of each cell records its layer. The
permeability is evaluated from the ordinate of a point, which gives at
every quadrature point of a cell the value of the layer of that cell.
The test suite checks this agreement on both mesh families.

The test solution is the product of :math:`\sin(\pi x)\sin(L\pi y)`
and the reciprocal of the permeability, for :math:`L` layers of equal
thickness. It vanishes on every interface, so it is continuous, and its
normal flux :math:`\kappa\,\partial u/\partial y` is the same on the two
sides of each interface. The source term does not depend on the
permeability at all. The solution generalizes the jump test of Section
7.2 of the book, where a single vertical interface separates two
materials. Because the source is the same for every contrast, a family
of problems with contrasts from one to a million can be solved on the
same mesh with the same right-hand side.

The error analysed in the book, Theorem 23.1, is the energy error
weighted by the permeability, which ``weighted_energy_error`` computes
through the energy projection of the discrete solution. This norm has a
property that a first experiment brought to light. In a layer with a
large permeability the gradient of the solution is small, of the order
of the reciprocal of the permeability, and the weighted energy of that
layer is small too. The weighted norm is therefore dominated by the
layers with small permeability, and it hardly sees what happens in the
others. On a layered Voronoi mesh with contrast :math:`10^4` and
:math:`k = 2`, the relative weighted error was the same, to three
digits, with and without the scaling of the stabilization, while the
relative error inside the layers with large permeability was four times
larger without the scaling. The function ``layer_energy_errors``
therefore computes the relative energy error of each layer separately,
selecting the cells by their region flag, as the book did for the two
halves of the jump test.

The tests check the interface conditions of the test solution, its
derivatives and its source, and they run a patch test with a piecewise
linear solution whose flux is continuous across the interfaces, which
the method reproduces to round-off with both scalings of the
stabilization. They also check that a common factor in all the
permeabilities leaves the relative errors unchanged when the
stabilization is scaled, and that without scaling the layers with large
permeability lose accuracy, as Section 11.5 of the book predicts.
