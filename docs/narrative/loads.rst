Load terms of the original space
================================

The module ``vemkit.loads`` supports the numerical check of the load
terms of the original virtual element space, which Section 10.3 of the
book analyses in Lemma 10.7 and summarizes in Table 10.1. In the
original space the :math:`L^2` projection of degree :math:`k` is not
computable from the degrees of freedom, and the load term must be built
with what is available. For :math:`k = 1` the classical choice of
Section 3.6 multiplies the mean value of the source on each element by
the vertex average of the test function. For :math:`k \geq 2` the load
uses the projection onto the polynomials of degree :math:`k-2`, which
the interior moments determine, as in Section 4.3.

The module rests on one observation. The energy projection is computed
from the degrees of freedom by the same formulas in the original and in
the enhanced space, so the local stiffness matrices of the two spaces
coincide. A discrete solution in the original space is therefore the
solution of the same linear system with a different load vector, and
the existing assembly and solver of the package can be reused without
change. The function ``solve_poisson_load`` assembles the stiffness
matrices as ``solve_poisson`` does and replaces only the local load
vectors.

For :math:`k = 1` the local load vector has the value
:math:`|E|\,\bar f_E / N_E` on each vertex, where :math:`\bar f_E` is
the mean value of the source computed with the element rule. For
:math:`k \geq 2` the coefficients of the projection of each basis
function onto the scaled monomials of degree :math:`k-2` are obtained
by solving a Gram system whose right-hand side is given by the interior
moments, and the load vector is the product of these coefficients with
the moments of the source.

The errors of a solution in the original space must be measured
through a polynomial that is computable in that space. The energy
projection is the natural choice, and the scripts of the book pass
``l2="nabla"`` to ``compute_errors`` for this reason.

The test suite checks four properties. The vertex-average load has the
expected value for a constant source, and its sum equals the integral
of a linear source. The projection onto the polynomials of degree
:math:`k-2` reproduces these polynomials, so that the two load terms
coincide when the source has degree at most :math:`k-2`, and the patch
test passes in the original space for :math:`k = 2` and :math:`k = 3`.
Finally, on Voronoi meshes the original load for :math:`k = 2` gives an
:math:`L^2` rate close to two, while the enhanced load gives a rate
close to three, which is the loss of one order of Table 10.1.
