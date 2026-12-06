Orthonormal polynomial bases
============================

The scaled monomials are close to linearly dependent in
:math:`L^2(E)` on elongated elements and for large :math:`k`. Their Gram
matrix :math:`H` and the matrix :math:`G` of the energy projection then
become ill-conditioned, and two different problems follow. The local
projections are computed with large round-off errors, and the interior
moments taken against the monomials make the global matrix
ill-conditioned. The package offers an orthonormal basis for each of
the two roles, through two independent options of ``LocalElement``,
of both solvers and of the diagnostics: ``projection_basis`` and
``moment_basis``. Both default to the scaled monomials.

Construction
------------

On each element, the scaled monomials are orthonormalized with respect
to the scaled inner product :math:`(1/|E|)\int_E p\,q`, by the modified
Gram-Schmidt procedure applied twice to each vector. The Gram matrix of
the monomials is computed exactly, as before, and the procedure
produces an upper triangular matrix :math:`U` whose columns are the
coefficients of the orthonormal polynomials in the monomials. Since the
monomials are ordered by degree, the first :math:`\dim P_d(E)`
orthonormal polynomials span :math:`P_d(E)` for every :math:`d`. The
same matrix therefore provides the orthonormal basis of
:math:`P_{k-2}(E)` for the moments and that of :math:`P_k(E)` for the
projections. The scaling by :math:`1/|E|` keeps the moments of a
function of order one of order one, like the vertex values and the
edge nodes.

Projection basis
----------------

With ``projection_basis="orthonormal"`` the projections
:math:`\Pi^\nabla_k` and :math:`\Pi^0_k` are written in the orthonormal
basis of :math:`P_k(E)`, and so are the matrices :math:`D`, :math:`B`,
:math:`G`, :math:`H` and :math:`C`, the load term and the error
computation. The matrix :math:`H` becomes :math:`|E|` times the
identity. The enhancement is kept as before, with the moments of
degree :math:`k-1` and :math:`k` prescribed against the scaled
monomials, so the enhanced space, the projections and the discrete
solution do not depend on the choice of the basis. Only the round-off
changes. On a Voronoi mesh the largest error of the identity
:math:`\Pi^\nabla_k D=I` over the elements is about :math:`2\cdot
10^{-5}` with the monomials and about :math:`10^{-10}` with the
orthonormal basis for :math:`k=5`. The error of the patch test falls
from about :math:`5\cdot 10^{-12}` to about :math:`10^{-14}` when both
options are orthonormal.

Moment basis
------------

With ``moment_basis="orthonormal"`` the interior degrees of freedom are
the moments :math:`(1/|E|)\int_E v\,q_\beta` against the orthonormal
basis of :math:`P_{k-2}(E)`. This changes the meaning of the interior
unknowns and the Euclidean product of the degrees of freedom, so it
changes the stabilization and the discrete solution, which keeps the
optimal rates of convergence. It also changes the conditioning. On a
mesh of :math:`32\times 32` squares, the condition number of the global
matrix for :math:`k=3,4,5` falls from about :math:`6\cdot 10^5`,
:math:`5\cdot 10^7` and :math:`3\cdot 10^9` to about
:math:`3\cdot 10^4`, :math:`10^5` and :math:`2\cdot 10^5`. On a Voronoi
mesh, the largest ratio of the extreme nonzero eigenvalues of the
local stiffness matrices for :math:`k=5` falls from about
:math:`7\cdot 10^{13}` to about :math:`10^5`. The condition number of the
condensed matrix is essentially the same with the two moment bases,
about :math:`2\cdot 10^3` for :math:`k=5` on the same mesh of squares.
Static condensation and orthonormal moments are therefore two
alternative remedies for the growth of the condition number with
:math:`k`. The function ``LocalElement.dof_values`` interpolates a
function in the moments of the chosen basis.
