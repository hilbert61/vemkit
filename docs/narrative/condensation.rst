Static condensation and diagnostics
===================================

This part of the package reduces the size of the global system by
static condensation and provides the quantities discussed in Sections
7.3 and 7.4 of the book: the number of unknowns, the size and sparsity
of the global matrix, and its condition number. The modules are
``vemkit.condensation`` and ``vemkit.diagnostics``, and the example
script ``examples/dof_and_conditioning.py`` produces the corresponding
tables.

Static condensation
-------------------

For :math:`k\geq 2` the interior moments of an element are coupled only
with the other degrees of freedom of the same element. In the global
numbering they come after the skeleton unknowns, that is, after the
vertex values and the edge nodes. The global matrix therefore has a
two-by-two block structure, in which the block of the interior moments
is block diagonal, with one block of size :math:`k(k-1)/2` per element.
The interior unknowns can be eliminated element by element. Each local
matrix is replaced by its Schur complement on the skeleton unknowns of
the element, and the local load vector is modified accordingly. The
Schur complements are assembled into a global system on the skeleton
unknowns, which is solved with the boundary conditions as before.
Finally, the interior moments of each element are recovered from the
skeleton unknowns of that element by a small local solve.

The local block of the interior moments is invertible. The kernel of
the local stiffness matrix consists of the constant functions, whose
vertex values are not zero, so no nonzero vector supported on the
interior moments lies in the kernel. The construction does not use the
symmetry of the local matrices, and it also applies to the general
problems with advection terms. The Dirichlet and Neumann conditions act
only on the skeleton unknowns, so they are imposed on the condensed
system without changes. Both solvers accept the option ``condense``,
which is off by default. The solution computed with condensation
coincides with the one computed without it up to round-off, and the
tests verify this for degrees two to five, on all the mesh families,
for the Poisson problem and for the general problem with advection and
reaction.

Counts and condition numbers
----------------------------

The conforming space of degree :math:`k` has :math:`n_V` vertex values,
:math:`(k-1)n_F` edge nodes and :math:`n_R\,k(k-1)/2` interior moments,
where :math:`n_V`, :math:`n_F` and :math:`n_R` are the numbers of
vertices, edges and elements. Condensation removes the interior
moments, whose share of the unknowns grows with :math:`k`. On a uniform
mesh of :math:`32\times 32` squares this share is about 24 percent for
:math:`k=2` and about 52 percent for :math:`k=5`. The number of nonzero
entries of the matrix falls even more, by more than 60 percent for
:math:`k=5`, because the interior moments are coupled with all the
other unknowns of their element.

The condition number reported by the package is the ratio of the
largest to the smallest eigenvalue, in absolute value, of the global
matrix after the elimination of the Dirichlet unknowns. When the
matrix is not symmetric, the ratio of the extreme singular values is
used instead. Small matrices are treated with dense linear algebra.
For large matrices the largest value is computed with the Lanczos
method, and the smallest one with the same method applied to the
inverse, through a sparse factorization. The condition number of the
full matrix grows like :math:`h^{-2}`, as for finite elements, but its
size grows quickly with :math:`k` when the moments are taken against
the scaled monomials. On the uniform :math:`32\times 32` mesh it grows
from about :math:`2\cdot 10^2` for :math:`k=1` to about
:math:`3\cdot 10^9` for :math:`k=5`. The condensed matrix keeps the
growth like :math:`h^{-2}`, but its condition number grows much more
slowly with :math:`k`, to about :math:`2\cdot 10^3` for :math:`k=5` on
the same mesh. The ill-conditioning in :math:`k` therefore comes mainly
from the interior moments. The orthonormal moments of the next part of
the package address the same issue at the level of the basis.

The package also computes local indicators on each element: the
condition numbers of the Gram matrix of the scaled monomials and of the
matrix :math:`G`, and the ratio of the largest to the smallest nonzero
eigenvalue of the local stiffness matrix. These indicators show where
the conditioning of the global matrix comes from, for instance from
elements with very short edges or from high degrees.
