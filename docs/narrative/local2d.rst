The local element
=================

The local element gathers everything that the virtual element method
computes on a single polygon: the degrees of freedom, the matrices that
connect them to the polynomials, and the two projections onto the
polynomials of degree :math:`k`. The modules ``vemkit.dofs`` and
``vemkit.local2d`` implement Chapters 3 to 5 of the book with the
conventions of the C++ code from which the book's experiments were
obtained.

The degrees of freedom of the space of degree :math:`k` on a polygon
with :math:`n` vertices are the values at the vertices, the values at
the :math:`k-1` interior Gauss-Lobatto nodes of each edge, and the
moments against the scaled monomials of degree at most :math:`k-2`,
divided by the area of the polygon. The class ``LocalDofs`` numbers
them in this order. The vertex of index :math:`i` is the first vertex
of the edge of index :math:`i`, the nodes of each edge run
counterclockwise as seen from the polygon, and the moments come last.
This is the numbering of the C++ class ``VEM_Region``. The class
``GlobalDofs`` numbers the degrees of freedom of a mesh in the layout
of the C++ solver, which groups the unknowns by kind and by level. The
vertices come first, then the edge nodes of the first level of every
face, then those of the second level, and so on, and finally the
moments grouped by their multi-index. The levels of an edge are counted
in the direction of the face, from its first to its second vertex. A
polygon that traverses the face in the opposite direction reads the
same global nodes in reversed order, so that the two polygons sharing an
edge agree on every node.

The energy projection is computed as in Section 4.2 of the book. By
Green's formula, the integral of the gradient of a scaled monomial
against the gradient of a function of the space splits into a boundary
term and a volume term. On each edge, the boundary term is the integral
of a polynomial of degree :math:`2k-1`, which the Gauss-Lobatto rule
with :math:`k+1` points computes exactly from the values at the nodes,
that is, from the degrees of freedom. The volume term involves the
Laplacian of the scaled monomial, a polynomial of degree :math:`k-2`.
Its expansion in the scaled monomials of degree :math:`k-2` is given
exactly by the Laplacian matrix of the polynomial layer, so the volume
term is the same combination of the moments, multiplied by minus the
area. The C++ code obtained this expansion by solving a small system
with the Gram matrix of the polynomials of degree :math:`k-2`; the two
routes agree in exact arithmetic, and the present one needs no matrix
inverse. The first row of the matrix :math:`B` is replaced by the
condition that fixes the constant: the average of the vertex values for
:math:`k=1` and the mean value on the polygon for :math:`k\geq 2`. For
:math:`k=1` the mean of the trace on the boundary can be chosen
instead, as discussed in Section 4.4 of the book. It changes the
constant of the projection but not its gradient.

With the matrix :math:`D` of the degrees of freedom of the scaled
monomials, the product :math:`G=BD` is the matrix of the projection
problem, and the projection is :math:`G^{-1}B` in the monomial basis and
:math:`DG^{-1}B` in the basis of the degrees of freedom. The enhanced
:math:`L^2` projection follows the construction of Section 4.4. The
moments of a function of the enhanced space against the scaled
monomials of degree at most :math:`k-2` are its degrees of freedom,
while those against the monomials of degree :math:`k-1` and :math:`k`
are, by the definition of the enhanced space, the moments of its energy
projection. These moments form the matrix :math:`C`, and the projection
is :math:`H^{-1}C`, where :math:`H` is the Gram matrix of the scaled
monomials. All matrices are computed once, when they are first needed,
and linear systems are solved rather than inverted.

The tests verify the identity :math:`G=BD` against the matrix of the
integrals of the gradients computed directly on the polygon, which the
book recommends as the first check of an implementation. They verify
that both projections reproduce the polynomials of degree :math:`k`,
that the energy projection satisfies its defining conditions, and that
the enhanced projection has the prescribed moments. These checks run
for :math:`k=1,\dots,5` on every cell of triangular, square, remapped,
Voronoi, nonconvex, hanging-node and dual meshes. The accuracy of the
reproduction degrades with the degree because the Gram matrices of the
scaled monomials become ill-conditioned: the largest deviation from the
identity grows from about :math:`10^{-15}` for :math:`k=1` to about
:math:`3\cdot 10^{-9}` for :math:`k=5` on these meshes. The orthonormal
bases of the polynomial layer will remove this loss in a later step.
The tests also reproduce the example of the unit square with
:math:`k=2` in Section 4.2 of the book, whose energy projection has a
kernel of dimension three spanned by the functions given there, and the
projection of the first basis function for :math:`k=1`. Finally, they
check that the global numbering assigns the same index to every node
seen from the polygons that share it, that it uses every index, and
that it agrees with the formulas of the C++ code.
