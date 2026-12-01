Polynomial spaces
=================

Every computation of the virtual element method reduces to operations
on polynomials defined on a single element. The module
``vemkit.polynomials`` provides the basis in which these polynomials are
written, the exact operations that the method performs on them, and the
orthonormal bases that improve the conditioning of the local problems
at high degree.

The basis is the set of scaled monomials of the book, Chapter 2. On an
element with centre :math:`x_E` and diameter :math:`h_E`, the scaled
monomial of multi-index :math:`\alpha` is the product of the powers of
the scaled coordinates :math:`(x - x_E)/h_E`. When the centre is the
barycentre and the scaling length is the diameter, every scaled
monomial is bounded by one on the element, and the matrices built from
integrals of products of scaled monomials, divided by the area of the
element, depend only on its shape. The class ``ScaledMonomials`` stores
the centre, the scaling length and the maximum degree :math:`k`. The
constructor ``from_region`` takes them from a mesh of the package
``meshmanager``, with the area centroid as centre and the largest
distance between two vertices as diameter, which are the choices of the
C++ code from which the book's experiments were obtained.

The order of the basis is the order of the book. The scaled monomials
are sorted by increasing degree, and within one degree by decreasing
power of the first coordinate. In two dimensions this gives
:math:`1, \xi, \eta, \xi^2, \xi\eta, \eta^2` up to degree two, and the
monomial :math:`\xi^a\eta^b` has index :math:`b + d(d+1)/2` with
:math:`d = a + b`, as in the C++ class ``Poly2D``. In three dimensions
the ties within one degree are broken by the decreasing power of the
second coordinate. The order is hierarchical: the first
:math:`\dim\mathbb{P}_j` functions of the basis of degree :math:`k` form
the basis of degree :math:`j`. As a consequence, a polynomial of degree
:math:`j` is represented in the basis of any degree :math:`k \geq j` by
the same coefficients followed by zeros, and the restriction of the
coefficient vector to its leading block selects the part of degree at
most :math:`j`.

Two kinds of operations are provided. The pointwise operations return
the values, gradients, Hessian matrices and Laplacians of all the
scaled monomials at a set of points, as arrays whose first index runs
over the points. They are the building blocks of every quadrature rule
of the later steps. The exact operations act on coefficient vectors.
Since the derivative of a scaled monomial with respect to
:math:`x_i` is :math:`\alpha_i/h_E` times the scaled monomial of
multi-index :math:`\alpha - e_i`, differentiation maps the coefficients
of a polynomial of degree :math:`k` linearly and exactly onto those of
a polynomial of degree :math:`k-1`. The method ``derivative_matrix``
returns this map and ``laplacian_matrix`` the map onto degree
:math:`k-2` obtained by composing two of them. The construction of the
elliptic projection uses the Laplacian of the scaled monomials of degree
:math:`k` expanded in those of degree :math:`k-2`, which is exactly
this matrix. Finally, ``change_basis`` rewrites a polynomial in the
scaled monomials of another centre and scaling length. It follows from
the binomial expansion of each scaled coordinate, and it will be used
to compare polynomials defined on different elements and on the edges.

The scaled monomials are not orthogonal, and their Gram matrix becomes
ill-conditioned when the degree grows or when the element is
elongated. The function ``orthonormalize`` receives a Gram matrix, for
instance the matrix of the :math:`L^2` inner products of the scaled
monomials divided by the area, and returns the coefficients of a basis
that is orthonormal for that inner product. The default algorithm is
the modified Gram-Schmidt process in the inner product defined by the
matrix, in which every new vector is orthogonalized twice against the
previous ones. The second pass restores the orthogonality that the
first one may lose in floating-point arithmetic. Two alternatives are
offered: the inverse transpose of the Cholesky factor, which gives the
same upper triangular matrix in exact arithmetic, and the scaling of the
eigenvectors of the matrix. The first two preserve the hierarchy, so
the first orthonormal functions still span the polynomials of each
lower degree. The eigenvector route does not, and it loses accuracy
when the Gram matrix is ill-conditioned.

The tests compare the counts with the dimension formula of the book and
the order with the index map of the C++ code. They check the values
and derivatives against direct formulas, the Hessian matrices against
finite differences, the derivative and Laplacian matrices against the
pointwise derivatives, and the change of basis against direct
evaluation. They verify the bound by one on several polygons and the
invariance under translations and dilations. The orthonormalization is
tested with Gram matrices computed exactly, in closed form on a
rectangle and with a collapsed Gauss rule that is exact for the degree
on general polygons. On a rectangle of aspect ratio ten, where the Gram
matrix of degree four has a condition number of about
:math:`4.6\cdot 10^{12}`, the modified Gram-Schmidt process with two
passes reproduces the identity to about :math:`10^{-15}`, while the
eigenvector route reaches only about :math:`10^{-6}`.
