Quadrature
==========

The local matrices of the virtual element method are built from
integrals of polynomials over the elements and their edges, and from
integrals of the data, such as the source term, against polynomials.
The module ``vemkit.quadrature`` provides the rules for both kinds of
integrals. Every rule is returned as an array of points and an array of
weights, so that an integral is the scalar product of the weights with
the values of the integrand at the points.

On a segment, two families of rules are used. The Gauss-Legendre rule
with :math:`n` points integrates exactly the polynomials of degree
:math:`2n-1` and serves for edge integrals of smooth functions. The
Gauss-Lobatto rule with :math:`n` points contains the two end points
and integrates exactly the polynomials of degree :math:`2n-3`. Its
:math:`k-1` interior points are the edge nodes of the virtual element
space of degree :math:`k`, and its weights give the boundary term of the
elliptic projection. Both rules are computed for any number of points,
on the interval :math:`[0,1]`, and are then mapped onto an edge, with
the weights multiplied by the length of the edge. The C++ code stored
the Gauss-Lobatto rules for :math:`k \le 5` as closed formulas; the
computed rules agree with them to the last digit.

On a triangle, the package uses the collapsed product rule. The
triangle is the image of the unit square under a map that collapses
one side to a vertex, and the Jacobian of this map is absorbed in a
Gauss-Jacobi rule in the collapsed direction. With
:math:`\lfloor p/2\rfloor + 1` points in each direction the rule
integrates exactly the polynomials of degree :math:`p`, all its
weights are positive and all its points lie inside the triangle. The
rule is available for any degree, which removes the need for tables of
precomputed rules. Tables with fewer points, such as the rules of
Wandzura and Xiao used by the C++ code, may be added later as options.

On a polygon, the rule of the C++ code is kept. The polygon is split
into the triangles that join its centroid to each edge, and the
triangle rule is used on each of them. The construction requires the
polygon to be star-shaped with respect to the centroid, which holds for
convex polygons and for most of the nonconvex cells of practical
meshes. When the condition fails, ``polygon_rule`` raises an error
rather than returning negative weights. The function ``region_rule``,
which computes the integrals of the source term and of the error, then
falls back to a triangulation of the polygon by ear clipping. The
resulting rule is again exact for polynomials of the prescribed degree
and has positive weights. The fallback is needed, for example, by the
meshes of nonconvex octagons with a random perturbation of the
vertices, where most cells of the finer meshes are not star-shaped with
respect to their centroid.

Integrals of polynomials over a polygon do not need any
sub-triangulation. A scaled monomial of degree :math:`d` is a
homogeneous function of degree :math:`d` of :math:`x-x_E`, so Euler's
theorem gives :math:`\mathrm{div}((x-x_E)\,m_\alpha) =
(2+|\alpha|)\,m_\alpha`. The divergence theorem then turns the integral
over the polygon into a sum of edge integrals, each multiplied by the
constant value of :math:`(x-x_E)\cdot n` on the edge. The function
``monomial_integrals`` evaluates these edge integrals with a
Gauss-Legendre rule of sufficient degree. The result is exact for every
simple polygon, convex or not, and for every choice of the centre.
Since the product of two scaled monomials is again a scaled monomial,
the Gram matrix :math:`H` of the :math:`L^2` inner products and the
matrix of the inner products of the gradients follow directly from the
integrals of the scaled monomials up to degree :math:`2k`. These are
the matrices :math:`H` and :math:`G` of the local construction.

The tests check the degree of exactness of every rule, and that the
segment rules are not exact at the next degree. They compare the
Gauss-Lobatto rules with the formulas of the C++ code. They compare the
boundary formula with the sub-triangle rule on several polygons and on
all the cells of Voronoi meshes, remapped quadrilateral meshes,
triangular meshes and meshes of nonconvex octagons, including perturbed
octagons that require the ear-clipping fallback. Finally, the Gram matrices are compared with
the matrices obtained by quadrature and, on the unit square, with their
closed form.
