The residual estimator and the adaptive loop
============================================

This part of the package estimates the error of the conforming virtual
element solution of the Poisson problem and uses the estimate to
refine the mesh adaptively, following Sections 14.2 and 14.6 of the
book. The module is ``vemkit.estimators``. It works on the solutions
returned by ``solve_poisson`` and on the meshes of ``meshmanager``, and
it uses the refinement routines of ``meshmanager.refine``.

The discrete solution is known inside an element only through its
energy projection, which is a polynomial of degree :math:`k`. The
estimator measures how far this polynomial is from satisfying the
equation. On each element it adds three contributions. The first is
the element residual :math:`f + \Delta \Pi^\nabla_k u_h`, measured in
the :math:`L^2` norm and multiplied by the diameter of the element.
The second collects the jumps of the normal derivative of the
projection across the interior edges, measured in :math:`L^2` on each
edge and weighted by the diameter of the element; each jump is shared
equally by the two elements of the edge. On a Neumann edge, the jump is
replaced by the difference between the Neumann datum and the normal
derivative of the projection, which is assigned entirely to the
element. Dirichlet edges contribute nothing. The third contribution is
the stabilization of the discrete form evaluated on the nonpolynomial
part :math:`(I - \Pi^\nabla_k) u_h`. It is computed with the same
stabilization, projector and parameter as the solver, which the
estimator reads from the options stored in the discrete solution.
This term is computed from the vector of the nonpolynomial part, so
that its round-off is quadratic in the round-off of that vector.

The residual is integrated with the element rule of degree
:math:`2k + 4`, as the load term of the solver. The jumps are
polynomials of degree :math:`k - 1` on each edge, and the
Gauss--Legendre rule with :math:`k + 1` points integrates their squares
exactly. The three contributions are returned separately, so that the
weight of the stabilization in the estimator, which is the subject of
Section 14.3 of the book, can be monitored along an adaptive
computation.

The marking step uses the criterion of Dorfler. The elements are
sorted by decreasing contribution, and the smallest initial set whose
contributions add up to a fraction :math:`\theta` of the squared
estimator is marked. The refinement step calls
``refine_polygonal`` of ``meshmanager``, which splits a marked polygon
into the polygons that join its centroid to the midpoints of its
edges. The routine keeps a refinement level for every region and every
vertex, and the loop passes these levels from one iteration to the
next, so that a hanging node left by an earlier refinement is reused
when its neighbour is refined. As a result, the number of hanging
nodes on a side of an element remains small, which the analysis of
Section 14.3 of the book requires. The loop records, at every step,
the largest number of consecutive collinear vertices on a side of an
element, which is the number of hanging nodes on that side.

The function ``adaptive_solve`` runs the loop until the number of
unknowns reaches a prescribed value or a prescribed number of solves
has been performed. When the exact solution is given, every step also
records the error of :math:`\Pi^\nabla_k u_h` in the energy seminorm
and the effectivity index, the ratio of the estimator to this error.
The module ``vemkit.problems`` provides the singular solution
:math:`r^{2/3}\sin(2\theta/3)` of the L-shaped domain built by
``lshaped_domain_mesh``, whose excluded quadrant is
:math:`[0,1]\times[-1,0]`; the solution of flag 9 of the catalogue
corresponds to the other orientation of the domain and cannot be used
with that mesh.

The tests check that the three contributions vanish to round-off when
the exact solution is a polynomial of degree :math:`k`, with Dirichlet
and with mixed boundary conditions, that the stabilization
contribution scales with the parameter of the form, and that the
effectivity index stays between fixed bounds on uniformly refined
meshes for a smooth solution. They check the marking on small
examples, the count of hanging nodes after one and two local
refinements, and the singular solution against the geometry of the
mesh. A short adaptive run on the L-shaped domain with :math:`k = 1`
reaches a rate close to :math:`N^{-1/2}` in the number of unknowns,
where uniform refinement gives about :math:`N^{-1/3}`, with an
effectivity index between one and five.
