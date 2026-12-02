The global Poisson solver
=========================

This part of the package solves the Poisson problem
:math:`-\Delta u = f` in a polygonal domain :math:`\Omega`, with
Dirichlet conditions :math:`u = g_D` on a part :math:`\Gamma_D` of the
boundary and Neumann conditions :math:`\nabla u\cdot n = g_N` on the
rest. It collects the local matrices of the previous parts into a
global linear system, imposes the boundary conditions, solves the
system and measures the error against a known exact solution. The
modules are ``vemkit.problems``, ``vemkit.assembly``, ``vemkit.solve``
and ``vemkit.errors``.

Model problems
--------------

An exact solution is an object that returns its value, its gradient
and its Hessian matrix at an array of points. The source term is the
negative trace of the Hessian, that is, the negative Laplacian. The
Dirichlet datum is the value of the solution and the Neumann datum is
the normal component of its gradient. The catalogue reproduces the
solutions of the C++ code with the same integer flags and the same
parameters, so that a test case of the C++ code can be repeated by
giving the same flag. It contains polynomial solutions, smooth
solutions such as products of sines and the exponential
:math:`e^{x+y}`, the logarithmic solution with a polynomial
perturbation, and solutions with limited regularity at the origin,
among which the harmonic function :math:`r^2(\log r\,\sin 2\theta +
\theta\cos 2\theta)` and the reentrant-corner solution of the L-shaped
domain. The solutions designed for anisotropic diffusion and for
advection are described with the general elliptic problem. A further
function returns a polynomial of degree :math:`k` with random
coefficients, which is the natural datum of the patch test. The
derivatives of every solution are checked against finite differences.

The problem object pairs an exact solution with a selection of the
Dirichlet boundary. The selection is a predicate on the midpoints of
the boundary faces, and the whole boundary is Dirichlet by default.
Every boundary face that is not selected carries a Neumann condition.

Assembly
--------

The global matrix is the sum of the local stiffness matrices, each
scattered through the local-to-global map of the degrees of freedom.
The local matrices are those of the local element, with the
stabilization, the projection in the stabilizing term and the
condition on the constant chosen by the user. The matrix is built in
coordinate format and converted to compressed rows, which sums the
contributions of the elements that share a degree of freedom. The
load vector is assembled in the same way from the local load vectors,
which integrate the source against the :math:`L^2` projection of the
basis functions.

The Neumann term :math:`\int_F g_N v` needs the trace of a virtual
function on a boundary face. This trace is the polynomial of degree
:math:`k` that interpolates the values at the two vertices and at the
:math:`k-1` interior Gauss-Lobatto nodes of the face. The term is
therefore computed with the Lagrange basis on the Gauss-Lobatto nodes
and with a Gauss-Legendre rule on the face. The normal is the unit
normal of the face, which points outward on the boundary.

Boundary conditions and solution
--------------------------------

The Dirichlet conditions are imposed strongly. The nodal degrees of
freedom on the Dirichlet faces, that is the vertices and the edge
nodes of these faces, take the values of :math:`g_D` at the nodes.
These values are moved to the right-hand side, and the system is
reduced to the remaining degrees of freedom. The reduced matrix is
symmetric and positive definite when at least one boundary face is
Dirichlet, and the system is solved by a sparse direct method. A
problem without Dirichlet faces is rejected, since its solution is
defined only up to a constant. The relative residual of the reduced
system is stored with the solution, as the C++ code does.

Errors
------

A virtual element function is not known in closed form inside the
elements. The errors are therefore measured on its polynomial
projections, element by element, with the quadrature rule on the
polygon. In agreement with the conventions of the book, the
:math:`L^2` error compares :math:`u` with the :math:`L^2` projection
:math:`\Pi^0_k u_h`, and the :math:`H^1` seminorm error compares
:math:`\nabla u` with :math:`\nabla\Pi^\nabla_k u_h`. Both
projections are available for both errors. The C++ code uses
:math:`\Pi^0_k` for both. The maximum error is taken at the vertices,
where the degrees of freedom are point values. Each error is reported
in absolute form and divided by the same norm of the exact solution.

The rates of convergence between consecutive meshes are computed
either against the mesh size :math:`h` or against
:math:`N_{\mathrm{dof}}^{-1/2}`. The second choice is preferable on
unstructured meshes, where the largest diameter does not decrease
regularly. A table writer prints the relative errors with their
rates. A second writer produces a text file with the columns of the
file ``err.dat`` of the C++ code, so that the two codes can be
compared line by line. The relative errors of the two files are
directly comparable. The absolute errors of the C++ code carry a
constant factor, the square root of the dimension of the polynomial
space, which originates in its error loop.

The example script ``examples/poisson_convergence.py`` runs a
convergence study on the meshes of a mesh flag of the C++ code, or on
centroidal Voronoi meshes. It can write every mesh in the Durham
format, so that the C++ code can run on exactly the same meshes.

Verification
------------

The tests verify the patch test for :math:`k = 1, \dots, 4` on
triangles, squares, randomly perturbed quadrilaterals, Voronoi cells,
nonconvex octagons, perturbed octagons, meshes with hanging nodes and
dual meshes. The solution is a random polynomial of degree :math:`k`,
the boundary is either fully Dirichlet or mixed, and the errors vanish
up to the round-off of the scaled monomials. The patch test is also
passed with the three stabilizations, with both projections in the
stabilizing term and with both conditions on the constant. Further
tests check that the global matrix is symmetric with the constants in
its kernel, that the Neumann term integrates the traces exactly, and
that the convergence rates are optimal, :math:`k+1` in :math:`L^2` and
:math:`k` in :math:`H^1`, on perturbed quadrilaterals and on Voronoi
meshes.
