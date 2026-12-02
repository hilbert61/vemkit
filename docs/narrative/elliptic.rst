General elliptic problems
=========================

This part of the package extends the solver of the Poisson problem to
the general second-order equation
:math:`-\mathrm{div}(K\nabla u)+b\cdot\nabla u+c\,u=f`, with a
symmetric and positive definite diffusion tensor :math:`K`, an
advection field :math:`b` and a reaction coefficient :math:`c`, all of
them possibly variable in space. The discretization follows Section 4.6
of the book and the gradient-projection version of the C++ code. The
modules are ``vemkit.coefficients`` and ``vemkit.elliptic``, and the
problem object ``EllipticProblem`` of ``vemkit.problems``.

Coefficients and model problems
-------------------------------

A diffusion tensor is an object that returns the matrix :math:`K(x)`
and the divergence of its columns at an array of points. The
divergence is needed only to build the source term of a manufactured
solution, since
:math:`\mathrm{div}(K\nabla u)=K:\nabla^2u+(\mathrm{div}K)\cdot\nabla u`.
The catalogue contains the tensors of the C++ code with the same
integer flags: constant tensors, a constant tensor with rotated
principal axes, the variable tensors of Brezzi, Lipnikov and Simoncini,
an isotropic tensor with exponential growth, and a few variable tensors
used for debugging. The rotation angle is given in degrees, and the
tensor is :math:`R(\alpha)\,\mathrm{diag}(k_{xx},k_{yy})\,R(\alpha)^T`,
where :math:`R(\alpha)` rotates counterclockwise by :math:`\alpha`. The
tensor of two zones with different constant values is not included.
The advection and reaction fields are those of the problems of the C++
code: constant fields, a linear velocity, and a quadratic velocity with
a cubic reaction coefficient.

Since the source term involves the second derivatives of the exact
solution, every solution of the catalogue now returns its full Hessian
matrix. The catalogue is completed with the solutions of the C++ code
designed for these problems. Two of them, due to Babuska, are harmonic
for a diagonal tensor and decay exponentially in one direction, at a
rate set by the anisotropy ratio. A third one has two boundary layers
and is designed for the advection-diffusion problem with velocity
:math:`(2,3)`. The problem object computes the source term from the
Hessian, the tensor, its divergence and the lower-order coefficients,
and it uses the conormal flux :math:`K\nabla u\cdot n` as Neumann
datum.

Projection of the gradient
--------------------------

The energy projection does not lead to a consistent discretization of
the diffusion term when :math:`K` varies, because :math:`K\nabla q` is
in general not the gradient of a polynomial of degree :math:`k` when
:math:`q` is. The diffusion term is therefore built with the
:math:`L^2` projection of the gradient onto the vector polynomials of
degree :math:`k-1`. For a vector polynomial :math:`p` of degree
:math:`k-1`, Green's formula gives the integral of
:math:`\nabla v\cdot p` as the boundary integral of
:math:`v\,p\cdot n` minus the integral of :math:`v\,\mathrm{div}\,p`.
The boundary integral involves a polynomial of degree :math:`2k-1` on
each edge, which the Gauss-Lobatto rule with :math:`k+1` points
integrates exactly from the nodal degrees of freedom. The divergence
of :math:`p` has degree :math:`k-2`, so the volume integral is a
combination of the interior moments. The projection is therefore
computable in the original space as well as in the enhanced one. In
the code, the two components of the projection are stored as matrices
that map the degrees of freedom to the coefficients of a polynomial of
degree :math:`k-1` in the scaled monomials. The tests verify that the
projection reproduces the derivatives of every polynomial of degree
:math:`k`.

Local forms
-----------

The diffusion matrix combines the projected gradients with the Gram
matrices of the monomials of degree :math:`k-1` weighted by the
entries of :math:`K`, which are computed with the quadrature rule on
the polygon. The stabilizing term is the one of the Poisson problem,
multiplied by a factor :math:`\nu_E` that makes it scale with the
diffusion. By default, :math:`\nu_E` is the mean eigenvalue of
:math:`K` on the element, that is, half the mean value of the trace,
which equals one for the identity. A second option sets
:math:`\nu_E=1`, as in the C++ code. For :math:`K=I` and :math:`k=1`
the projected gradient coincides with the gradient of the energy
projection, and the diffusion matrix coincides with the stiffness
matrix of the Poisson problem. For :math:`k\geq 2` the two consistency
terms differ, although both are exact on the polynomials of degree
:math:`k`.

The advection term multiplies the advection field by the projected
gradient of the trial function and integrates the product against the
:math:`L^2` projection of degree :math:`k` of the test function. This
is the form now used in general implementations. The variant of the
first papers, which uses the gradient of the :math:`L^2` projection of
degree :math:`k` of the trial function, is available as an option. The
reaction term integrates the coefficient against the :math:`L^2`
projections of degree :math:`k` of both functions. An optional
stabilizing term, scaled by the mean value of the coefficient and by
the area of the element, may be added to the reaction term, although
the stabilization of the diffusion term already controls the energy
norm. The load term is the one of the Poisson problem. The global
matrix is assembled as before. It is not symmetric when an advection
term is present, and the reduced system is then solved by a sparse
LU factorization.

Verification
------------

The patch test is passed for :math:`k=1,\dots,4` on all the mesh
families, with a constant full tensor, a constant advection field and a
constant reaction coefficient. Here the three forms are exact on the
polynomials of degree :math:`k`, and the discrete solution reproduces
a random polynomial of degree :math:`k` up to round-off. The patch test
is also passed with both advection forms, both projections in the
stabilizing term, both scalings and the reaction stabilization. With
variable coefficients the forms are no longer exact, and the tests
check the optimal rates of convergence instead. They use the tensor of
Brezzi, Lipnikov and Simoncini with the quadratic velocity and the
cubic reaction coefficient, and the solutions of Babuska with an
anisotropy ratio of ten.

The example script ``examples/elliptic_convergence.py`` runs a
convergence study with the flags of the C++ code for the solution, the
tensor and the problem. With the stabilization on :math:`I-\Pi^0`, the
scaling :math:`\nu_E=1` and the :math:`H^1` error computed with the
:math:`L^2` projection, it uses the choices of the gradient-projection
C++ code for pure diffusion problems.
