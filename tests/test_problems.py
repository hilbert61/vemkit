import numpy as np
import pytest

from vemkit.problems import (
    FLAGS,
    PoissonProblem,
    polynomial_solution,
    solution,
)

RNG = np.random.default_rng(5)
# points away from the origin and from the branch cuts
POINTS = 0.1 + 0.8 * RNG.random((20, 2))


def fd_gradient(func, x, h=1e-6):
    out = np.empty_like(x)
    for i in range(2):
        e = np.zeros(2)
        e[i] = h
        out[:, i] = (func(x + e) - func(x - e)) / (2 * h)
    return out


def fd_laplacian(grad, x, h=1e-6):
    out = np.zeros(len(x))
    for i in range(2):
        e = np.zeros(2)
        e[i] = h
        out += (grad(x + e)[:, i] - grad(x - e)[:, i]) / (2 * h)
    return out


def fd_hessian(grad, x, h=1e-6):
    out = np.empty((len(x), 2, 2))
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        out[:, :, j] = (grad(x + e) - grad(x - e)) / (2 * h)
    return out


@pytest.mark.parametrize("flag", sorted(FLAGS))
def test_derivatives_match_finite_differences(flag):
    u = solution(flag, a=0.7, b=-1.3, c=0.4, m=3, kxx=1.0, kyy=0.25)
    if flag == 11:
        u = solution(flag, a=0.7, b=2, c=3)
    g = u.gradient(POINTS)
    assert g.shape == (len(POINTS), 2)
    scale = 1 + np.abs(g).max()
    assert np.allclose(g, fd_gradient(u.value, POINTS),
                       atol=1e-6 * scale)
    lap = u.laplacian(POINTS)
    assert lap.shape == (len(POINTS),)
    ref = fd_laplacian(u.gradient, POINTS)
    assert np.allclose(lap, ref, atol=1e-5 * (1 + np.abs(ref).max()))
    assert u.flag == flag
    assert np.allclose(u.source(POINTS), -lap)
    hess = u.hessian(POINTS)
    assert hess.shape == (len(POINTS), 2, 2)
    assert np.allclose(hess, hess.transpose(0, 2, 1))
    ref = fd_hessian(u.gradient, POINTS)
    assert np.allclose(hess, ref, atol=1e-5 * (1 + np.abs(ref).max()))


def test_known_values():
    x = np.array([[0.25, 0.25], [0.5, 0.75]])
    assert np.allclose(solution(3).value(x), [1.0, 0.0], atol=1e-15)
    assert np.allclose(solution(31).value(x), np.exp(x.sum(axis=1)))
    assert np.allclose(solution(2).value(x), [0.5625, 0.75])
    assert np.allclose(solution(1, a=2, b=3, c=1).value(x),
                       2 * x[:, 0] ** 2 + 3 * x[:, 1] ** 2 + 1)


@pytest.mark.parametrize("flag", [8, 9])
def test_harmonic_solutions(flag):
    u = solution(flag)
    assert np.allclose(u.laplacian(POINTS), 0.0, atol=1e-12)
    assert np.allclose(fd_laplacian(u.gradient, POINTS), 0.0, atol=1e-5)


def test_sum_of_solutions():
    u, v = solution(3), solution(31)
    w = u + v
    assert np.allclose(w.value(POINTS), u.value(POINTS) + v.value(POINTS))
    assert np.allclose(w.laplacian(POINTS),
                       u.laplacian(POINTS) + v.laplacian(POINTS))


def test_unknown_flag():
    with pytest.raises(ValueError):
        solution(12)
    with pytest.raises(ValueError):
        solution(4, kxx=-1.0)
    with pytest.raises(ValueError):
        solution(10, m=0)


@pytest.mark.parametrize("k", range(1, 6))
def test_polynomial_solution(k):
    u = polynomial_solution(k, seed=k)
    assert np.allclose(u.gradient(POINTS), fd_gradient(u.value, POINTS),
                       atol=1e-6)
    assert np.allclose(u.laplacian(POINTS),
                       fd_laplacian(u.gradient, POINTS), atol=1e-5)
    if k == 1:
        assert np.allclose(u.laplacian(POINTS), 0.0)


def test_problem_boundary_selection():
    from meshmanager.generators import quad_mesh
    mesh = quad_mesh(4)
    pb = PoissonProblem(solution(31), dirichlet=lambda x: x[:, 0] < 1e-12)
    d, n = pb.dirichlet_faces(mesh), pb.neumann_faces(mesh)
    assert len(d) == 4 and len(n) == 12
    assert np.allclose(mesh.face_mid_array[d][:, 0], 0.0)
    assert len(np.intersect1d(d, n)) == 0
    full = PoissonProblem(solution(31))
    assert len(full.dirichlet_faces(mesh)) == 16
    assert len(full.neumann_faces(mesh)) == 0
    x = np.array([[0.0, 0.5]])
    assert np.allclose(pb.g_neumann(x, [-1.0, 0.0]),
                       -np.exp(0.5))
    assert np.allclose(pb.f(x), -2 * np.exp(0.5))


@pytest.mark.parametrize("flag", [4, 5])
def test_anisotropic_solutions_are_k_harmonic(flag):
    kxx, kyy = 1.0, 1e-2
    u = solution(flag, kxx=kxx, kyy=kyy)
    h = u.hessian(POINTS)
    scale = np.abs(h).max()
    assert np.allclose(kxx * h[:, 0, 0] + kyy * h[:, 1, 1], 0.0,
                       atol=1e-12 * scale)


def test_two_layer_solution_vanishes_on_the_outflow_boundary():
    u = solution(7, kxx=0.1, kyy=0.1)
    s = np.linspace(0, 1, 7)
    right = np.column_stack((np.ones_like(s), s))
    top = np.column_stack((s, np.ones_like(s)))
    assert np.allclose(u.value(right), 0.0)
    assert np.allclose(u.value(top), 0.0)


def test_elliptic_problem_source_and_flux():
    from vemkit.coefficients import permeability, reaction, velocity
    from vemkit.problems import EllipticProblem
    u = solution(32)
    tensor = permeability(64)
    pb = EllipticProblem(u, tensor, velocity(3, 0.5, -1.0), reaction(3))

    def flux(x):
        return np.einsum("nij,nj->ni", tensor.value(x), u.gradient(x))

    x = POINTS
    div = fd_laplacian(flux, x)                 # div(K grad u)
    b = velocity(3, 0.5, -1.0).value(x)
    ref = -div + (b * u.gradient(x)).sum(axis=1) \
        + reaction(3).value(x) * u.value(x)
    assert np.allclose(pb.f(x), ref, atol=1e-5 * np.abs(ref).max())
    n = np.array([0.6, 0.8])
    assert np.allclose(pb.g_neumann(x, n), flux(x) @ n)
    # identity tensor: same data as the Poisson problem
    pp, pe = PoissonProblem(u), EllipticProblem(u)
    assert np.allclose(pp.f(x), pe.f(x))
    assert np.allclose(pp.g_neumann(x, n), pe.g_neumann(x, n))
