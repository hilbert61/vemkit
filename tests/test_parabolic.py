import numpy as np
import pytest
from meshmanager.generators import quad_mesh, voronoi_mesh

from vemkit.errors import compute_errors
from vemkit.local2d import LocalElement
from vemkit.parabolic import (
    heat_matrices,
    heat_polynomial_problem,
    heat_sine_problem,
    pencil_max_eigenvalue,
    solve_heat,
)
from vemkit.problems import polynomial_solution


def meshes():
    return [voronoi_mesh(20, seed=1, lloyd=5), quad_mesh(4, cmap=1,
                                                         wx=0.1, wy=0.1)]


def test_sine_problem_source():
    pb = heat_sine_problem(decay=1.5)
    x = np.random.default_rng(0).uniform(size=(7, 2))
    t, eps = 0.3, 1e-6
    ut = (pb.exact(t + eps).value(x) - pb.exact(t - eps).value(x)) / (2 * eps)
    assert pb.time_derivative(x, t) == pytest.approx(ut, rel=1e-7)
    assert pb.f(x, t) == pytest.approx(
        (2 * np.pi ** 2 - 1.5) * pb.exact(t).value(x))
    edge = np.array([[0.0, 0.3], [0.4, 1.0]])
    assert pb.g_dirichlet(edge, t) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("mesh", meshes())
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("theta", [1.0, 0.5, 0.0])
def test_patch_linear_in_time(mesh, k, theta):
    pb = heat_polynomial_problem(polynomial_solution(k, seed=3), 1.0, 2.0)
    dt = 1e-4 if theta == 0.0 else 0.1
    for initial in ("elliptic", "interpolant"):
        r = solve_heat(mesh, k, pb, theta=theta, dt=dt, n_steps=5,
                       initial=initial)
        e = compute_errors(r.solution, pb.exact(r.t_final))
        assert e.h1_rel < 1e-11
        assert e.l2_rel < 1e-12


def test_load_operator_matches_element_loads():
    mesh = voronoi_mesh(10, seed=2)
    k = 2
    mats = heat_matrices(mesh, k)
    pb = heat_sine_problem()
    F = mats.load(pb.f, 0.4)  # noqa: N806
    ref = np.zeros_like(F)
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, k)
        ref[mats.gdofs.local_to_global(r)] += el.load(
            lambda x: pb.f(x, 0.4))
    assert F == pytest.approx(ref, rel=1e-12, abs=1e-14)


def _time_errors(theta):
    mesh = voronoi_mesh(12, seed=4, lloyd=3)
    pb = heat_sine_problem()
    mats = heat_matrices(mesh, 2)
    ref = solve_heat(mesh, 2, pb, theta=theta, dt=1 / 8192, n_steps=8192,
                     mats=mats).solution.u
    errs = []
    for n in (32, 64, 128):
        u = solve_heat(mesh, 2, pb, theta=theta, dt=1 / n, n_steps=n,
                       mats=mats).solution.u
        d = u - ref
        errs.append(np.sqrt(d @ (mats.M @ d)))
    return np.log2(np.array(errs[:-1]) / np.array(errs[1:]))


def test_backward_euler_first_order():
    rates = _time_errors(1.0)
    assert rates == pytest.approx(1.0, abs=0.1)


def test_crank_nicolson_second_order():
    rates = _time_errors(0.5)
    assert rates == pytest.approx(2.0, abs=0.1)


@pytest.mark.parametrize("theta", [1.0, 0.75, 0.5])
def test_energy_decay(theta):
    mesh = voronoi_mesh(15, seed=5)
    mats = heat_matrices(mesh, 2)
    # zero data and a rough initial value
    rng = np.random.default_rng(1)
    u0 = np.zeros(mats.gdofs.n_dofs)
    u0[mats.free] = rng.normal(size=len(mats.free))
    energies = _run_free(mats, u0, theta, dt=0.5, n_steps=20)
    assert np.all(np.diff(energies) <= 1e-12 * energies[0])


def _run_free(mats, u0, theta, dt, n_steps):
    """Homogeneous problem from ``u0`` (zero load and boundary data)."""
    import scipy.sparse.linalg as spla
    A = mats.A[mats.free][:, mats.free]  # noqa: N806
    M = mats.M[mats.free][:, mats.free]  # noqa: N806
    lu = spla.splu((M + theta * dt * A).tocsc())
    rhs = (M - (1 - theta) * dt * A).tocsr()
    u = u0[mats.free]
    out = [np.sqrt(u @ (M @ u))]
    for _ in range(n_steps):
        u = lu.solve(rhs @ u)
        out.append(np.sqrt(u @ (M @ u)))
    return np.array(out)


def test_explicit_euler_stability_limit():
    mesh = voronoi_mesh(12, seed=6, lloyd=3)
    mats = heat_matrices(mesh, 1)
    lam = pencil_max_eigenvalue(mats.A, mats.M, mats.free)
    u0 = np.zeros(mats.gdofs.n_dofs)
    u0[mats.free] = np.random.default_rng(2).normal(size=len(mats.free))
    stable = _run_free(mats, u0, 0.0, dt=0.95 * 2 / lam, n_steps=300)
    unstable = _run_free(mats, u0, 0.0, dt=1.05 * 2 / lam, n_steps=300)
    assert stable[-1] <= stable[0]
    assert unstable[-1] > 1e6 * unstable[0]


def test_pencil_eigenvalue_dense_and_sparse_agree():
    from scipy.linalg import eigh
    mesh = voronoi_mesh(60, seed=7, lloyd=3)
    mats = heat_matrices(mesh, 2)
    f = mats.free
    assert len(f) > 200
    lam = pencil_max_eigenvalue(mats.A, mats.M, f)
    ref = eigh(mats.A[f][:, f].toarray(), mats.M[f][:, f].toarray(),
               eigvals_only=True)[-1]
    assert lam == pytest.approx(ref, rel=1e-8)


def test_pencil_eigenvalue_singular_mass_is_inf():
    import scipy.sparse as sp
    n = 300
    d = np.linspace(1.0, 2.0, n)
    A = sp.diags(d).tocsr()  # noqa: N806
    m = np.ones(n)
    m[:5] = 0.0
    assert pencil_max_eigenvalue(A, sp.diags(m).tocsr()) == float("inf")
    assert pencil_max_eigenvalue(A, sp.diags(d).tocsr()) == pytest.approx(
        1.0)


def test_pencil_eigenvalue_scales_like_inverse_h2():
    scaled = []
    for n in (32, 64):
        mats = heat_matrices(quad_mesh(n), 1)
        scaled.append(pencil_max_eigenvalue(mats.A, mats.M, mats.free)
                      / n ** 2)
    assert scaled[1] == pytest.approx(scaled[0], rel=0.03)


def test_unstabilized_local_mass_rank():
    mesh = voronoi_mesh(10, seed=8)
    for k in (1, 2, 3):
        for r in range(mesh.n_region()):
            el = LocalElement(mesh, r, k)
            dim_pk = (k + 1) * (k + 2) // 2
            rank0 = np.linalg.matrix_rank(el.mass(0.0), tol=1e-10 * np.abs(
                el.mass(1.0)).max())
            assert rank0 == min(dim_pk, el.n_dofs)
            assert np.linalg.eigvalsh(el.mass(1.0)).min() > 0


def test_space_convergence_rates():
    pb = heat_sine_problem()
    for k in (1, 2):
        errs, ns = [], []
        for n in (8, 16, 32):
            mesh = voronoi_mesh(n * n, seed=1, lloyd=10)
            nt = 256
            r = solve_heat(mesh, k, pb, theta=0.5, dt=1 / nt, n_steps=nt)
            e = compute_errors(r.solution, pb.exact(1.0))
            errs.append((e.h1_abs, e.l2_abs))
            ns.append(r.info["n_dofs"])
        errs, ns = np.array(errs), np.array(ns)
        rate = -2 * np.log(errs[-1] / errs[-2]) / np.log(ns[-1] / ns[-2])
        assert rate[0] == pytest.approx(k, abs=0.2)
        assert rate[1] == pytest.approx(k + 1, abs=0.3)


def test_argument_checks():
    mesh = quad_mesh(2)
    pb = heat_sine_problem()
    with pytest.raises(ValueError):
        solve_heat(mesh, 1, pb, theta=1.5, dt=0.1, n_steps=1)
    with pytest.raises(ValueError):
        solve_heat(mesh, 1, pb, dt=0.0, n_steps=1)
    with pytest.raises(ValueError):
        solve_heat(mesh, 1, pb, dt=0.1, n_steps=1, initial="zero")
    mats = heat_matrices(mesh, 1)
    with pytest.raises(ValueError):
        solve_heat(mesh, 1, pb, dt=0.1, n_steps=1, mats=mats, tau=2.0)
