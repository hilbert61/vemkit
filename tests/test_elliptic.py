import numpy as np
import pytest
from meshmanager.dual import dual_mesh
from meshmanager.generators import (
    builtin_mesh,
    nonconvex_octo_mesh,
    quad_mesh,
    tria_mesh,
    voronoi_mesh,
)
from meshmanager.refine import refine_by_quads

from vemkit.coefficients import (
    constant_scalar,
    constant_tensor,
    constant_vector,
    identity_tensor,
    permeability,
    reaction,
    velocity,
)
from vemkit.elliptic import (
    advection_matrix,
    assemble_elliptic,
    diffusion_matrix,
    gradient_projection,
    reaction_matrix,
    solve_elliptic,
    weighted_gram,
)
from vemkit.errors import compute_errors, convergence_rates
from vemkit.local2d import LocalElement
from vemkit.problems import (
    EllipticProblem,
    PoissonProblem,
    polynomial_solution,
    solution,
)
from vemkit.solve import solve_poisson

MESHES = {
    "triangles": lambda: tria_mesh(2, topology=2),
    "quads": lambda: quad_mesh(3),
    "remapped": lambda: quad_mesh(3, cmap=1, wx=0.1, wy=0.1),
    "voronoi": lambda: voronoi_mesh(12, seed=1, lloyd=2),
    "octagons": lambda: nonconvex_octo_mesh(2),
    "hanging": lambda: refine_by_quads(quad_mesh(2), [0])[0],
    "dual": lambda: dual_mesh(tria_mesh(2)),
    "random-octagons": lambda: builtin_mesh(811, 8, wx=0.1, wy=0.1),
}
TOL = {1: 1e-12, 2: 1e-11, 3: 1e-10, 4: 1e-8}
K_CONST = constant_tensor([[2.0, 0.5], [0.5, 1.0]])
B_CONST = constant_vector([1.0, -2.0])
C_CONST = constant_scalar(3.0)


def left_side(x):
    return x[:, 0] < 1e-12


# ---------------------------------------------------------------------------
# local matrices
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", range(1, 6))
def test_gradient_projection_is_exact_on_polynomials(k):
    mesh = voronoi_mesh(10, seed=4)
    tol = {1: 1e-13, 2: 1e-12, 3: 1e-11, 4: 1e-9, 5: 1e-7}[k]
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, k)
        p = gradient_projection(el)
        assert p.shape == (2, (k + 1) * k // 2, el.n_dofs)
        for s in range(2):
            d = el.basis.derivative_matrix(s)
            assert abs(p[s] @ el.D - d).max() < tol * (1 + abs(d).max())


@pytest.mark.parametrize("k", [1, 2, 3])
def test_gradient_projection_k_minus_1_moments(k):
    # int_E Pi0 grad v . q = int_E grad v . q for q in [P_{k-1}]^2:
    # check on v = Pi-nabla of a random dof vector (a polynomial)
    mesh = quad_mesh(3, cmap=1, wx=0.1, wy=0.1)
    el = LocalElement(mesh, 4, k)
    v = np.random.default_rng(0).normal(size=el.n_dofs)
    c = el.pi_nabla_star @ v
    p = gradient_projection(el)
    for s in range(2):
        assert np.allclose(p[s] @ (el.D @ c),
                           el.basis.derivative_matrix(s) @ c)


def test_weighted_gram():
    mesh = quad_mesh(2)
    el = LocalElement(mesh, 0, 2)
    g = weighted_gram(el, lambda x: np.ones(len(x)), 2, 2)
    assert np.allclose(g, el.H)
    gt = weighted_gram(el, identity_tensor().value, 1, 1)
    assert gt.shape == (2, 2, 3, 3)
    assert np.allclose(gt[0, 0], el.H[:3, :3])
    assert np.allclose(gt[0, 1], 0.0)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_diffusion_matrix_properties(k):
    mesh = voronoi_mesh(10, seed=4)
    el = LocalElement(mesh, 2, k)
    a = diffusion_matrix(el, permeability(2))
    assert np.allclose(a, a.T)
    assert np.all(np.linalg.eigvalsh(a)[1:] > 0)
    # the constants are in the kernel
    assert abs(a @ el.D[:, 0]).max() < 1e-12 * abs(a).max()
    with pytest.raises(ValueError):
        diffusion_matrix(el, K_CONST, stab_scaling="max")


def test_identity_tensor_k1_matches_poisson_stiffness():
    mesh = voronoi_mesh(10, seed=4)
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, 1)
        for projector in ("nabla", "zero"):
            assert np.allclose(diffusion_matrix(el, identity_tensor(),
                                                projector=projector),
                               el.stiffness(projector=projector))


def test_stabilization_scaling():
    mesh = quad_mesh(2)
    el = LocalElement(mesh, 0, 2)
    k3 = constant_tensor(3.0 * np.eye(2))
    a1 = diffusion_matrix(el, identity_tensor())
    a3 = diffusion_matrix(el, k3)
    assert np.allclose(a3, 3.0 * a1)              # trace scaling
    a3n = diffusion_matrix(el, k3, stab_scaling="none")
    assert np.allclose(a3n - a3, (1 - 3.0) * (a1 - diffusion_matrix(
        el, identity_tensor(), tau=0.0)))


@pytest.mark.parametrize("form", ["ext", "int"])
def test_advection_and_reaction_on_polynomials(form):
    mesh = voronoi_mesh(10, seed=4)
    k = 3
    el = LocalElement(mesh, 1, k)
    u = np.random.default_rng(1).normal(size=el.n_poly)
    dofs_u = el.D @ u
    # int_E (b . grad u) Pi0 v and int_E c u Pi0 v for polynomial u
    gu = np.stack([el.basis.derivative_matrix(s) @ u for s in range(2)])
    w = weighted_gram(el, B_CONST.value, k, k - 1)
    ref = el.pi_zero_star.T @ np.einsum("sag,sg->a", w, gu)
    assert np.allclose(advection_matrix(el, B_CONST, form) @ dofs_u, ref)
    ref = 3.0 * el.pi_zero_star.T @ el.H @ u
    assert np.allclose(reaction_matrix(el, C_CONST) @ dofs_u, ref)
    assert np.allclose(reaction_matrix(el, C_CONST, stabilize=True)
                       @ dofs_u, ref)
    with pytest.raises(ValueError):
        advection_matrix(el, B_CONST, "upwind")


# ---------------------------------------------------------------------------
# patch test
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("name", sorted(MESHES))
def test_patch_test_constant_coefficients(k, name):
    mesh = MESHES[name]()
    u = polynomial_solution(k, seed=k)
    pb = EllipticProblem(u, K_CONST, B_CONST, C_CONST, dirichlet=left_side)
    sol = solve_elliptic(mesh, k, pb)
    err = compute_errors(sol, u)
    assert max(err.l2_rel, err.h1_rel, err.li_rel) < TOL[k]


@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("form", ["ext", "int"])
@pytest.mark.parametrize("projector", ["nabla", "zero"])
def test_patch_test_options(k, form, projector):
    mesh = voronoi_mesh(12, seed=2)
    u = polynomial_solution(k, seed=5)
    pb = EllipticProblem(u, permeability(1, 3.0, 1.0, alpha=40.0),
                         B_CONST, C_CONST)
    sol = solve_elliptic(mesh, k, pb, advection_form=form,
                         projector=projector, stab_scaling="none",
                         reaction_stab=True, stab="diagonal")
    err = compute_errors(sol, u)
    assert max(err.l2_rel, err.h1_rel) < TOL[k]
    assert sol.options["advection_form"] == form


def test_identity_tensor_k1_matches_solve_poisson():
    mesh = voronoi_mesh(30, seed=3)
    u = solution(3)
    a = solve_poisson(mesh, 1, PoissonProblem(u))
    b = solve_elliptic(mesh, 1, EllipticProblem(u))
    assert np.allclose(a.u, b.u)


def test_nonsymmetric_matrix_with_advection():
    mesh = quad_mesh(3)
    pb = EllipticProblem(solution(31), advection=velocity(2, 1.0, 1.0))
    K, _, _ = assemble_elliptic(mesh, 2, pb)  # noqa: N806
    assert abs(K - K.T).max() > 1e-3
    pb = EllipticProblem(solution(31), diffusion=permeability(4))
    K, _, _ = assemble_elliptic(mesh, 2, pb)  # noqa: N806
    assert abs(K - K.T).max() < 1e-12 * abs(K).max()


# ---------------------------------------------------------------------------
# convergence
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3])
def test_optimal_rates_variable_coefficients(k):
    u = solution(3)
    pb = EllipticProblem(u, permeability(2), velocity(3, 1.0, 1.0),
                         reaction(3), dirichlet=left_side)
    recs = [compute_errors(
        solve_elliptic(quad_mesh(n, cmap=1, wx=0.1, wy=0.1), k, pb), u)
            for n in (4, 8, 16)]
    assert abs(convergence_rates(recs, "l2_rel")[-1] - (k + 1)) < 0.2
    assert abs(convergence_rates(recs, "h1_rel")[-1] - k) < 0.2


@pytest.mark.parametrize("flag,tensor", [
    (4, permeability(0, kxx=1.0, kyy=0.1)),
    (5, permeability(0, kxx=1.0, kyy=0.1)),
])
@pytest.mark.parametrize("k", [1, 2])
def test_optimal_rates_anisotropic(flag, tensor, k):
    u = solution(flag, kxx=1.0, kyy=0.1)
    pb = EllipticProblem(u, tensor)
    recs = [compute_errors(
        solve_elliptic(voronoi_mesh(n, seed=4, lloyd=20), k, pb), u)
            for n in (64, 256, 1024)]
    rd0 = convergence_rates(recs, "l2_rel", against="dofs")
    rd1 = convergence_rates(recs, "h1_rel", against="dofs")
    assert abs(rd0[-1] - (k + 1)) < 0.3
    assert abs(rd1[-1] - k) < 0.3
