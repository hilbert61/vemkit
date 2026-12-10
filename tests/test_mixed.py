"""Tests of ``vemkit.mixed`` (book, Chapter 15, Sections 15.2-15.3)."""

import numpy as np
import pytest
from meshmanager.dual import dual_mesh
from meshmanager.generators import (
    nonconvex_octo_mesh,
    quad_mesh,
    tria_mesh,
    voronoi_mesh,
)

from vemkit.mixed import (
    MixedLocalElement,
    PolynomialPressure,
    SinePressure,
    compute_mixed_errors,
    mixed_dimension,
    mixed_global_map,
    solve_mixed,
    write_mixed_csv,
)
from vemkit.polynomials import n_poly

RNG = np.random.default_rng(15)
K = np.array([[2.0, 0.3], [0.3, 1.0]])

MESHES = {
    "triangles": lambda: tria_mesh(2, topology=2),
    "quads": lambda: quad_mesh(2),
    "remapped": lambda: quad_mesh(3, cmap=1, wx=0.1, wy=0.1),
    "voronoi": lambda: voronoi_mesh(8, seed=1, lloyd=2),
    "octagons": lambda: nonconvex_octo_mesh(2),
    "dual": lambda: dual_mesh(tria_mesh(2)),
}
KS = (0, 1, 2)


def elements(names=MESHES, ks=KS):
    for name in names:
        mesh = MESHES[name]()
        for k in ks:
            for r in (0, mesh.n_region() // 2):
                yield name, k, MixedLocalElement(mesh, r, k, K)


def random_field(el, rng=RNG):
    """Componentwise coefficients and values of a field in [P_k]^2."""
    c = rng.standard_normal(2 * el.n_poly)
    m = el.monomials

    def field(x):
        v = m.values(x)[:, :el.n_poly]
        return np.column_stack([v @ c[:el.n_poly], v @ c[el.n_poly:]])

    return c, field


@pytest.mark.parametrize("name,k,el", list(elements()))
def test_dimension(name, k, el):
    assert el.n_dofs == mixed_dimension(k, el.n_edges)
    assert el.split_matrix.shape == (2 * n_poly(k), 2 * n_poly(k))
    assert np.linalg.matrix_rank(el.split_matrix) == 2 * n_poly(k)


@pytest.mark.parametrize("name,k,el", list(elements()))
def test_projection_reproduces_polynomials(name, k, el):
    eye = np.eye(2 * el.n_poly)
    assert np.allclose(el.pi_star @ el.D, eye, atol=1e-11)
    pi = el.pi
    assert np.allclose(pi @ pi, pi, atol=1e-11)


@pytest.mark.parametrize("name,k,el", list(elements()))
def test_dofs_of_polynomial_fields(name, k, el):
    c, field = random_field(el)
    assert np.allclose(el.dof_values(field), el.D @ c, atol=1e-12)


@pytest.mark.parametrize("name,k,el", list(elements()))
def test_moments_and_divergence(name, k, el):
    """M and div_star are exact on fields of [P_k]^2."""
    c, field = random_field(el)
    chi = el.D @ c
    assert np.allclose(el.M @ chi, el.H2 @ c, atol=1e-12)
    npk = el.n_poly
    dx = el.monomials.derivative_matrix(0, k) @ c[:npk]
    dy = el.monomials.derivative_matrix(1, k) @ c[npk:]
    div = np.zeros(npk)
    div[:len(dx)] = dx + dy
    assert np.allclose(el.div_star @ chi, div, atol=1e-10)


@pytest.mark.parametrize("name,k,el", list(elements()))
def test_green_on_gradients(name, k, el):
    """Green's formula reproduces the (F2) moments."""
    npk = el.n_poly
    green = el.boundary_moments[:npk] - el.H @ el.div_star
    assert np.allclose(green[1:], el.grad_moments[1:], atol=1e-12)


@pytest.mark.parametrize("name,k,el", list(elements()))
def test_local_form(name, k, el):
    a = el.stiffness()
    assert np.allclose(a, a.T, atol=1e-12)
    assert np.linalg.eigvalsh(a)[0] > 0.0
    # consistency (eq:mix-H1): a_h(q, v) = int K^{-1} q . v
    c, _ = random_field(el)
    q = el.D @ c
    v = RNG.standard_normal(el.n_dofs)
    exact = c @ el.A_K @ el.pi_star @ v
    assert np.isclose(q @ a @ v, exact, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("name,k,el", list(elements(ks=(1,))))
def test_commuting_divergence(name, k, el):
    """div I_h u = Pi^0_k div u for a smooth field."""
    def field(x):
        return np.column_stack([np.sin(x[:, 0] + 2 * x[:, 1]),
                                np.exp(x[:, 0]) * x[:, 1] ** 2])

    def div(x):
        return np.cos(x[:, 0] + 2 * x[:, 1]) + 2 * np.exp(x[:, 0]) * x[:, 1]

    chi = el.dof_values(field, quad_degree=20)
    assert np.allclose(el.div_star @ chi,
                       el.pressure_projection(div, quad_degree=20),
                       atol=1e-11)


def test_invalid_input():
    mesh = MESHES["quads"]()
    with pytest.raises(ValueError):
        MixedLocalElement(mesh, 0, -1)
    with pytest.raises(ValueError):
        MixedLocalElement(mesh, 0, 0, [[1.0, 0.0], [0.0, -1.0]])
    with pytest.raises(ValueError):
        MixedLocalElement(mesh, 0, 0, [[1.0, 0.2], [0.0, 1.0]])


@pytest.mark.parametrize("name", list(MESHES))
@pytest.mark.parametrize("k", KS)
def test_patch(name, k):
    """p in P_{k+1}, constant K: u_h = u and p_h = Pi^0_k p."""
    mesh = MESHES[name]()
    prob = PolynomialPressure(k + 1, K, seed=k)
    rec = compute_mixed_errors(solve_mixed(mesh, k, prob), prob)
    assert rec.flux_rel < 1e-11
    assert rec.div_rel < 1e-11
    assert rec.pressure_proj_rel < 1e-11
    assert rec.residual < 1e-12


@pytest.mark.parametrize("k", KS)
def test_flux_continuity(k):
    """Global unknowns give opposite local moments on shared edges."""
    mesh = MESHES["voronoi"]()
    maps, n_u, _ = mixed_global_map(mesh, k)
    u = RNG.standard_normal(n_u)
    seen = {}
    for r in range(mesh.n_region()):
        el = MixedLocalElement(mesh, r, k)
        loc = el.dof_signs * u[maps[r]]
        for e, f in enumerate(el.faces):
            # moments in the face frame: undo the local orientation
            sig = el.edge_signs[e]
            vals = loc[el.edge_slice(e)] * sig ** (np.arange(k + 1) + 1)
            seen.setdefault(int(f), []).append((r, vals))
    for lst in seen.values():
        if len(lst) == 2:
            assert np.allclose(lst[0][1], lst[1][1])
    # conservation: the local divergence of an element sums its fluxes
    el = MixedLocalElement(mesh, 0, k)
    chi = el.dof_signs * u[maps[0]]
    flux = sum(el.edge_frame(e)[3] * chi[el.edge_slice(e)][0]
               for e in range(el.n_edges))
    assert np.isclose(el.div_moments[0] @ chi, flux)


@pytest.mark.parametrize("k", (0, 1))
def test_convergence(k, tmp_path):
    recs = []
    for n in (64, 256):
        mesh = voronoi_mesh(n, seed=1, lloyd=2)
        prob = SinePressure(K)
        recs.append(compute_mixed_errors(solve_mixed(mesh, k, prob), prob))
    h = np.array([r.n_region for r in recs], dtype=float) ** -0.5

    def rate(field):
        e = np.array([getattr(r, field) for r in recs])
        return np.log(e[1] / e[0]) / np.log(h[1] / h[0])

    assert rate("flux_rel") > k + 0.7
    assert rate("pressure_rel") > k + 0.7
    assert rate("pressure_proj_rel") > k + 1.5
    path = tmp_path / "mixed.csv"
    write_mixed_csv(path, recs)
    lines = path.read_text().splitlines()
    assert lines[0].startswith("problem,k,")
    assert len(lines) == 3
    assert "np." not in path.read_text()
    assert all(type(v) in (str, int, float)
               for v in recs[0].as_dict().values())
