"""Tests of ``vemkit.stokes`` (book, Chapter 22, Sections 22.2-22.3)."""

import numpy as np
import pytest
from meshmanager.dual import dual_mesh
from meshmanager.generators import (
    nonconvex_octo_mesh,
    quad_mesh,
    tria_mesh,
    voronoi_mesh,
)

from vemkit.dofs import GlobalDofs
from vemkit.polynomials import n_poly
from vemkit.quadrature import region_rule
from vemkit.stokes import (
    ComponentwiseStokesElement,
    DivFreeLocalElement,
    PolynomialPressure,
    SinePressure,
    StokesProblem,
    StreamVelocity,
    ZeroVelocity,
    componentwise_dof_map,
    compute_stokes_errors,
    divfree_dimension,
    pressure_mean_row,
    solve_saddle,
    solve_stokes,
    write_stokes_csv,
)

RNG = np.random.default_rng(22)
NU = 0.7

MESHES = {
    "triangles": lambda: tria_mesh(2, topology=2),
    "quads": lambda: quad_mesh(2),
    "remapped": lambda: quad_mesh(3, cmap=1, wx=0.1, wy=0.1),
    "voronoi": lambda: voronoi_mesh(8, seed=1, lloyd=2),
    "octagons": lambda: nonconvex_octo_mesh(2),
    "dual": lambda: dual_mesh(tria_mesh(2)),
}
TOL = {2: 1e-11, 3: 1e-10, 4: 1e-8}


def divfree_elements(names=MESHES, ks=(2, 3, 4)):
    for name in names:
        mesh = MESHES[name]()
        for k in ks:
            for r in (0, mesh.n_region() // 2):
                yield name, k, DivFreeLocalElement(mesh, r, k, NU)


def random_poly(el, rng=RNG):
    """Coefficients (componentwise) and values of a field in [P_k]^2."""
    npk = n_poly(el.k)
    c = rng.standard_normal(2 * npk)
    m = el.monomials

    def val(x):
        return np.column_stack([m.evaluate(c[:npk], x),
                                m.evaluate(c[npk:], x)])

    return c, val


def div_coefficients(el, c):
    m, k = el.monomials, el.k
    npk = n_poly(k)
    return m.derivative_matrix(0, k) @ c[:npk] + \
        m.derivative_matrix(1, k) @ c[npk:]


# ---------------------------------------------------------------------------
# divergence-free element
# ---------------------------------------------------------------------------
def test_counts_and_pentagon():
    """eq:fl-dim; 22 and 36 unknowns on a pentagon (Figure 22.1)."""
    for _, k, el in divfree_elements(ks=(2, 3, 4)):
        assert el.n_dofs == divfree_dimension(k, el.dofs.n_vertex)
        assert el.n_gperp == (k - 1) * (k - 2) // 2
        assert el.n_divmom == k * (k + 1) // 2 - 1
    assert divfree_dimension(2, 5) == 22
    assert divfree_dimension(3, 5) == 36
    mesh = voronoi_mesh(8, seed=1, lloyd=2)
    pent = [r for r in range(mesh.n_region())
            if len(mesh.get_regn_vrtx(r)) == 5]
    assert pent
    assert DivFreeLocalElement(mesh, pent[0], 2).n_dofs == 22
    assert DivFreeLocalElement(mesh, pent[0], 3).n_dofs == 36


def test_rejects_k1_and_bad_viscosity():
    mesh = quad_mesh(2)
    with pytest.raises(ValueError):
        DivFreeLocalElement(mesh, 0, 1)
    with pytest.raises(ValueError):
        DivFreeLocalElement(mesh, 0, 2, nu=0.0)


@pytest.mark.parametrize("name", list(MESHES))
def test_gperp_basis(name):
    """G_{k-2}^perp: orthogonal to grad P_{k-1}, orthonormal, right size."""
    for _, k, el in divfree_elements([name]):
        w = el.gperp_basis
        assert w.shape == (2 * n_poly(k - 2), el.n_gperp)
        if el.n_gperp:
            assert np.allclose(el._grad_low.T @ el.H2 @ w, 0.0,
                               atol=1e-12 * el.area)
            assert np.allclose(w.T @ el.H2 @ w / el.area,
                               np.eye(el.n_gperp), atol=1e-10)


@pytest.mark.parametrize("name", list(MESHES))
def test_dof_values_of_polynomials(name):
    """dof_values (quadrature) agrees with D on [P_k]^2."""
    for _, k, el in divfree_elements([name]):
        c, val = random_poly(el)
        assert np.allclose(el.dof_values(val), el.D @ c, atol=TOL[k])


@pytest.mark.parametrize("name", list(MESHES))
def test_projection_reproduces_polynomials(name):
    for _, k, el in divfree_elements([name]):
        assert np.allclose(el.pi_star @ el.D, np.eye(el.n_vpoly),
                           atol=TOL[k] * 10)


@pytest.mark.parametrize("name", list(MESHES))
def test_green_formula_and_moments_on_polynomials(name):
    """B_green D = int grad p : grad q; M exact on [P_k]^2."""
    for _, k, el in divfree_elements([name]):
        g = el.B_green @ el.D
        assert np.allclose(g, el.G_exact, atol=TOL[k] * 10)
        c, val = random_poly(el)
        x, w = region_rule(el.mesh, el.region, 2 * k + 2)
        q = el.monomials.values(x)[:, :n_poly(k - 2)]
        fx = val(x)
        ref = np.concatenate([(w * fx[:, 0]) @ q, (w * fx[:, 1]) @ q])
        assert np.allclose(el.M @ el.D @ c, ref,
                           atol=TOL[k] * max(1.0, np.abs(ref).max()))


@pytest.mark.parametrize("name", list(MESHES))
def test_divergence_exact_on_polynomials(name):
    """div_star gives div p; divergence_matrix gives -int m div p."""
    for _, k, el in divfree_elements([name]):
        c, _ = random_poly(el)
        dc = div_coefficients(el, c)
        assert np.allclose(el.div_star @ el.D @ c, dc, atol=TOL[k] * 10)
        h1 = el.H_monomials[:n_poly(k - 1), :n_poly(k - 1)]
        assert np.allclose(el.divergence_matrix() @ el.D @ c, -h1 @ dc,
                           atol=TOL[k] * 10)


def test_consistency_against_virtual_functions():
    """(H1): a_h(q, v) = nu int grad q : grad v for q in [P_k]^2."""
    mesh = voronoi_mesh(8, seed=1, lloyd=2)
    for k in (2, 3, 4):
        el = DivFreeLocalElement(mesh, 5, k, NU)
        c, _ = random_poly(el)
        v = RNG.standard_normal(el.n_dofs)
        ref = NU * c @ el.B_green @ v
        assert np.isclose(el.D @ c @ el.stiffness() @ v, ref,
                          rtol=TOL[k] * 100, atol=TOL[k] * 100)


@pytest.mark.parametrize("name", list(MESHES))
def test_stiffness_symmetric_kernel_constants(name):
    """Symmetric, positive semidefinite, kernel = constant fields."""
    for _, k, el in divfree_elements([name], ks=(2, 3)):
        a = el.stiffness(tau=1.0)
        assert np.allclose(a, a.T, atol=1e-12 * np.abs(a).max())
        ev = np.linalg.eigvalsh(a)
        assert ev[0] > -1e-10 * ev[-1]
        assert np.sum(ev < 1e-9 * ev[-1]) == 2
        npk = n_poly(k)
        const = el.D[:, [0, npk]]
        assert np.allclose(a @ const, 0.0, atol=1e-10 * ev[-1])


def test_load_exact_for_low_degree_data():
    """For f in [P_{k-2}]^2: load . dofs(p) = int f . p."""
    mesh = voronoi_mesh(8, seed=1, lloyd=2)
    for k in (2, 3, 4):
        el = DivFreeLocalElement(mesh, 4, k, NU)
        m2 = n_poly(k - 2)
        cf = RNG.standard_normal(2 * m2)
        m = el.monomials

        def f(x, m=m, m2=m2, cf=cf):
            v = m.values(x)[:, :m2]
            return np.column_stack([v @ cf[:m2], v @ cf[m2:]])

        c, val = random_poly(el)
        x, w = region_rule(mesh, 4, 3 * k + 2)
        ref = w @ np.sum(f(x) * val(x), axis=1)
        assert np.isclose(el.load(f) @ el.D @ c, ref, rtol=1e-10,
                          atol=1e-12)


def test_divergence_free_field_has_zero_divergence_unknowns():
    """A divergence-free polynomial has (D4) = 0 and zero flux."""
    mesh = voronoi_mesh(8, seed=1, lloyd=2)
    el = DivFreeLocalElement(mesh, 2, 3, NU)

    def curl_psi(x):                      # psi = x^2 y - y^3 / 3 + x y
        return np.column_stack([x[:, 0] ** 2 - x[:, 1] ** 2 + x[:, 0],
                                -2.0 * x[:, 0] * x[:, 1] - x[:, 1]])

    d = el.dof_values(curl_psi)
    assert np.allclose(d[el.divmom_dofs()], 0.0, atol=1e-12)
    assert np.allclose(el.div_star @ d, 0.0, atol=1e-11)


# ---------------------------------------------------------------------------
# componentwise element
# ---------------------------------------------------------------------------
def componentwise_elements(names=MESHES, ks=(1, 2, 3), cons="gradient"):
    for name in names:
        mesh = MESHES[name]()
        for k in ks:
            for r in (0, mesh.n_region() // 2):
                yield k, ComponentwiseStokesElement(mesh, r, k, NU, cons)


def test_componentwise_rejects_bad_options():
    mesh = quad_mesh(2)
    with pytest.raises(ValueError):
        ComponentwiseStokesElement(mesh, 0, 2, consistency="other")
    with pytest.raises(ValueError):
        ComponentwiseStokesElement(mesh, 0, 2, nu=-1.0)


@pytest.mark.parametrize("cons", ["gradient", "nabla"])
def test_componentwise_consistency(cons):
    """(H1) for both consistency terms."""
    mesh = voronoi_mesh(8, seed=1, lloyd=2)
    for k in (1, 2, 3, 4):
        el = ComponentwiseStokesElement(mesh, 5, k, NU, cons)
        c, val = random_poly(el)
        d = el.dof_values(val)
        v = RNG.standard_normal(el.n_dofs)
        n, npk = el.n_scalar, n_poly(k)
        b = el.scalar.B
        ref = NU * (c[1:npk] @ b[1:] @ v[:n] + c[npk + 1:] @ b[1:] @ v[n:])
        tol = 1e-10 * 10 ** k
        assert np.isclose(d @ el.stiffness() @ v, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("cons", ["gradient", "nabla"])
def test_componentwise_kernel_constants(cons):
    for _, el in componentwise_elements(cons=cons):
        a = el.stiffness()
        ev = np.linalg.eigvalsh(0.5 * (a + a.T))
        assert ev[0] > -1e-10 * ev[-1]
        assert np.sum(ev < 1e-9 * ev[-1]) == 2


def test_componentwise_gradient_projection_exact():
    """Pi^0_{k-1} grad p = grad p for p in P_k."""
    mesh = voronoi_mesh(8, seed=1, lloyd=2)
    for k in (1, 2, 3):
        el = ComponentwiseStokesElement(mesh, 3, k, NU)
        c = RNG.standard_normal(n_poly(k))
        d = el.scalar.D @ c
        gx, gy = el.grad_star
        m = el.monomials
        assert np.allclose(gx @ d, m.derivative_matrix(0, k) @ c,
                           atol=1e-11)
        assert np.allclose(gy @ d, m.derivative_matrix(1, k) @ c,
                           atol=1e-11)


def test_two_elements_agree_on_divergence_of_polynomials():
    """b(p, q) is the same for both elements when p is in [P_k]^2."""
    mesh = voronoi_mesh(8, seed=1, lloyd=2)
    for k in (2, 3):
        df = DivFreeLocalElement(mesh, 6, k, NU)
        cw = ComponentwiseStokesElement(mesh, 6, k, NU)
        c, val = random_poly(df)
        assert np.allclose(df.divergence_matrix() @ df.dof_values(val),
                           cw.divergence_matrix() @ cw.dof_values(val),
                           atol=1e-10)


# ---------------------------------------------------------------------------
# step 16b: exact solutions, global solver, errors
# ---------------------------------------------------------------------------


class PolyStream:
    """``u = curl psi``, ``psi = sum c_ab x^a y^b``, degree ``k + 1``."""

    def __init__(self, k, seed=0):
        rng = np.random.default_rng(seed)
        self.terms = [(a, d - a, rng.standard_normal())
                      for d in range(2, k + 2) for a in range(d + 1)]

    @staticmethod
    def _mono(x, a, b):
        if a < 0 or b < 0:
            return np.zeros(len(x))
        return x[:, 0] ** a * x[:, 1] ** b

    def _d(self, x, i, j):
        """``d_x^i d_y^j psi``."""
        out = np.zeros(len(x))
        for a, b, c in self.terms:
            if a >= i and b >= j:
                fa = np.prod(np.arange(a - i + 1, a + 1))
                fb = np.prod(np.arange(b - j + 1, b + 1))
                out += c * fa * fb * self._mono(x, a - i, b - j)
        return out

    def value(self, x):
        return np.column_stack([self._d(x, 0, 1), -self._d(x, 1, 0)])

    def gradient(self, x):
        g = np.empty((len(x), 2, 2))
        g[:, 0, 0] = self._d(x, 1, 1)
        g[:, 0, 1] = self._d(x, 0, 2)
        g[:, 1, 0] = -self._d(x, 2, 0)
        g[:, 1, 1] = -self._d(x, 1, 1)
        return g

    def laplacian(self, x):
        return np.column_stack([self._d(x, 2, 1) + self._d(x, 0, 3),
                                -self._d(x, 3, 0) - self._d(x, 1, 2)])


SOLVE_MESHES = {
    "quads": lambda: quad_mesh(4),
    "remapped": lambda: quad_mesh(4, cmap=1, wx=0.1, wy=0.1),
    "voronoi": lambda: voronoi_mesh(16, seed=1, lloyd=5),
}
METHODS = [("divfree", "gradient"), ("componentwise", "gradient"),
           ("componentwise", "nabla")]


@pytest.mark.parametrize("field", [StreamVelocity()])
def test_velocity_field_derivatives(field):
    x = RNG.random((7, 2))
    eps = 1e-6
    for i in range(2):
        e = np.zeros(2)
        e[i] = eps
        fd = (field.value(x + e) - field.value(x - e)) / (2 * eps)
        assert np.allclose(field.gradient(x)[:, :, i], fd, atol=1e-6)
    lap = np.zeros((7, 2))
    for i in range(2):
        e = np.zeros(2)
        e[i] = 1e-4
        lap += (field.value(x + e) - 2 * field.value(x)
                + field.value(x - e)) / 1e-8
    assert np.allclose(field.laplacian(x), lap, atol=1e-3)
    div = field.gradient(x)[:, 0, 0] + field.gradient(x)[:, 1, 1]
    assert np.allclose(div, 0.0)


@pytest.mark.parametrize("pres", [SinePressure(2.0),
                                  PolynomialPressure(3, 0.5)])
def test_pressure_gradient_and_mean(pres):
    x = RNG.random((7, 2))
    eps = 1e-6
    for i in range(2):
        e = np.zeros(2)
        e[i] = eps
        fd = (pres.value(x + e) - pres.value(x - e)) / (2 * eps)
        assert np.allclose(pres.gradient(x)[:, i], fd, atol=1e-6)
    mesh = quad_mesh(4)
    total = sum(region_rule(mesh, r, 8)[1] @ pres.value(
        region_rule(mesh, r, 8)[0]) for r in range(mesh.n_region()))
    assert abs(total) < 1e-12


def test_bad_options():
    mesh = quad_mesh(2)
    prob = StokesProblem(StreamVelocity(), SinePressure(), 1.0)
    with pytest.raises(ValueError):
        solve_stokes(mesh, 2, prob, method="other")
    with pytest.raises(ValueError):
        solve_stokes(mesh, 2, prob, method="componentwise", reduced=True)
    with pytest.raises(ValueError):
        solve_stokes(mesh, 1, prob, method="divfree")
    with pytest.raises(ValueError):
        solve_stokes(mesh, 2, prob, load="other")
    with pytest.raises(ValueError):
        StokesProblem(StreamVelocity(), SinePressure(), 0.0)
    with pytest.raises(ValueError):
        PolynomialPressure(0)


@pytest.mark.parametrize("name", list(SOLVE_MESHES))
@pytest.mark.parametrize("method,cons", METHODS)
def test_patch_test(name, method, cons):
    """Polynomial velocity (degree k) and pressure (degree k - 1) are
    reproduced: the load is exact and the forms are consistent."""
    mesh = SOLVE_MESHES[name]()
    for k in (2, 3):
        prob = StokesProblem(PolyStream(k, seed=k),
                             PolynomialPressure(k - 1, 1.3), NU)
        sol = solve_stokes(mesh, k, prob, method=method, consistency=cons)
        e = compute_stokes_errors(sol, prob)
        assert e.h1_rel < 1e-9
        assert e.l2_rel < 1e-9
        assert e.pressure_rel < 1e-9
        assert sol.residual < 1e-10


@pytest.mark.parametrize("method,cons", METHODS)
def test_hydrostatic_polynomial_pressure_is_exact(method, cons):
    """f = grad p with p of degree k - 1: u_h = 0 and p_h = p."""
    mesh = voronoi_mesh(16, seed=1, lloyd=5)
    for k in (2, 3):
        prob = StokesProblem(ZeroVelocity(),
                             PolynomialPressure(k - 1, 1e3), 1e-4)
        sol = solve_stokes(mesh, k, prob, method=method, consistency=cons)
        e = compute_stokes_errors(sol, prob)
        assert e.h1_abs < 1e-8
        assert e.pressure_rel < 1e-10


@pytest.mark.parametrize("method", ["divfree", "componentwise"])
def test_hydrostatic_sine_pressure_scales_like_one_over_nu(method):
    """Remarks 22.10 and 22.17: the velocity error is proportional to
    1/nu when f = grad p and p is not a polynomial."""
    mesh = voronoi_mesh(16, seed=1, lloyd=5)
    errs = []
    for nu in (1.0, 1e-2):
        prob = StokesProblem(ZeroVelocity(), SinePressure(1.0), nu)
        sol = solve_stokes(mesh, 2, prob, method=method)
        errs.append(compute_stokes_errors(sol, prob).h1_abs)
    assert errs[0] > 1e-4
    assert np.isclose(errs[1] / errs[0], 100.0, rtol=1e-8)


def test_divfree_velocity_is_divergence_free():
    mesh = voronoi_mesh(16, seed=1, lloyd=5)
    prob = StokesProblem(StreamVelocity(), SinePressure(), NU)
    for k in (2, 3):
        sol = solve_stokes(mesh, k, prob)
        assert compute_stokes_errors(sol, prob).div < 1e-11
        cw = solve_stokes(mesh, k, prob, method="componentwise")
        assert compute_stokes_errors(cw, prob).div > 1e-4


@pytest.mark.parametrize("name", list(SOLVE_MESHES))
def test_reduced_problem(name):
    """Proposition 22.11: same velocity; pressure = element means."""
    mesh = SOLVE_MESHES[name]()
    prob = StokesProblem(StreamVelocity(), SinePressure(), NU)
    for k in (2, 3):
        full = solve_stokes(mesh, k, prob)
        red = solve_stokes(mesh, k, prob, reduced=True)
        assert red.info["n_unknowns"] < full.info["n_unknowns"]
        for r in range(mesh.n_region()):
            assert np.allclose(red.local_velocity(r),
                               full.local_velocity(r), atol=1e-10)
        row = pressure_mean_row(mesh, k)
        n = n_poly(k - 1)
        for r in range(mesh.n_region()):
            area = mesh.get_regn_measure(r)
            mean = row[r * n:(r + 1) * n] @ full.local_pressure(r) / area
            assert np.isclose(red.local_pressure(r)[0], mean, atol=1e-10)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_proposition_22_12_local_identities(k):
    """L^T A_cw L = A_df (consistency with Pi^nabla), B_cw L = B_df,
    L^T F_cw = F_df (low load)."""
    mesh = voronoi_mesh(16, seed=1, lloyd=5)
    f = StokesProblem(StreamVelocity(), SinePressure(), NU).f
    for r in (0, 5, 11):
        df = DivFreeLocalElement(mesh, r, k, NU)
        cw = ComponentwiseStokesElement(mesh, r, k, NU, "nabla")
        lm = componentwise_dof_map(df)
        assert lm.shape[0] == lm.shape[1] == cw.n_dofs
        scale = np.abs(df.consistency()).max()
        assert np.allclose(lm.T @ cw.consistency() @ lm,
                           df.consistency(), atol=1e-10 * scale)
        assert np.allclose(cw.divergence_matrix() @ lm,
                           df.divergence_matrix(), atol=1e-12)
        assert np.allclose(lm.T @ cw.load(f, "low"), df.load(f),
                           atol=1e-12)


@pytest.mark.parametrize("k", [2, 3])
def test_proposition_22_12_global(k):
    """With the stabilization S_cw = L^{-T} S_df L^{-1}, the
    componentwise method gives the divergence-free solution: same
    nodal values, interior unknowns related by L, same pressure."""
    mesh = voronoi_mesh(16, seed=1, lloyd=5)
    prob = StokesProblem(StreamVelocity(), SinePressure(), NU)
    df_sol = solve_stokes(mesh, k, prob)
    gd = GlobalDofs(mesh, k)
    n_u = 2 * gd.n_dofs
    n_pl = n_poly(k - 1)

    def systems():
        for r in range(mesh.n_region()):
            df = DivFreeLocalElement(mesh, r, k, NU)
            cw = ComponentwiseStokesElement(mesh, r, k, NU, "nabla")
            li = np.linalg.inv(componentwise_dof_map(df))
            ke = cw.nu * (cw.consistency() + li.T @ df.stabilization() @ li)
            g = gd.local_to_global(r)
            yield (np.concatenate([g, g + gd.n_dofs]),
                   r * n_pl + np.arange(n_pl), ke,
                   cw.divergence_matrix(), cw.load(prob.f, "low"))

    nodes = gd.boundary_dofs()
    fixed = np.concatenate([nodes, nodes + gd.n_dofs])
    u, p, res, _ = solve_saddle(systems(), n_u, mesh.n_region() * n_pl,
                                fixed, np.zeros(len(fixed)),
                                pressure_mean_row(mesh, k))
    assert res < 1e-10
    assert np.allclose(p, df_sol.p, atol=1e-9)
    for r in range(mesh.n_region()):
        df = DivFreeLocalElement(mesh, r, k, NU)
        g = gd.local_to_global(r)
        ucw = u[np.concatenate([g, g + gd.n_dofs])]
        assert np.allclose(ucw, componentwise_dof_map(df)
                           @ df_sol.local_velocity(r), atol=1e-9)


@pytest.mark.parametrize("method", ["divfree", "componentwise"])
def test_convergence_on_squares(method):
    """Energy error of order k on uniform squares (k = 2, 3)."""
    prob = StokesProblem(StreamVelocity(), SinePressure(), 1.0)
    for k in (2, 3):
        errs = [compute_stokes_errors(
            solve_stokes(quad_mesh(n), k, prob, method=method),
            prob).h1_abs for n in (8, 16)]
        assert np.log2(errs[0] / errs[1]) > k - 0.3


def test_csv(tmp_path):
    mesh = quad_mesh(2)
    prob = StokesProblem(StreamVelocity(), SinePressure(), 1.0)
    rec = compute_stokes_errors(solve_stokes(mesh, 2, prob), prob)
    path = tmp_path / "e.csv"
    write_stokes_csv(path, [rec, rec])
    lines = path.read_text().splitlines()
    assert lines[0].startswith("method,k,nu")
    assert len(lines) == 3
