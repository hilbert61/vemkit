"""Tests of ``vemkit.elasticity`` (book, Chapter 20, Sections 20.2-20.3)."""

import numpy as np
import pytest
from meshmanager.dual import dual_mesh
from meshmanager.generators import (
    nonconvex_octo_mesh,
    quad_mesh,
    tria_mesh,
    voronoi_mesh,
)

from vemkit.elasticity import ElasticLocalElement, lame_from_young
from vemkit.polynomials import n_poly
from vemkit.quadrature import region_rule

RNG = np.random.default_rng(20)

MESHES = {
    "triangles": lambda: tria_mesh(2, topology=2),
    "quads": lambda: quad_mesh(2),
    "remapped": lambda: quad_mesh(3, cmap=1, wx=0.1, wy=0.1),
    "voronoi": lambda: voronoi_mesh(8, seed=1, lloyd=2),
    "octagons": lambda: nonconvex_octo_mesh(2),
    "dual": lambda: dual_mesh(tria_mesh(2)),
}
TOL = {1: 1e-12, 2: 1e-11, 3: 1e-10, 4: 1e-8}
LAM, MU = 3.0, 0.7


def random_field(el, rng=RNG):
    """A random vector polynomial of degree k, its value, gradient."""
    m = el.monomials
    cx = rng.standard_normal(n_poly(el.k))
    cy = rng.standard_normal(n_poly(el.k))

    def val(x):
        return np.column_stack([m.evaluate(cx, x), m.evaluate(cy, x)])

    def grad(x):
        g = m.gradients(x)                       # (pts, npoly, 2)
        return np.einsum("pai,a->pi", g, cx), np.einsum("pai,a->pi", g, cy)

    return val, grad


def exact_energy(el, f1, f2):
    """``int_E 2 mu eps(u) : eps(v) + lambda div u div v`` by quadrature."""
    x, w = region_rule(el.mesh, el.region, 2 * el.k + 2)
    gu, gv = f1[1](x), f2[1](x)

    def eps(g):
        gx, gy = g
        return gx[:, 0], gy[:, 1], 0.5 * (gx[:, 1] + gy[:, 0])

    a, b = eps(gu), eps(gv)
    ee = a[0] * b[0] + a[1] * b[1] + 2.0 * a[2] * b[2]
    dd = (a[0] + a[1]) * (b[0] + b[1])
    return w @ (2.0 * el.mu * ee + el.lam * dd)


def elements(names=MESHES, ks=range(1, 5)):
    for name in names:
        mesh = MESHES[name]()
        for k in ks:
            for r in (0, mesh.n_region() // 2):
                yield name, k, ElasticLocalElement(mesh, r, k, LAM, MU)


def rigid(x):
    return np.column_stack([0.3 - 1.1 * x[:, 1], -0.4 + 1.1 * x[:, 0]])


# ---------------------------------------------------------------------------
def test_lame_from_young():
    lam, mu = lame_from_young(1.0, 0.25)
    assert np.isclose(mu, 0.4)
    assert np.isclose(lam, 0.4)
    with pytest.raises(ValueError):
        lame_from_young(1.0, 0.5)


def test_sizes_and_basis():
    mesh = voronoi_mesh(8, seed=1, lloyd=2)
    for k in range(1, 5):
        el = ElasticLocalElement(mesh, 3, k, LAM, MU)
        assert el.n_dofs == 2 * el.n_scalar
        assert el.T.shape == (el.n_vpoly, el.n_vpoly)
        assert np.linalg.matrix_rank(el.T) == el.n_vpoly
        # the first three fields are the rigid motions
        assert np.allclose(el.G_eps[:3], 0.0)
        assert np.allclose(el.G_eps[:, :3], 0.0)
    with pytest.raises(ValueError):
        ElasticLocalElement(mesh, 0, 1, 1.0, 0.0)


@pytest.mark.parametrize("name", list(MESHES))
def test_green_formula_matches_exact_gram(name):
    for _, k, el in elements([name]):
        assert np.allclose(el.B_green @ el.D, el.G_eps,
                           atol=TOL[k] * max(1.0, abs(el.G_eps).max()))


@pytest.mark.parametrize("name", list(MESHES))
def test_projection_reproduces_vector_polynomials(name):
    for _, k, el in elements([name]):
        val, _ = random_field(el)
        d = el.dof_values(val)
        assert np.allclose(el.pi() @ d, d, atol=TOL[k] * 10)


@pytest.mark.parametrize("name", list(MESHES))
def test_projection_keeps_rigid_motion_conditions(name):
    for _, k, el in elements([name]):
        v = RNG.standard_normal(el.n_dofs)
        assert np.allclose(el.R @ (el.pi() @ v), el.R @ v,
                           atol=TOL[k] * 10)


@pytest.mark.parametrize("name", list(MESHES))
def test_divergence_projection_exact_on_polynomials(name):
    for _, k, el in elements([name]):
        val, grad = random_field(el)
        coef = el.pi_div_star @ el.dof_values(val)
        x, _ = region_rule(el.mesh, el.region, 2 * k)
        gx, gy = grad(x)
        vals = el.monomials.values(x)[:, :n_poly(k - 1)]
        assert np.allclose(vals @ coef, gx[:, 0] + gy[:, 1],
                           atol=TOL[k] * 100)


@pytest.mark.parametrize("form", ["standard", "split"])
@pytest.mark.parametrize("name", list(MESHES))
def test_rigid_motions_in_kernel_and_rank(name, form):
    for _, k, el in elements([name]):
        kk = el.stiffness(form)
        assert np.allclose(kk, kk.T, atol=1e-12 * abs(kk).max())
        d = el.dof_values(rigid)
        assert np.allclose(kk @ d, 0.0, atol=TOL[k] * 10 * abs(kk).max())
        ev = np.linalg.eigvalsh(kk)
        assert np.sum(ev < 1e-9 * ev[-1]) == 3


@pytest.mark.parametrize("form", ["standard", "split"])
@pytest.mark.parametrize("name", list(MESHES))
def test_consistency_on_polynomials(name, form):
    for _, k, el in elements([name]):
        f1, f2 = random_field(el), random_field(el)
        d1, d2 = el.dof_values(f1[0]), el.dof_values(f2[0])
        a = exact_energy(el, f1, f2)
        assert np.isclose(d1 @ el.stiffness(form) @ d2, a,
                          rtol=TOL[k] * 100, atol=TOL[k] * 100)


def _exact_form(el, d1, v):
    """a(q, v) for q polynomial with dofs d1 and any virtual v."""
    coef = np.linalg.lstsq(el.D, d1, rcond=None)[0]
    div = el._strain_operators[3]
    shear = coef @ el.B_green @ v
    vol = (div @ (el.T @ coef)) @ el._H_low @ (el.pi_div_star @ v)
    return 2.0 * el.mu * shear + el.lam * vol


@pytest.mark.parametrize("form", ["standard", "split"])
def test_consistency_against_virtual_functions(form):
    """(H1): a_h(q, v) = a(q, v) for q in [P_k]^2 and any v."""
    mesh = voronoi_mesh(8, seed=1, lloyd=2)
    for k in range(1, 5):
        el = ElasticLocalElement(mesh, 5, k, LAM, MU)
        d1 = el.dof_values(random_field(el)[0])
        v = RNG.standard_normal(el.n_dofs)
        ref = _exact_form(el, d1, v)
        assert np.isclose(d1 @ el.stiffness(form) @ v, ref,
                          rtol=TOL[k] * 100, atol=TOL[k] * 100)


def test_strain_projection_breaks_consistency_of_standard_form():
    """With Pi^eps in the standard form, (H1) holds for k <= 2 and fails
    for k >= 3.

    A harmonic polynomial s of degree k - 1 is Re g, g holomorphic;
    with f' = g and p = (Re f, Im f) in [P_k]^2 (Cauchy-Riemann),
    eps(p) = s I, so int div(v - Pi v) s = int eps(v - Pi v) : eps(p)
    = 0. Every polynomial of degree k - 1 <= 1 is harmonic; for k >= 3
    the divergence of [P_k]^2 contains non-harmonic polynomials.
    """
    mesh = voronoi_mesh(8, seed=1, lloyd=2)
    for k in range(1, 5):
        el = ElasticLocalElement(mesh, 5, k, LAM, MU)
        d1 = el.dof_values(random_field(el)[0])
        v = RNG.standard_normal(el.n_dofs)
        p = el.pi_star("eps")
        wrong = d1 @ (p.T @ el.G_C @ p) @ v
        ref = _exact_form(el, d1, v)
        gap = abs(wrong - ref) / abs(ref)
        if k <= 2:
            assert gap < 1e-10
        else:
            assert gap > 1e-3


def test_split_and_standard_differ_only_by_stabilization_and_divergence():
    mesh = voronoi_mesh(8, seed=1, lloyd=2)
    el = ElasticLocalElement(mesh, 2, 2, 0.0, MU)
    # lambda = 0: the two forms coincide
    assert np.allclose(el.stiffness("standard"), el.stiffness("split"))


def test_triangle_k1_is_p1_finite_element():
    mesh = tria_mesh(2, topology=2)
    el = ElasticLocalElement(mesh, 1, 1, LAM, MU)
    # no kernel beyond P_1: no stabilization; compare with P1 FEM
    for energy in ("eps", "C"):
        assert np.allclose(el.pi(energy), np.eye(6), atol=1e-12)
    if True:
        x = el.scalar.dofs.vertex_coords
        mat = np.column_stack([np.ones(3), x])
        grads = np.linalg.inv(mat)[1:].T            # (3, 2)
        area = 0.5 * abs(np.linalg.det(mat))
        bmat = np.zeros((3, 6))
        bmat[0, :3] = grads[:, 0]
        bmat[1, 3:] = grads[:, 1]
        bmat[2, :3] = grads[:, 1]
        bmat[2, 3:] = grads[:, 0]
        cmat = np.array([[LAM + 2 * MU, LAM, 0], [LAM, LAM + 2 * MU, 0],
                         [0, 0, MU]])
        kfem = area * bmat.T @ cmat @ bmat
        assert np.allclose(el.stiffness("standard"), kfem, atol=1e-12)
        assert np.allclose(el.stiffness("split"), kfem, atol=1e-12)


def test_load_low_and_enhanced_exact_on_polynomial_data():
    mesh = voronoi_mesh(8, seed=1, lloyd=2)
    for k in range(1, 5):
        el = ElasticLocalElement(mesh, 4, k, LAM, MU)
        fval, _ = random_field(el)
        # f constant: both loads equal int f . v for v polynomial of
        # degree k (Pi^0 of any order keeps the mean, vertex average for
        # k = 1 is exact on constants only)
        const = np.array([0.7, -1.3])

        def fc(x, const=const):
            return np.tile(const, (len(x), 1))

        x, w = region_rule(mesh, 4, 2 * k + 2)
        d = el.dof_values(fval)
        exact = w @ (fval(x) @ const)
        assert np.isclose(el.load(fc, "enhanced") @ d, exact, rtol=1e-10)
        if k >= 2:
            assert np.isclose(el.load(fc, "low") @ d, exact, rtol=1e-10)
        # a constant test field: the vertex average is exact for k = 1
        dc = el.dof_values(fc)
        exact_c = w @ (fval(x) @ const)
        assert np.isclose(el.load(fval, "low") @ dc, exact_c, rtol=1e-10)
    with pytest.raises(ValueError):
        el.load(fc, "other")


def test_stress_postprocessing_on_linear_field():
    mesh = voronoi_mesh(8, seed=1, lloyd=2)
    el = ElasticLocalElement(mesh, 3, 2, LAM, MU)
    a = np.array([[0.3, -0.2], [0.5, 0.1]])

    def lin(x):
        return x @ a.T

    d = el.dof_values(lin)
    pts = el.scalar.dofs.vertex_coords
    eps = el.projected_strain(d, pts)
    e = 0.5 * (a + a.T)
    assert np.allclose(eps, [e[0, 0], e[1, 1], e[0, 1]])
    tr = e[0, 0] + e[1, 1]
    sig = [2 * MU * e[0, 0] + LAM * tr, 2 * MU * e[1, 1] + LAM * tr,
           2 * MU * e[0, 1]]
    for form in ("standard", "split"):
        assert np.allclose(el.projected_stress(d, pts, form), sig)


# ---------------------------------------------------------------------------
# step 14b: fields, problem, global solver, errors
# ---------------------------------------------------------------------------
from vemkit.elasticity import (  # noqa: E402
    ElasticErrorRecord,
    ElasticProblem,
    compute_elastic_errors,
    polynomial_field,
    smooth_field,
    solve_elasticity,
    write_elastic_csv,
)
from vemkit.errors import convergence_rates  # noqa: E402


@pytest.mark.parametrize("field", ["poly", "smooth"])
def test_field_derivatives_against_finite_differences(field):
    f = polynomial_field(3, 2) if field == "poly" else smooth_field(LAM, MU)
    x = RNG.random((7, 2))
    h = 1e-5
    for (a, b), dx in (((1, 0), (h, 0)), ((0, 1), (0, h))):
        dx = np.array(dx)
        fd = (f.value(x + dx) - f.value(x - dx)) / (2 * h)
        assert np.allclose(fd, f.derivative(x, a, b), atol=1e-7)
        for (a2, b2) in ((1, 0), (0, 1)):
            fd2 = (f.derivative(x + dx, a2, b2)
                   - f.derivative(x - dx, a2, b2)) / (2 * h)
            assert np.allclose(fd2, f.derivative(x, a + a2, b + b2),
                               atol=1e-6)


def test_smooth_field_pressure_and_load_bounded():
    x = RNG.random((50, 2))
    f1 = np.abs(ElasticProblem(smooth_field(1.0, MU), 1.0, MU).f(x)).max()
    for lam in (1.0, 1e4, 1e8):
        pb = ElasticProblem(smooth_field(lam, MU), lam, MU)
        assert np.abs(pb.pressure(x)).max() < 2 * np.pi ** 2 * MU
        assert np.abs(pb.f(x)).max() < 2.0 * f1
    # the curl part vanishes on the boundary of the unit square
    b = np.array([[0.0, 0.3], [1.0, 0.6], [0.2, 0.0], [0.7, 1.0]])
    u = smooth_field(1e20, MU).value(b)
    assert np.allclose(u, 0.0, atol=1e-12)


def left(mid):
    return mid[:, 0] < 1e-12


@pytest.mark.parametrize("form", ["standard", "split"])
@pytest.mark.parametrize("name", ["remapped", "voronoi", "octagons"])
def test_polynomial_solutions_are_reproduced(name, form):
    mesh = MESHES[name]()
    for k in (1, 2, 3):
        for dirichlet in (None, left):
            pb = ElasticProblem(polynomial_field(k, k), LAM, MU, dirichlet)
            sol = solve_elasticity(mesh, k, pb, form=form)
            r = compute_elastic_errors(sol, pb)
            assert r.h1_rel < 1e-10
            assert r.l2_rel < 1e-10
            assert r.stress_rel < 1e-10
            assert np.allclose(sol.vertex_values(),
                               pb.exact.value(mesh.coords), atol=1e-10)


def test_rigid_motion_patch_test_with_traction():
    """Rigid motion, clamped on the left side, zero traction elsewhere."""
    from vemkit.elasticity import SeparableField, _poly1d
    one, t = _poly1d(0), _poly1d(1)
    fld = SeparableField([(0, 0.3, one, one), (0, -1.1, one, t),
                          (1, -0.4, one, one), (1, 1.1, t, one)], "rigid")
    mesh = voronoi_mesh(30, seed=3, lloyd=5)
    assert np.allclose(fld.value(mesh.coords), rigid(mesh.coords))
    for k in (1, 2):
        pb = ElasticProblem(fld, LAM, MU, left)
        assert np.allclose(pb.traction(mesh.coords, [1.0, 0.0]), 0.0)
        sol = solve_elasticity(mesh, k, pb, form="split")
        assert np.allclose(sol.vertex_values(), rigid(mesh.coords),
                           atol=1e-11)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_convergence_on_squares(k):
    recs = []
    for n in (4, 8, 16):
        pb = ElasticProblem(smooth_field(LAM, MU), LAM, MU)
        sol = solve_elasticity(quad_mesh(n), k, pb, form="split",
                               load="enhanced")
        recs.append(compute_elastic_errors(sol, pb))
    assert convergence_rates(recs, "h1_rel")[-1] > k - 0.15
    assert convergence_rates(recs, "l2_rel")[-1] > k + 1 - 0.2
    assert convergence_rates(recs, "stress_rel")[-1] > k - 0.15


def test_low_load_loses_one_order_in_l2_for_k2():
    rates = {}
    for load in ("low", "enhanced"):
        recs = []
        for n in (8, 16):
            pb = ElasticProblem(smooth_field(LAM, MU), LAM, MU)
            sol = solve_elasticity(quad_mesh(n), 2, pb, form="split",
                                   load=load)
            recs.append(compute_elastic_errors(sol, pb))
        rates[load] = convergence_rates(recs, "l2_rel")[-1]
    assert 1.8 < rates["low"] < 2.2
    assert rates["enhanced"] > 2.8


@pytest.mark.parametrize("k", [1, 2])
def test_split_form_robust_and_standard_form_locks(k):
    mesh = quad_mesh(8)
    err = {}
    for form in ("standard", "split"):
        for lam in (1.0, 1e8):
            pb = ElasticProblem(smooth_field(lam, 1.0), lam, 1.0)
            sol = solve_elasticity(mesh, k, pb, form=form)
            err[form, lam] = compute_elastic_errors(sol, pb).h1_rel
    assert err["split", 1e8] < 1.2 * err["split", 1.0]
    assert err["standard", 1e8] > 0.9          # locked: no approximation
    assert err["standard", 1.0] < 0.5


def test_mixed_formulation_gives_the_split_displacement():
    """Proposition 20.10: eliminating p_h = lambda Pi^0_{k-1} div u_h."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    from vemkit.dofs import GlobalDofs
    from vemkit.solve import dirichlet_dofs
    mesh = voronoi_mesh(20, seed=4, lloyd=5)
    k, lam = 2, 50.0
    pb = ElasticProblem(smooth_field(lam, MU), lam, MU)
    sol = solve_elasticity(mesh, k, pb, form="split")
    gd = GlobalDofs(mesh, k)
    ns, n = gd.n_dofs, 2 * gd.n_dofs
    m1 = n_poly(k - 1)
    npr = mesh.n_region() * m1
    a = sp.lil_matrix((n + npr, n + npr))
    f = np.zeros(n + npr)
    for r in range(mesh.n_region()):
        el = ElasticLocalElement(mesh, r, k, lam, MU)
        g = gd.local_to_global(r)
        g2 = np.concatenate([g, g + ns])
        p = el.pi_star("eps")
        q = np.eye(el.n_dofs) - el.pi("eps")
        shear = 2 * MU * (p.T @ el.G_eps @ p + q.T @ q)
        bdiv = el._H_low @ el.pi_div_star          # int div v m_b
        gp = n + r * m1 + np.arange(m1)
        a[np.ix_(g2, g2)] += shear
        a[np.ix_(g2, gp)] += bdiv.T
        a[np.ix_(gp, g2)] += bdiv
        a[np.ix_(gp, gp)] -= el._H_low / lam
        f[g2] += el.load(pb.f)
    a = a.tocsr()
    nodes = dirichlet_dofs(gd, pb.dirichlet_faces(mesh))
    vals = pb.g_dirichlet(gd.node_coords[nodes])
    fixed = np.concatenate([nodes, nodes + ns])
    x = np.zeros(n + npr)
    x[fixed] = np.concatenate([vals[:, 0], vals[:, 1]])
    free = np.setdiff1d(np.arange(n + npr), fixed)
    x[free] = spla.spsolve(a[free][:, free].tocsc(),
                           f[free] - a[free][:, fixed] @ x[fixed])
    assert np.allclose(x[:n], sol.u, atol=1e-10)
    for r in range(mesh.n_region()):
        el = sol.element(r)
        ph = x[n + r * m1:n + (r + 1) * m1]
        assert np.allclose(ph, lam * el.pi_div_star @ sol.local_dofs(r),
                           atol=1e-8)


def test_pure_traction_raises_and_csv(tmp_path):
    pb = ElasticProblem(polynomial_field(1), LAM, MU,
                        dirichlet=lambda mid: np.zeros(len(mid), bool))
    with pytest.raises(ValueError):
        solve_elasticity(quad_mesh(2), 1, pb)
    pb = ElasticProblem(polynomial_field(1), LAM, MU)
    r = compute_elastic_errors(solve_elasticity(quad_mesh(2), 1, pb), pb)
    assert isinstance(r, ElasticErrorRecord)
    path = tmp_path / "e.csv"
    write_elastic_csv(path, [r, r])
    lines = path.read_text().splitlines()
    assert len(lines) == 3 and lines[0].startswith("n_region,")
