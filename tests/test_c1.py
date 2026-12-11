import csv

import numpy as np
import pytest
from meshmanager.generators import quad_mesh, tria_mesh, voronoi_mesh
from meshmanager.refine import refine_by_quads

from vemkit.c1 import (
    C1Dofs,
    C1Element,
    C1Solution,
    PlateProblem,
    PolynomialPlate,
    SineSquared,
    compute_c1_errors,
    interpolate,
    solve_plate,
    vertex_lengths,
    write_c1_csv,
)
from vemkit.polynomials import n_poly

MESHES = {
    "triangles": lambda: tria_mesh(2, topology=2),
    "quads": lambda: quad_mesh(3),
    "distorted": lambda: quad_mesh(3, cmap=1, wx=0.1, wy=0.1),
    "voronoi": lambda: voronoi_mesh(12, seed=1, lloyd=2),
    "hanging": lambda: refine_by_quads(quad_mesh(2), [0])[0],
}
TOL = {2: 1e-12, 3: 1e-12, 4: 1e-10}


def degree(r):
    return 2 if r == 2 else r


def elements():
    vor = voronoi_mesh(16, seed=1, lloyd=5)
    hang = MESHES["hanging"]()
    for r in (2, 3, 4, 5):
        yield C1Element(vor, 3, r)
        yield C1Element(hang, 1, r)


IDS = [f"r{e.r}-N{e.n_vertex}" for e in elements()]


# ----------------------------------------------------------------------
# dimensions and numbering
# ----------------------------------------------------------------------
@pytest.mark.parametrize("r", [2, 3, 4, 5])
def test_local_dimension(r):
    mesh = voronoi_mesh(16, seed=2, lloyd=5)
    for reg in range(mesh.n_region()):
        el = C1Element(mesh, reg, r)
        n = el.n_vertex
        expected = 3 * n if r == 2 else (2 * r - 2) * n + (
            (r - 2) * (r - 3)) // 2
        assert el.n_dofs == expected


@pytest.mark.parametrize("r", [2, 3, 4, 5])
def test_global_numbering(r):
    mesh = quad_mesh(3, cmap=1, wx=0.1, wy=0.1)
    g = C1Dofs(mesh, r)
    edge = 0 if r == 2 else 2 * r - 5
    cell = n_poly(r - 4) if r >= 4 else 0
    assert g.n_dofs == 3 * mesh.n_vertex() + edge * mesh.n_face() \
        + cell * mesh.n_region()
    seen = np.concatenate([g.local_to_global(reg)
                           for reg in range(mesh.n_region())])
    assert set(seen) == set(range(g.n_dofs))
    bd = g.boundary_dofs()
    nbv = sum(mesh.is_boundary_vrtx(v) for v in range(mesh.n_vertex()))
    nbf = sum(mesh.is_boundary_face(f) for f in range(mesh.n_face()))
    assert len(bd) == 3 * nbv + edge * nbf


def test_vertex_lengths():
    mesh = quad_mesh(4)
    hv = vertex_lengths(mesh)
    assert np.allclose(hv, np.sqrt(2) / 4)


# ----------------------------------------------------------------------
# local element
# ----------------------------------------------------------------------
@pytest.mark.parametrize("el", list(elements()), ids=IDS)
def test_polynomial_reproduction(el):
    assert np.linalg.matrix_rank(el.D) == el.n_poly
    assert np.allclose(el.pi_star @ el.D, np.eye(el.n_poly), atol=1e-10)
    nl = n_poly(el.ell)
    expected = np.linalg.solve(el.H[:nl, :nl], el.H[:nl])
    assert np.allclose(el.pi_zero_star @ el.D, expected, atol=1e-10)


@pytest.mark.parametrize("el", list(elements()), ids=IDS)
def test_edge_reconstruction(el):
    rng = np.random.default_rng(el.r)
    c = rng.normal(size=el.n_poly)
    dofs = el.D @ c
    pt, pn = max(el.r, 3), max(el.r - 1, 1)
    xi = np.linspace(-1, 1, 7)
    for e in range(el.n_vertex):
        _, _, a, b, _, _, nu, _ = el.edge_geometry(e)
        pts = 0.5 * (a + b) + 0.5 * xi[:, None] * (b - a)
        t_map, n_map = el.edge_maps[e]
        trace = (xi[:, None] ** np.arange(pt + 1)) @ (t_map @ dofs)
        dnu = (xi[:, None] ** np.arange(pn + 1)) @ (n_map @ dofs)
        assert np.allclose(trace, el.basis.values(pts) @ c, atol=1e-10)
        assert np.allclose(dnu, (el.basis.gradients(pts) @ nu) @ c,
                           atol=1e-9 / el.h)


@pytest.mark.parametrize("stab", ["dofi", "diagonal"])
@pytest.mark.parametrize("el", list(elements()), ids=IDS)
def test_local_forms(el, stab):
    rng = np.random.default_rng(10 + el.r)
    c = rng.normal(size=(el.n_poly, 2))
    x = el.D @ c
    k = el.stiffness(stab=stab)
    exact = c.T @ el.G @ c
    assert np.allclose(x.T @ k @ x, exact, atol=1e-9 * abs(exact).max())
    assert np.allclose(el.stabilization(stab) @ el.D, 0.0,
                       atol=1e-8 / el.h ** 2)
    assert np.allclose(k, k.T, atol=1e-12 * abs(k).max())
    assert np.linalg.matrix_rank(k) == el.n_dofs - 3


def test_unknown_stabilization():
    el = C1Element(quad_mesh(2), 0, 3)
    with pytest.raises(ValueError, match="stab"):
        el.stabilization("boundary")


def test_r_below_two():
    with pytest.raises(ValueError):
        C1Element(quad_mesh(2), 0, 1)


# ----------------------------------------------------------------------
# exact solutions
# ----------------------------------------------------------------------
def test_sine_squared_derivatives():
    ex = SineSquared()
    rng = np.random.default_rng(0)
    x = rng.random((5, 2))
    eps = 1e-5
    for d in range(2):
        e = np.zeros(2)
        e[d] = eps
        fd = (ex.u(x + e) - ex.u(x - e)) / (2 * eps)
        assert np.allclose(fd, ex.grad(x)[:, d], atol=1e-7)
        fd = (ex.grad(x + e) - ex.grad(x - e)) / (2 * eps)
        assert np.allclose(fd, ex.hess(x)[:, :, d], atol=1e-6)
    # Delta^2 u by finite differences of the Laplacian
    def lap(y):
        return np.trace(ex.hess(y), axis1=1, axis2=2)
    h = 1e-3
    fd = sum(lap(x + s) for s in ([h, 0], [-h, 0], [0, h], [0, -h]))
    fd = (fd - 4 * lap(x)) / h ** 2
    assert np.allclose(fd, ex.f(x), rtol=1e-4, atol=1e-3)
    b = np.array([[0.0, 0.3], [1.0, 0.7], [0.4, 0.0], [0.2, 1.0]])
    assert np.allclose(ex.u(b), 0.0, atol=1e-15)
    assert np.allclose(ex.grad(b), 0.0, atol=1e-14)


def test_polynomial_plate_bilaplacian():
    ex = PolynomialPlate(6, seed=1)
    x = np.random.default_rng(1).random((4, 2))

    def lap(y):
        return np.trace(ex.hess(y), axis1=1, axis2=2)
    h = 1e-3
    fd = sum(lap(x + s) for s in ([h, 0], [-h, 0], [0, h], [0, -h]))
    fd = (fd - 4 * lap(x)) / h ** 2
    assert np.allclose(fd, ex.f(x), rtol=1e-4, atol=1e-3)
    assert np.allclose(PolynomialPlate(3).f(x), 0.0)


# ----------------------------------------------------------------------
# global problem
# ----------------------------------------------------------------------
@pytest.mark.parametrize("stab", ["dofi", "diagonal"])
@pytest.mark.parametrize("r", [2, 3, 4])
@pytest.mark.parametrize("name", list(MESHES))
def test_patch_test(name, r, stab):
    mesh = MESHES[name]()
    exact = PolynomialPlate(degree(r), seed=r)
    sol = solve_plate(mesh, r, PlateProblem(exact), stab=stab)
    rec = compute_c1_errors(sol, exact)
    assert max(rec.h2_rel, rec.h1_rel, rec.l2_rel, rec.vertex_rel) < TOL[r]
    assert sol.info["stab"] == stab


@pytest.mark.parametrize("r", [2, 3, 4])
def test_interpolation_orders(r):
    exact = SineSquared()
    recs = []
    for n in (8, 16):
        mesh = quad_mesh(n)
        g = C1Dofs(mesh, r)
        sol = C1Solution(mesh, r, g, interpolate(mesh, r, exact, g))
        recs.append(compute_c1_errors(sol, exact))
    m = degree(r)
    o2 = np.log2(recs[0].h2_rel / recs[1].h2_rel)
    o0 = np.log2(recs[0].l2_rel / recs[1].l2_rel)
    assert o2 > m - 1 - 0.2
    assert o0 > m + 1 - 0.2


@pytest.mark.parametrize("r", [2, 3])
def test_convergence_on_squares(r):
    exact = SineSquared()
    recs = [compute_c1_errors(solve_plate(quad_mesh(n), r,
                                          PlateProblem(exact)), exact)
            for n in (8, 16, 32)]
    o2 = np.log2(recs[1].h2_rel / recs[2].h2_rel)
    assert o2 > degree(r) - 1 - 0.2
    assert recs[2].h2_rel < recs[1].h2_rel < recs[0].h2_rel


def test_homogeneous_data_for_sine_squared():
    mesh = voronoi_mesh(16, seed=1, lloyd=5)
    g = C1Dofs(mesh, 4)
    u = interpolate(mesh, 4, SineSquared(), g)
    assert np.abs(u[g.boundary_dofs()]).max() < 1e-13


def test_csv_round_trip(tmp_path):
    exact = SineSquared()
    recs = [compute_c1_errors(solve_plate(quad_mesh(n), 3,
                                          PlateProblem(exact)), exact)
            for n in (4, 8)]
    path = tmp_path / "c1.csv"
    write_c1_csv(path, recs)
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert int(rows[1]["n_dofs"]) == recs[1].n_dofs
    assert float(rows[1]["h2_rel"]) == pytest.approx(recs[1].h2_rel)
