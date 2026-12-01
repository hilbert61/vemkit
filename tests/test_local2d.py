from functools import partial

import numpy as np
import pytest
from meshmanager import build_mesh2d
from meshmanager.dual import dual_mesh
from meshmanager.generators import (
    nonconvex_octo_mesh,
    quad_mesh,
    tria_mesh,
    voronoi_mesh,
)
from meshmanager.refine import refine_by_quads

from vemkit.dofs import GlobalDofs, LocalDofs, dof_values
from vemkit.local2d import LocalElement
from vemkit.polynomials import ScaledMonomials, n_poly
from vemkit.quadrature import gauss_lobatto

RNG = np.random.default_rng(11)

MESHES = {
    "triangles": lambda: tria_mesh(2, topology=2),
    "quads": lambda: quad_mesh(2),
    "remapped": lambda: quad_mesh(3, cmap=1, wx=0.1, wy=0.1),
    "voronoi": lambda: voronoi_mesh(8, seed=1, lloyd=2),
    "octagons": lambda: nonconvex_octo_mesh(2),
    "hanging": lambda: refine_by_quads(quad_mesh(2), [0])[0],
    "dual": lambda: dual_mesh(tria_mesh(2)),
}

# the scaled monomials lose accuracy as k grows (conditioning of G and H)
TOL = {1: 1e-13, 2: 1e-12, 3: 1e-11, 4: 1e-9, 5: 1e-7}


def unit_square():
    return build_mesh2d([(0, 0), (1, 0), (1, 1), (0, 1)], [[0, 1, 2, 3]])


# ---------------------------------------------------------------------------
# local degrees of freedom
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", range(1, 6))
def test_local_numbering_matches_cpp(k):
    mesh = voronoi_mesh(8, seed=1)
    for r in range(mesh.n_region()):
        loc = LocalDofs(mesh, r, k)
        n = loc.n_vertex
        assert loc.n_dofs == k * n + (k - 1) * k // 2
        for e in range(n):
            # ilV of VEM_Region::set_face_dofs
            ilv = [e] + [n + e * (k - 1) + q for q in range(k - 1)] \
                + [(e + 1) % n]
            assert loc.edge_dofs(e).tolist() == ilv
        assert loc.interior_dofs().tolist() == \
            list(range(k * n, k * n + n_poly(k - 2)))


def test_node_coordinates_are_gauss_lobatto_points():
    mesh = quad_mesh(1)
    loc = LocalDofs(mesh, 0, 3)
    s, _ = gauss_lobatto(4)
    v = loc.vertex_coords
    for e in range(4):
        p0, p1 = v[e], v[(e + 1) % 4]
        pts, w, _ = loc.edge_rule(e)
        assert np.allclose(pts, p0 + s[:, None] * (p1 - p0))
        assert w.sum() == pytest.approx(np.linalg.norm(p1 - p0))
        assert np.allclose(loc.node_coords[loc.edge_node_dofs(e)],
                           pts[1:-1])


def test_vertices_follow_faces():
    mesh = voronoi_mesh(10, seed=2)
    for r in range(mesh.n_region()):
        loc = LocalDofs(mesh, r, 2)
        for e, f in enumerate(loc.faces):
            v0, v1 = mesh.face_vrtx(int(f), 0), mesh.face_vrtx(int(f), 1)
            first = v0 if mesh.ok_regn_face(r, e) else v1
            assert loc.vertices[e] == first


# ---------------------------------------------------------------------------
# global degrees of freedom
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("name", ["voronoi", "remapped", "hanging"])
def test_global_numbering(name, k):
    mesh = MESHES[name]()
    g = GlobalDofs(mesh, k)
    nv, nf, nr = mesh.n_vertex(), mesh.n_face(), mesh.n_region()
    assert g.n_dofs == nv + (k - 1) * nf + nr * k * (k - 1) // 2
    used = np.zeros(g.n_dofs, dtype=int)
    nodes = g.node_coords
    for r in range(nr):
        loc = LocalDofs(mesh, r, k)
        l2g = g.local_to_global(r)
        assert len(set(l2g.tolist())) == loc.n_dofs
        used[l2g] += 1
        # same physical node from every cell sharing it
        assert np.allclose(nodes[l2g[:loc.n_nodes]], loc.node_coords,
                           atol=1e-14)
        for a in range(loc.n_interior):
            assert l2g[loc.n_nodes + a] == nv + (k - 1) * nf + nr * a + r
    assert np.all(used > 0)
    # vem_set_gdof: level q of face F
    for f in range(nf):
        for q in range(1, k):
            assert g.edge_node(f, q) == nv + nf * (q - 1) + f


@pytest.mark.parametrize("k", [1, 2, 3])
def test_boundary_dofs(k):
    mesh = quad_mesh(3, cmap=1, wx=0.1, wy=0.1)
    g = GlobalDofs(mesh, k)
    b = g.boundary_dofs()
    x = g.node_coords
    on = np.isclose(x, 0, atol=1e-13) | np.isclose(x, 1, atol=1e-13)
    assert b.tolist() == np.flatnonzero(on.any(axis=1)).tolist()


# ---------------------------------------------------------------------------
# local element
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", range(1, 6))
@pytest.mark.parametrize("name", MESHES)
def test_projections(name, k):
    mesh = MESHES[name]()
    tol = TOL[k]
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, k)
        npl, ndf = el.n_poly, el.n_dofs
        assert el.D.shape == (ndf, npl) and el.B.shape == (npl, ndf)
        eye = np.eye(npl)
        # G = B D, against the direct polygon integrals
        assert np.allclose(el.G, el.G_exact, rtol=tol,
                           atol=tol * np.abs(el.G).max())
        # polynomial reproduction
        assert np.abs(el.pi_nabla_star @ el.D - eye).max() < tol
        assert np.abs(el.pi_zero_star @ el.D - eye).max() < tol
        # projections are projections
        assert np.allclose(el.pi_nabla @ el.pi_nabla, el.pi_nabla,
                           atol=tol * 10)
        # constant condition
        v = RNG.normal(size=ndf)
        row = el.B[0]
        assert row @ (el.pi_nabla @ v) == pytest.approx(row @ v, abs=tol)
        # enhancement: moments of Pi0 v
        mom = el.H @ (el.pi_zero_star @ v)
        ni = n_poly(k - 2)
        assert np.allclose(mom[:ni], el.area * v[el.dofs.interior_dofs()],
                           atol=tol * el.area * 10)
        assert np.allclose(mom[ni:], (el.H @ el.pi_nabla_star @ v)[ni:],
                           atol=tol * el.area * 10)


def test_energy_identity_of_the_projection():
    # a(Pi v, q) = a(v, q) on the gradients: B[1:] v = G[1:] Pi* v
    mesh = voronoi_mesh(8, seed=3)
    for r in range(mesh.n_region()):
        el = LocalElement(mesh, r, 3)
        v = RNG.normal(size=el.n_dofs)
        assert np.allclose(el.B[1:] @ v, el.G[1:] @ el.pi_nabla_star @ v,
                           atol=1e-11)


def test_dof_values_of_polynomials():
    mesh = voronoi_mesh(8, seed=4)
    for k in (1, 2, 3, 4):
        for r in range(mesh.n_region()):
            el = LocalElement(mesh, r, k)
            c = RNG.normal(size=el.n_poly)
            vals = dof_values(partial(el.basis.evaluate, c), mesh, r, k)
            assert np.allclose(vals, el.D @ c, rtol=1e-12, atol=1e-12)


def test_unit_square_k2_book_example():
    # book, Section 4.2, eq:square-k2-dofs and eq:square-k2-kernel
    el = LocalElement(unit_square(), 0, 2)
    assert el.dofs.vertex_coords.tolist() == [[0, 0], [1, 0], [1, 1],
                                               [0, 1]]
    assert np.allclose(el.dofs.node_coords[4:],
                       [[0.5, 0], [1, 0.5], [0.5, 1], [0, 0.5]])
    # kernel of Pi^nabla_2 = kernel of B
    s = np.linalg.svd(el.B, compute_uv=False)
    assert np.sum(s > 1e-12) == 6
    for vert in ([1, 1, 1, 1], [-1, 1, 1, -1], [-1, -1, 1, 1]):
        v = np.zeros(9)
        v[:4] = vert
        v[4:8] = [-(vert[i] + vert[(i + 1) % 4]) / 4 for i in range(4)]
        assert np.allclose(el.B @ v, 0, atol=1e-14)
        assert np.allclose(el.pi_nabla @ v, 0, atol=1e-14)
    hourglass = np.zeros(9)
    hourglass[:4] = [1, -1, 1, -1]
    assert not np.allclose(el.B @ hourglass, 0)


def test_unit_square_k1_projection_formula():
    # book, eq:square-projection: Pi phi_1 = 3/4 - (x + y)/2
    el = LocalElement(unit_square(), 0, 1)
    coef = el.pi_nabla_star[:, 0]
    m = ScaledMonomials(el.basis.center, el.basis.h, 1)
    x = RNG.uniform(size=(5, 2))
    assert np.allclose(m.evaluate(coef, x), 0.75 - x.sum(axis=1) / 2)


def test_boundary_mean_option():
    mesh = voronoi_mesh(10, seed=5)
    for r in range(mesh.n_region()):
        a = LocalElement(mesh, r, 1)
        b = LocalElement(mesh, r, 1, constant="boundary_mean")
        assert abs(b.B[0].sum() - 1) < 1e-14
        # same gradient of the projection, different constants
        assert np.allclose(a.pi_nabla_star[1:], b.pi_nabla_star[1:],
                           atol=1e-13)
        assert np.abs(b.pi_nabla_star @ b.D - np.eye(3)).max() < 1e-13
    with pytest.raises(ValueError, match="k = 1"):
        LocalElement(mesh, 0, 2, constant="boundary_mean")
    with pytest.raises(ValueError, match="constant"):
        LocalElement(mesh, 0, 1, constant="other")
    with pytest.raises(ValueError, match="degree"):
        LocalDofs(mesh, 0, 0)
