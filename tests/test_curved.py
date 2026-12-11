import csv

import numpy as np
import pytest

from vemkit.curved import (
    METHODS,
    CircleArc,
    CurvedElement,
    DiscExact,
    SegmentArc,
    compute_curved_errors,
    disc_mesh,
    fan_rule,
    solve_disc,
    write_curved_csv,
)
from vemkit.local2d import LocalElement
from vemkit.polynomials import ScaledMonomials


@pytest.fixture(scope="module")
def disc():
    return disc_mesh(3)


def boundary_regions(d):
    return [r for r in range(d.mesh.n_region()) if d.curved_faces(r)]


def segments(d):
    m = d.mesh
    return {f: SegmentArc(tuple(m.coords[m.get_face_vrtx(f)[0]]),
                          tuple(m.coords[m.get_face_vrtx(f)[1]]))
            for f in d.arcs}


# ----------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------
def test_disc_mesh(disc):
    m = disc.mesh
    assert m.n_region() == 1 + 12 * 2
    assert len(disc.arcs) == 12
    for f, arc in disc.arcs.items():
        a, b = m.coords[m.get_face_vrtx(f)]
        assert np.allclose(arc.point([0.0, 1.0]), [a, b], atol=1e-14)
        assert np.allclose(np.linalg.norm(arc.point(np.linspace(0, 1, 5)),
                                          axis=1), 1.0)
    assert all(len(disc.curved_faces(r)) == 1
               for r in boundary_regions(disc))
    with pytest.raises(ValueError):
        disc_mesh(0)


def test_arcs():
    arc = CircleArc.through((0, 0), 2.0, (2, 0), (0, 2))
    assert arc.dtheta == pytest.approx(np.pi / 2)
    t = np.linspace(0, 1, 7)
    h = 1e-6
    fd = (arc.point(t + h) - arc.point(t - h)) / (2 * h)
    assert np.allclose(fd, arc.tangent(t), atol=1e-6)
    seg = SegmentArc((0, 0), (1, 2))
    assert np.allclose(seg.tangent(t), [[1, 2]] * len(t))


def test_area_and_perimeter(disc):
    m = disc.mesh
    area = 0.0
    for r in range(m.n_region()):
        if disc.curved_faces(r):
            area += CurvedElement(m, r, 2, disc.arcs).area
        else:
            area += m.get_regn_measure(r)
    assert area == pytest.approx(np.pi, rel=1e-13)
    t, w = np.polynomial.legendre.leggauss(20)
    length = sum(0.5 * w @ np.linalg.norm(a.tangent(0.5 * (t + 1)), axis=1)
                 for a in disc.arcs.values())
    assert length == pytest.approx(2 * np.pi, rel=1e-13)


@pytest.mark.parametrize("deg", [0, 2, 5, 8])
def test_fan_rule_exact_on_polygons(deg):
    v = np.array([[0, 0], [1, 0], [1.2, 0.8], [0.3, 1.1]])
    edges = [SegmentArc(tuple(v[i]), tuple(v[(i + 1) % 4]))
             for i in range(4)]
    x, w = fan_rule(edges, v.mean(axis=0), deg)
    b = ScaledMonomials((0.5, 0.5), 1.0, deg)
    from vemkit.quadrature import polygon_rule
    xr, wr = polygon_rule(v, deg)
    assert np.allclose(w @ b.values(x), wr @ b.values(xr), atol=1e-13)


def test_circular_segment_integrals():
    # half disc: chord from (1,0) to (-1,0) and upper arc
    arc = CircleArc((0.0, 0.0), 1.0, 0.0, np.pi)
    chord = SegmentArc((-1.0, 0.0), (1.0, 0.0))
    x, w = fan_rule([arc, chord], (0.0, 0.3), 10, curved=(0,))
    assert w.sum() == pytest.approx(np.pi / 2, rel=1e-13)
    assert w @ x[:, 1] == pytest.approx(2 / 3, rel=1e-13)
    assert w @ (x[:, 0] ** 2 * x[:, 1] ** 2) == pytest.approx(
        np.pi / 48, rel=1e-12)


# ----------------------------------------------------------------------
# local element
# ----------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_straight_arcs_give_local_element(disc, k):
    segs = segments(disc)
    f = DiscExact().source
    for r in boundary_regions(disc)[:3]:
        ce = CurvedElement(disc.mesh, r, k, segs)
        le = LocalElement(disc.mesh, r, k)
        assert np.allclose(ce.stiffness(), le.stiffness(), atol=1e-10)
        assert np.allclose(ce.load(f), le.load(f), atol=1e-12)
        assert np.allclose(ce.node_coords, le.dofs.node_coords, atol=1e-14)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_curved_element(disc, k):
    r = boundary_regions(disc)[0]
    el = CurvedElement(disc.mesh, r, k, disc.arcs)
    assert el.curved == disc.curved_faces(r)
    # curved nodes on the circle
    for e in el.curved:
        nodes = el.node_coords[el.dofs.edge_node_dofs(e)]
        assert np.allclose(np.linalg.norm(nodes, axis=1), 1.0)
    k_mat = el.stiffness()
    assert np.allclose(k_mat, k_mat.T, atol=1e-12)
    ones = np.ones(el.n_dofs)
    ones[el.dofs.n_nodes:] = el.D[el.dofs.n_nodes:, 0]
    assert np.allclose(k_mat @ ones, 0.0, atol=1e-11)
    assert np.allclose(el.pi_nabla_star @ ones, np.eye(el.n_poly)[0],
                       atol=1e-11)
    assert np.linalg.matrix_rank(k_mat) == el.n_dofs - 1


def test_polynomials_not_in_curved_space(disc):
    # the trace of x on a circular arc is not a polynomial in theta, so
    # Pi^nabla does not reproduce x from its degrees of freedom
    r = boundary_regions(disc)[0]
    el = CurvedElement(disc.mesh, r, 2, disc.arcs)
    c = np.eye(el.n_poly)[1]
    assert np.abs(el.pi_nabla_star @ (el.D @ c) - c).max() > 1e-6


# ----------------------------------------------------------------------
# global problem
# ----------------------------------------------------------------------
def test_exact_solution():
    ex = DiscExact()
    x = np.random.default_rng(0).random((5, 2)) - 0.5
    h = 1e-5
    for d in range(2):
        e = np.zeros(2)
        e[d] = h
        fd = (ex.value(x + e) - ex.value(x - e)) / (2 * h)
        assert np.allclose(fd, ex.gradient(x)[:, d], atol=1e-8)
    h = 1e-3
    lap = sum(ex.value(x + s) for s in ([h, 0], [-h, 0], [0, h], [0, -h]))
    lap = (lap - 4 * ex.value(x)) / h ** 2
    assert np.allclose(-lap, ex.source(x), rtol=1e-5, atol=1e-5)
    th = np.linspace(0, 2 * np.pi, 9)
    assert np.allclose(ex.value(np.column_stack((np.cos(th), np.sin(th)))),
                       0.0, atol=1e-15)


@pytest.mark.parametrize("k", [2, 3])
def test_convergence_curved(k):
    ex = DiscExact()
    recs = [compute_curved_errors(solve_disc(disc_mesh(n), k, ex), ex)
            for n in (4, 8)]
    o1 = np.log(recs[0].h1_rel / recs[1].h1_rel) / np.log(
        recs[0].h_max / recs[1].h_max)
    assert o1 > k - 0.3
    assert recs[1].area == pytest.approx(np.pi, rel=1e-12)


def test_straight_saturates():
    ex = DiscExact()
    d = disc_mesh(3)
    curved = [compute_curved_errors(solve_disc(d, k, ex, "curved"), ex)
              for k in (2, 4)]
    straight = [compute_curved_errors(solve_disc(d, k, ex, "straight"), ex)
                for k in (2, 4)]
    assert curved[1].h1_rel < 0.05 * curved[0].h1_rel
    assert straight[1].l2_rel > 0.5 * straight[0].l2_rel
    assert straight[0].area < np.pi


def test_unknown_method(disc):
    with pytest.raises(ValueError):
        solve_disc(disc, 2, DiscExact(), "isoparametric")
    assert METHODS == ("curved", "straight")


def test_csv_round_trip(tmp_path, disc):
    ex = DiscExact()
    recs = [compute_curved_errors(solve_disc(disc, k, ex, m), ex)
            for k in (1, 2) for m in METHODS]
    path = tmp_path / "c.csv"
    write_curved_csv(path, recs)
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert rows[1]["method"] == "straight"
    assert float(rows[2]["h1_rel"]) == pytest.approx(recs[2].h1_rel)
