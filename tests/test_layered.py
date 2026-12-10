import numpy as np
import pytest
from meshmanager.generators import layered_quad_mesh, layered_voronoi_mesh

from vemkit.elliptic import solve_elliptic
from vemkit.errors import compute_errors
from vemkit.layered import (
    layer_energy_errors,
    layer_index,
    layered_interfaces,
    layered_problem,
    layered_sine_solution,
    layered_tensor,
    weighted_energy_error,
)
from vemkit.problems import EllipticProblem, Solution
from vemkit.quadrature import region_rule

KAPPA = [1.0, 1e4, 1.0, 1e4]


def meshes():
    return [layered_voronoi_mesh(12, 4, seed=3, lloyd=5),
            layered_quad_mesh(8, 4, perturb=0.3, seed=1)]


def test_interfaces_and_index():
    assert layered_interfaces(4) == pytest.approx([0, .25, .5, .75, 1])
    assert layered_interfaces(2, [0.3]) == pytest.approx([0, 0.3, 1])
    with pytest.raises(ValueError):
        layered_interfaces(0)
    with pytest.raises(ValueError):
        layered_interfaces(3, [0.6, 0.2])
    yl = layered_interfaces(4)
    x = np.array([[0.5, 0.1], [0.5, 0.3], [0.5, 0.6], [0.5, 0.9],
                  [0.5, 0.25]])
    assert list(layer_index(x, yl)) == [0, 1, 2, 3, 1]


def test_tensor_values_and_flags():
    t = layered_tensor(KAPPA)
    x = np.array([[0.2, 0.1], [0.2, 0.4], [0.2, 0.7], [0.2, 0.95]])
    v = t.value(x)
    assert v[:, 0, 0] == pytest.approx(KAPPA)
    assert v[:, 1, 1] == pytest.approx(KAPPA)
    assert np.all(v[:, 0, 1] == 0.0)
    assert np.all(t.divergence(x) == 0.0)
    with pytest.raises(ValueError):
        layered_tensor([1.0, 0.0])
    # on aligned meshes the tensor is constant on each cell and equal to
    # the value of the layer flag of the cell
    for m in meshes():
        for r in range(m.n_region()):
            xq, _ = region_rule(m, r, 6)
            assert np.all(t.value(xq)[:, 0, 0] == KAPPA[m.get_fR(r)])


def test_sine_solution_interfaces_and_source():
    u = layered_sine_solution(KAPPA)
    xs = np.linspace(0.05, 0.95, 7)
    for y in (0.25, 0.5, 0.75):
        lo = np.column_stack((xs, np.full_like(xs, y - 1e-9)))
        hi = np.column_stack((xs, np.full_like(xs, y + 1e-9)))
        assert np.abs(u.value(lo)).max() < 1e-7
        assert np.abs(u.value(hi)).max() < 1e-7
        klo = layered_tensor(KAPPA).value(lo)[:, 1, 1]
        khi = layered_tensor(KAPPA).value(hi)[:, 1, 1]
        flo = klo * u.gradient(lo)[:, 1]
        fhi = khi * u.gradient(hi)[:, 1]
        assert flo == pytest.approx(fhi, rel=1e-8)
    pb = layered_problem(KAPPA)
    x = np.random.default_rng(0).uniform(0.01, 0.99, (50, 2))
    f = 17.0 * np.pi ** 2 * np.sin(np.pi * x[:, 0]) * np.sin(4 * np.pi
                                                             * x[:, 1])
    assert pb.f(x) == pytest.approx(f, rel=1e-12, abs=1e-12)


def test_sine_solution_derivatives():
    u = layered_sine_solution([2.0, 5.0, 3.0])
    rng = np.random.default_rng(1)
    # points away from the interfaces 1/3 and 2/3
    x = np.column_stack((rng.uniform(0.05, 0.95, 20),
                         rng.choice([0.15, 0.5, 0.85], 20)))
    h = 1e-6
    for i in range(2):
        e = np.zeros(2)
        e[i] = h
        fd = (u.value(x + e) - u.value(x - e)) / (2 * h)
        assert u.gradient(x)[:, i] == pytest.approx(fd, rel=1e-6,
                                                    abs=1e-8)
        fdg = (u.gradient(x + e) - u.gradient(x - e)) / (2 * h)
        assert u.hessian(x)[:, :, i] == pytest.approx(fdg, rel=1e-5,
                                                      abs=1e-6)


def piecewise_linear(kappa):
    """u = x + int_0^y ds / kappa(s): continuous, flux kappa du/dy = 1."""
    kap = np.asarray(kappa, dtype=float)
    yl = layered_interfaces(kap.size)
    base = np.concatenate(([0.0], np.cumsum(np.diff(yl) / kap)))

    def value(x):
        x = np.asarray(x, dtype=float)
        j = layer_index(x, yl)
        return x[:, 0] + base[j] + (x[:, 1] - yl[j]) / kap[j]

    def gradient(x):
        x = np.asarray(x, dtype=float)
        j = layer_index(x, yl)
        return np.column_stack((np.ones(len(x)), 1.0 / kap[j]))

    return Solution("piecewise linear", value, gradient,
                    lambda x: np.zeros((len(np.asarray(x)), 2, 2)))


@pytest.mark.parametrize("scaling", ["trace", "none"])
@pytest.mark.parametrize("k", [1, 2])
def test_patch_test_piecewise_linear(k, scaling):
    for m in meshes():
        pb = EllipticProblem(piecewise_linear(KAPPA),
                             diffusion=layered_tensor(KAPPA))
        s = solve_elliptic(m, k, pb, stab_scaling=scaling)
        e, _ = weighted_energy_error(s, pb.exact, pb.diffusion)
        assert e < 1e-10
        assert np.abs(s.vertex_values()
                      - pb.exact.value(m.coords)).max() < 1e-10


def test_weighted_error_reduces_to_energy_error():
    m = meshes()[0]
    pb = layered_problem([1.0] * 4)
    s = solve_elliptic(m, 2, pb)
    rec = compute_errors(s, pb.exact)
    e, rel = weighted_energy_error(s, pb.exact, pb.diffusion)
    assert e == pytest.approx(rec.h1_abs, rel=1e-12)
    assert rel == pytest.approx(rec.h1_rel, rel=1e-12)
    lay = layer_energy_errors(s, pb.exact)
    assert lay.shape == (4,)
    assert np.all(lay > 0.0)


def test_common_factor_in_kappa():
    """With the scaled stabilization, multiplying all the permeabilities
    by a common factor divides u and u_h by it; relative errors are
    unchanged."""
    m = meshes()[0]
    out = []
    for c in (1.0, 100.0):
        v = [c * a for a in KAPPA]
        pb = layered_problem(v)
        s = solve_elliptic(m, 2, pb)
        out.append((weighted_energy_error(s, pb.exact, pb.diffusion)[1],
                    layer_energy_errors(s, pb.exact)))
    assert out[0][0] == pytest.approx(out[1][0], rel=1e-8)
    assert out[0][1] == pytest.approx(out[1][1], rel=1e-8)


def test_layer_errors_and_contrast():
    """Scaled stabilization: the relative error of every layer is nearly
    independent of the contrast; unscaled: it grows in the layers with
    the large permeability (Voronoi mesh, k = 2)."""
    m = layered_voronoi_mesh(30, 4, seed=2, lloyd=10)
    ref = layer_energy_errors(solve_elliptic(m, 2, layered_problem(
        [1.0] * 4)), layered_sine_solution([1.0] * 4))
    pb = layered_problem(KAPPA)
    scaled = layer_energy_errors(solve_elliptic(m, 2, pb), pb.exact)
    unscaled = layer_energy_errors(
        solve_elliptic(m, 2, pb, stab_scaling="none"), pb.exact)
    assert scaled == pytest.approx(ref, rel=0.2)
    assert unscaled[[0, 2]] == pytest.approx(scaled[[0, 2]], rel=0.05)
    assert np.all(unscaled[[1, 3]] > 2.0 * scaled[[1, 3]])


def test_convergence_rate():
    errs, ns = [], []
    for n in (8, 16):
        m = layered_quad_mesh(n, 4, perturb=0.2, seed=4)
        pb = layered_problem(KAPPA)
        s = solve_elliptic(m, 2, pb)
        errs.append(weighted_energy_error(s, pb.exact, pb.diffusion)[1])
        ns.append(n)
    rate = np.log(errs[0] / errs[1]) / np.log(ns[1] / ns[0])
    assert rate > 1.8


def test_layer_errors_need_flags():
    from meshmanager.generators import quad_mesh
    m = quad_mesh(4)
    pb = layered_problem([1.0])
    s = solve_elliptic(m, 1, pb)
    with pytest.raises(ValueError):
        layer_energy_errors(s, pb.exact)
