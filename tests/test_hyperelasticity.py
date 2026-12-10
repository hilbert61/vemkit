"""Tests of ``vemkit.hyperelasticity`` (book, Chapter 21, Step 15a)."""

import numpy as np
import pytest
from meshmanager.dual import dual_mesh
from meshmanager.generators import (
    nonconvex_octo_mesh,
    quad_mesh,
    tria_mesh,
    voronoi_mesh,
)

from vemkit.elasticity import ElasticLocalElement
from vemkit.hyperelasticity import (
    STABILIZATIONS,
    HyperelasticLocalElement,
    NeoHookean,
)

RNG = np.random.default_rng(21)

MESHES = {
    "triangles": lambda: tria_mesh(2, topology=2),
    "quads": lambda: quad_mesh(2),
    "remapped": lambda: quad_mesh(3, cmap=1, wx=0.1, wy=0.1),
    "voronoi": lambda: voronoi_mesh(8, seed=1, lloyd=2),
    "octagons": lambda: nonconvex_octo_mesh(2),
    "dual": lambda: dual_mesh(tria_mesh(2)),
}
LAM, MU = 3.0, 0.7
MAT = NeoHookean(LAM, MU)


def _elements(stab="shear"):
    for name, make in MESHES.items():
        mesh = make()
        for r in (0, mesh.n_region() // 2, mesh.n_region() - 1):
            yield name, HyperelasticLocalElement(mesh, r, MAT, stab)


def _random_state(el, size=0.15):
    """Displacement with gradients of order ``size`` and J_E, det F_E
    bounded away from zero."""
    e = np.roll(el.X, -1, axis=0) - el.X
    hmin = np.min(np.hypot(e[:, 0], e[:, 1]))
    while True:
        u = size * hmin * RNG.standard_normal(el.n_dofs)
        if (el.volume_ratio(u) > 0.5
                and np.linalg.det(el.deformation_gradient(u)) > 0.5):
            return u


def _random_F(size=0.3):  # noqa: N802
    while True:
        f = np.eye(2) + size * RNG.standard_normal((2, 2))
        if np.linalg.det(f) > 0.5:
            return f


def _fd_gradient(fun, x, h=1e-6):
    g = np.zeros(x.size)
    for i in range(x.size):
        e = np.zeros(x.size)
        e[i] = h
        g[i] = (fun(x + e) - fun(x - e)) / (2.0 * h)
    return g


def _fd_jacobian(fun, x, h=1e-6):
    cols = []
    for i in range(x.size):
        e = np.zeros(x.size)
        e[i] = h
        cols.append((fun(x + e) - fun(x - e)) / (2.0 * h))
    return np.column_stack(cols)


# ---------------------------------------------------------------- material
@pytest.mark.parametrize("part", ["shear", "full"])
def test_material_stress_is_gradient_of_energy(part):
    for _ in range(5):
        f = _random_F()
        if part == "shear":
            w, p = MAT.shear_energy, MAT.shear_stress
        else:
            w, p = MAT.energy, MAT.stress
        g = _fd_gradient(lambda x, w=w: w(x.reshape(2, 2)), f.reshape(-1))
        assert np.allclose(g, p(f).reshape(-1), rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("part", ["shear", "full"])
def test_material_tangent_is_jacobian_of_stress(part):
    for _ in range(5):
        f = _random_F()
        if part == "shear":
            p, a = MAT.shear_stress, MAT.shear_tangent
        else:
            p, a = MAT.stress, MAT.tangent
        jac = _fd_jacobian(lambda x, p=p: p(x.reshape(2, 2)).reshape(-1),
                           f.reshape(-1))
        assert np.allclose(jac, a(f).reshape(4, 4), rtol=1e-6,
                           atol=1e-7)


def test_material_small_strain_limit():
    """At F = I the tangent is the linear elastic tensor."""
    a = MAT.tangent(np.eye(2))
    eye = np.eye(2)
    c = (LAM * np.einsum("ij,kl->ijkl", eye, eye)
         + MU * (np.einsum("ik,jl->ijkl", eye, eye)
                 + np.einsum("il,jk->ijkl", eye, eye)))
    assert np.allclose(a, c)
    assert MAT.energy(np.eye(2)) == 0.0
    assert np.allclose(MAT.stress(np.eye(2)), 0.0)


def test_material_rejects_inverted_states():
    with pytest.raises(ValueError):
        MAT.stress(np.diag([1.0, -1.0]))
    with pytest.raises(ValueError):
        MAT.vol_energy(0.0)
    with pytest.raises(ValueError):
        NeoHookean(1.0, 0.0)


# ------------------------------------------------------------ kinematics
def test_projection_reproduces_linear_fields():
    for _, el in _elements():
        p = el.P
        assert np.allclose(p @ p, p, atol=1e-12)
        for f in (lambda x: 1.0 + 0 * x[:, 0], lambda x: x[:, 0],
                  lambda x: x[:, 1]):
            v = f(el.X)
            assert np.allclose(p @ v, v, atol=1e-12)


def test_affine_deformation_is_exact():
    """Affine fields: F_E = F0, J_E = det F0, no stabilization."""
    for _, el in _elements():
        f0 = _random_F()
        c = RNG.standard_normal(2)
        x = el.X @ (f0 - np.eye(2)).T + c
        u = x.T.reshape(-1)
        assert np.allclose(el.deformation_gradient(u), f0, atol=1e-12)
        assert np.isclose(el.volume_ratio(u), np.linalg.det(f0),
                          rtol=1e-12)
        assert np.allclose(el.S @ u, 0.0, atol=1e-11)


def test_volume_ratio_linearization_is_projected_divergence():
    for _, el in _elements():
        g = el._area_gradient(np.zeros(el.n_dofs))
        div = el.B[0] + el.B[3]           # trace of Pi^0_0 grad
        assert np.allclose(g, div, atol=1e-12)


def test_rejects_unknown_stabilization():
    mesh = quad_mesh(2)
    with pytest.raises(ValueError):
        HyperelasticLocalElement(mesh, 0, MAT, "dofi")


# ----------------------------------------------- energy, residual, tangent
@pytest.mark.parametrize("stab", STABILIZATIONS)
def test_residual_is_gradient_of_energy(stab):
    for _, el in _elements(stab):
        u = _random_state(el)
        uf = _random_state(el, 0.05)
        g = _fd_gradient(lambda x, el=el, uf=uf: el.energy(x, uf), u)
        r = el.residual(u, uf)
        assert np.allclose(g, r, rtol=1e-6,
                           atol=1e-7 * max(1.0, np.abs(r).max()))


@pytest.mark.parametrize("stab", STABILIZATIONS)
def test_tangent_is_jacobian_of_residual(stab):
    for _, el in _elements(stab):
        u = _random_state(el)
        uf = _random_state(el, 0.05)
        jac = _fd_jacobian(lambda x, el=el, uf=uf: el.residual(x, uf), u)
        k = el.tangent(u, uf)
        assert np.allclose(k, k.T, atol=1e-10)
        assert np.allclose(jac, k, rtol=1e-6,
                           atol=1e-6 * max(1.0, np.abs(k).max()))


def test_reference_state_is_stress_free():
    for stab in STABILIZATIONS:
        for _, el in _elements(stab):
            z = np.zeros(el.n_dofs)
            assert el.energy(z) == 0.0
            assert np.allclose(el.residual(z), 0.0, atol=1e-14)


def test_tangent_at_rest_matches_split_form_of_chapter20():
    """k = 1: consistency and volumetric parts equal the split form."""
    for name, el in _elements("none"):
        lin = ElasticLocalElement(el.mesh, el.region, 1, LAM, MU)
        k_lin = lin.stiffness("split", tau=0.0)
        assert np.allclose(el.tangent(np.zeros(el.n_dofs)), k_lin,
                           atol=1e-10), name


def test_stabilization_scalings():
    mesh = voronoi_mesh(8, seed=1, lloyd=2)
    el = {s: HyperelasticLocalElement(mesh, 3, MAT, s)
          for s in STABILIZATIONS}
    assert el["initial"].alpha() == 2.0 * MU + LAM
    assert el["shear"].alpha() == MU
    assert el["none"].alpha() == 0.0
    # trace at rest: (6 mu + 2 lam) / 4
    assert np.isclose(el["trace"].alpha(), 1.5 * MU + 0.5 * LAM)
    u = _random_state(el["trace"])
    assert el["trace"].alpha(u) != el["trace"].alpha()
    assert el["shear"].alpha(u) == MU


# --------------------------------------------------------------- objectivity
@pytest.mark.parametrize("stab", STABILIZATIONS)
def test_energy_invariant_under_superposed_rotation(stab):
    """Book, Remark 21.4: u* = Q u + (Q - I) X + c."""
    for _, el in _elements(stab):
        u = _random_state(el)
        uf = _random_state(el, 0.05)
        t = RNG.uniform(0.0, 2.0 * np.pi)
        q = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        c = RNG.standard_normal(2)

        def rotate(v, el=el, q=q, c=c):
            x = el.X + v.reshape(2, -1).T
            return (x @ q.T + c - el.X).T.reshape(-1)

        e0 = el.energy(u, uf)
        e1 = el.energy(rotate(u), rotate(uf))
        assert np.isclose(e0, e1, rtol=1e-10, atol=1e-12)
        f0 = el.deformation_gradient(u)
        assert np.allclose(el.deformation_gradient(rotate(u)), q @ f0,
                           atol=1e-12)


# ------------------------------------------------- global solver (15b)
import scipy.sparse.linalg as spla  # noqa: E402

from vemkit.assembly import neumann_load  # noqa: E402
from vemkit.dofs import GlobalDofs  # noqa: E402
from vemkit.hyperelasticity import (  # noqa: E402
    HyperelasticProblem,
    _assemble,
    _element_maps,
    solve_hyperelastic,
)
from vemkit.solve import dirichlet_dofs  # noqa: E402

GLOBAL_MESHES = {
    "quads": lambda: quad_mesh(4, cmap=1, wx=0.1, wy=0.1),
    "voronoi": lambda: voronoi_mesh(30, seed=3, lloyd=5),
    "octagons": lambda: nonconvex_octo_mesh(2),
}
F0 = np.array([[1.15, 0.2], [-0.1, 0.9]])


def _affine(x):
    return np.asarray(x) @ (F0 - np.eye(2)).T


@pytest.mark.parametrize("stab", ["initial", "shear", "trace"])
@pytest.mark.parametrize("name", GLOBAL_MESHES)
def test_global_patch_test_dirichlet(name, stab):
    """Homogeneous deformation imposed on the whole boundary."""
    mesh = GLOBAL_MESHES[name]()
    pb = HyperelasticProblem(MAT, g_dirichlet=_affine)
    sol = solve_hyperelastic(mesh, pb, stab=stab, n_steps=3)
    assert np.allclose(sol.vertex_values(), _affine(mesh.coords),
                       atol=1e-10)


@pytest.mark.parametrize("name", GLOBAL_MESHES)
def test_global_patch_test_traction(name):
    """Clamped-affine side x = 0, nominal traction P(F0) n elsewhere."""
    mesh = GLOBAL_MESHES[name]()
    p0 = MAT.stress(F0)
    pb = HyperelasticProblem(
        MAT, g_dirichlet=_affine,
        traction=lambda x, nor: np.tile(p0 @ np.asarray(nor), (len(x), 1)),
        dirichlet=lambda m: m[:, 0] < 1e-12)
    sol = solve_hyperelastic(mesh, pb, stab="shear", n_steps=4)
    assert np.allclose(sol.vertex_values(), _affine(mesh.coords),
                       atol=1e-9)


def _cantilever(load):
    """Unit square clamped at x = 0, vertical traction at x = 1."""
    return HyperelasticProblem(
        MAT,
        traction=lambda x, nor: (np.tile([0.0, load], (len(x), 1))
                                 if nor[0] > 0.99 else
                                 np.zeros((len(x), 2))),
        dirichlet=lambda m: m[:, 0] < 1e-12)


@pytest.mark.parametrize("stab", ["initial", "shear", "trace"])
def test_newton_converges_quadratically(stab):
    mesh = voronoi_mesh(30, seed=3, lloyd=5)
    sol = solve_hyperelastic(mesh, _cantilever(0.4), stab=stab, n_steps=2)
    for step in sol.steps:
        e = np.array(step["residuals"]) / step["reference"]
        assert step["iterations"] <= 12
        for a, b in zip(e[:-1], e[1:], strict=False):
            if a < 1e-2 and b > 1e-13:
                assert b <= 10.0 * a ** 2


def _linear(mesh, load):
    """Linear solution with the tangent at rest (stab = "shear")."""
    pb = _cantilever(load)
    els, maps = _element_maps(mesh, MAT, "shear")
    nv = mesh.n_vertex()
    n = 2 * nv
    _, k = _assemble(els, maps, np.zeros(n), np.zeros(n), n)
    gd = GlobalDofs(mesh, 1)
    rhs = np.zeros(n)
    nf = pb.neumann_faces(mesh)
    for c in range(2):
        rhs[c * nv:(c + 1) * nv] = neumann_load(
            mesh, gd, nf, lambda x, nor, c=c: pb.traction(x, nor)[:, c])
    nodes = dirichlet_dofs(gd, pb.dirichlet_faces(mesh))
    free = np.setdiff1d(np.arange(n), np.concatenate([nodes, nodes + nv]))
    u = np.zeros(n)
    u[free] = spla.spsolve(k[free][:, free].tocsc(), rhs[free])
    return u


def test_small_load_agrees_with_linear_problem():
    """u(t) - u_lin(t) = O(t^2); the tangent at rest is the k = 1 split
    form of Chapter 20 plus the stabilization (book Section 21.3)."""
    mesh = voronoi_mesh(30, seed=3, lloyd=5)
    errs = []
    for load in (1e-2, 5e-3):
        sol = solve_hyperelastic(mesh, _cantilever(load), stab="shear",
                                 n_steps=1)
        errs.append(np.linalg.norm(sol.u - _linear(mesh, load)))
    assert 3.5 < errs[0] / errs[1] < 4.5


@pytest.mark.parametrize("stab", ["initial", "shear"])
def test_solution_independent_of_load_steps(stab):
    """Hyperelastic, fixed scaling: path independent."""
    mesh = voronoi_mesh(30, seed=3, lloyd=5)
    a = solve_hyperelastic(mesh, _cantilever(0.4), stab=stab, n_steps=1)
    b = solve_hyperelastic(mesh, _cantilever(0.4), stab=stab, n_steps=5)
    assert np.allclose(a.u, b.u, atol=1e-9)
    assert len(b.newton_iterations) == 5


def test_solver_errors():
    mesh = quad_mesh(3)
    with pytest.raises(ValueError):
        solve_hyperelastic(mesh, HyperelasticProblem(
            MAT, dirichlet=lambda m: np.zeros(len(m), dtype=bool)))
    with pytest.raises(RuntimeError):
        solve_hyperelastic(mesh, _cantilever(5.0), n_steps=1, max_iter=1)


def test_increment_criterion():
    """Same solution as the residual test; stops no later."""
    mesh = voronoi_mesh(30, seed=3, lloyd=5)
    a = solve_hyperelastic(mesh, _cantilever(0.4), n_steps=2)
    b = solve_hyperelastic(mesh, _cantilever(0.4), n_steps=2,
                           criterion="increment")
    assert np.allclose(a.u, b.u, atol=1e-8)
    assert sum(b.newton_iterations) <= sum(a.newton_iterations)
    assert all(len(s["increments"]) == s["iterations"] for s in b.steps)
    assert b.info["criterion"] == "increment"
    with pytest.raises(ValueError):
        solve_hyperelastic(mesh, _cantilever(0.4), criterion="energy")
