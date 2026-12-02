import numpy as np
import pytest

from vemkit.coefficients import (
    PBLM_FLAGS,
    PERM_FLAGS,
    constant_scalar,
    constant_tensor,
    constant_vector,
    identity_tensor,
    permeability,
    reaction,
    velocity,
)

RNG = np.random.default_rng(3)
POINTS = RNG.random((15, 2))


def fd_divergence(func, x, h=1e-6):
    """Divergence of the columns of a tensor or of a vector field."""
    out = 0.0
    for i in range(2):
        e = np.zeros(2)
        e[i] = h
        out = out + (func(x + e)[:, i] - func(x - e)[:, i]) / (2 * h)
    return out


@pytest.mark.parametrize("flag", sorted(PERM_FLAGS))
def test_tensors(flag):
    k = permeability(flag, kxx=2.0, kyy=0.5, kxy=0.3, alpha=30.0)
    v = k.value(POINTS)
    assert v.shape == (len(POINTS), 2, 2)
    assert np.allclose(v, v.transpose(0, 2, 1))
    assert np.all(np.linalg.eigvalsh(v) > 0)
    d = k.divergence(POINTS)
    assert d.shape == (len(POINTS), 2)
    ref = fd_divergence(k.value, POINTS)
    assert np.allclose(d, ref, atol=1e-6 * (1 + np.abs(ref).max()))
    assert np.allclose(k.trace(POINTS), v[:, 0, 0] + v[:, 1, 1])
    assert k.constant == (flag in (0, 1))


def test_rotated_tensor():
    k = permeability(1, kxx=4.0, kyy=1.0, alpha=30.0)
    m = k.value(POINTS[:1])[0]
    w, vec = np.linalg.eigh(m)
    assert np.allclose(w, [1.0, 4.0])
    # principal direction of kxx rotated counterclockwise by 30 degrees
    a = np.deg2rad(30.0)
    assert np.isclose(abs(vec[:, 1] @ [np.cos(a), np.sin(a)]), 1.0)
    assert np.allclose(permeability(1, 4.0, 1.0, alpha=0.0)
                       .value(POINTS[:1])[0], np.diag([4.0, 1.0]))


def test_constant_fields_and_errors():
    assert np.allclose(identity_tensor().value(POINTS), np.eye(2))
    with pytest.raises(ValueError):
        constant_tensor([[1, 2], [2, 1]])         # indefinite
    with pytest.raises(ValueError):
        constant_tensor([[1, 0.1], [0.2, 1]])     # not symmetric
    with pytest.raises(ValueError):
        permeability(3)                           # two-zone, not ported
    with pytest.raises(ValueError):
        permeability(1, kxx=-1.0)
    b = constant_vector([1.0, -2.0])
    assert np.allclose(b.value(POINTS), [1.0, -2.0])
    assert np.allclose(constant_scalar(2.5).value(POINTS), 2.5)


@pytest.mark.parametrize("flag", sorted(PBLM_FLAGS))
def test_velocity_and_reaction(flag):
    b = velocity(flag, vx=0.7, vy=-1.1)
    assert b.value(POINTS).shape == (len(POINTS), 2)
    assert np.allclose(b.divergence(POINTS),
                       fd_divergence(b.value, POINTS), atol=1e-6)
    c = reaction(flag, c=2.0)
    assert c.value(POINTS).shape == (len(POINTS),)
    with pytest.raises(ValueError):
        velocity(1)
    with pytest.raises(ValueError):
        reaction(1)
