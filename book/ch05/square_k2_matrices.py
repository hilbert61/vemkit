"""Chapter 5, worked example: local matrices on the unit square, k = 2.

The element is the unit square with vertices numbered counterclockwise
from the origin; the degrees of freedom are the four vertex values, the
four edge midpoint values (bottom, right, top, left edges) and the
scaled mean value, as in Section 4.2 of the book. The scaled monomials
are centred at (1/2, 1/2) with h = sqrt(2) and ordered as
1, xi, eta, xi^2, xi eta, eta^2.

The script computes the matrices D, B, G, H, C, Pi-nabla-star,
Pi-zero-star and the local stiffness matrix with vemkit, converts them
to exact numbers (rationals and rational multiples of sqrt(2)), checks
the identities G = B D, C D = H, Pi* D = I, and writes the result to
book/ch05/output/square_k2.txt. Requires SymPy.
"""

from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp
from meshmanager.generators import quad_mesh

from vemkit.local2d import LocalElement

OUT = Path(__file__).parent / "output" / "square_k2.txt"
SQRT2 = sp.sqrt(2)


def exact(x, max_den=10000):
    """Exact form of x: rational or rational times sqrt(2)."""
    for scale, factor in ((1.0, 1), (np.sqrt(2.0), SQRT2)):
        q = Fraction(x / scale).limit_denominator(max_den)
        if abs(float(q) * scale - x) < 1e-12 * max(1.0, abs(x)):
            return sp.Rational(q.numerator, q.denominator) * factor
    raise ValueError(f"no exact form for {x!r}")


def exact_matrix(a):
    """SymPy matrix with the exact entries of a."""
    return sp.Matrix(a.shape[0], a.shape[1],
                     lambda i, j: exact(float(a[i, j])))


def main():
    """Compute, check and write the matrices."""
    mesh = quad_mesh(1)
    el = LocalElement(mesh, 0, 2)
    assert np.allclose(el.dofs.vertex_coords,
                       [[0, 0], [1, 0], [1, 1], [0, 1]])
    i6, i9 = np.eye(6), np.eye(9)
    assert np.allclose(el.B @ el.D, el.G)
    assert np.allclose(el.C @ el.D, el.H)
    assert np.allclose(el.pi_nabla_star @ el.D, i6)
    assert np.allclose(el.pi_zero_star @ el.D, i6)
    k_loc = el.stiffness()
    # constants in the kernel; the kernel of Pi-nabla has dimension 3
    assert np.allclose(k_loc @ el.D[:, 0], 0.0)
    assert np.linalg.matrix_rank(i9 - el.pi_nabla) == 3
    mats = {"D": el.D, "B": el.B, "G": el.G, "H": el.H, "C": el.C,
            "Pi_nabla_star": el.pi_nabla_star,
            "Pi_zero_star": el.pi_zero_star, "K": k_loc}
    lines = []
    for name, a in mats.items():
        m = exact_matrix(a)
        lines += [f"{name} ({a.shape[0]} x {a.shape[1]})", sp.pretty(
            m, wrap_line=False), "LaTeX: " + sp.latex(m), ""]
    same = np.allclose(el.pi_zero_star, el.pi_nabla_star)
    lines.append(f"Pi_zero_star == Pi_nabla_star: {same}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
