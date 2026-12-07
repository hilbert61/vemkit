"""Elementary polygon geometry for the Chapter 8 figures.

All polygons are given as arrays of vertices, shape (n, 2), listed
counterclockwise.  The functions implement the quantities of
Sections 8.1-8.2 of the book: the diameter, the largest ball with
respect to which the polygon is star-shaped (the Chebyshev ball of the
kernel), the fan sub-triangulation from a point, and the inradius of a
triangle.
"""

import numpy as np
from scipy.optimize import linprog


def edges(points):
    """Pairs (a_i, a_{i+1}) of consecutive vertices."""
    pts = np.asarray(points, dtype=float)
    return list(zip(pts, np.roll(pts, -1, axis=0), strict=True))


def diameter(points):
    """Largest distance between two vertices."""
    pts = np.asarray(points, dtype=float)
    diff = pts[:, None, :] - pts[None, :, :]
    return float(np.sqrt((diff ** 2).sum(axis=-1)).max())


def edge_lengths(points):
    """Lengths of the edges, in the order of the vertices."""
    return np.array([np.linalg.norm(b - a) for a, b in edges(points)])


def perimeter(points):
    """Length of the boundary."""
    return float(edge_lengths(points).sum())


def area(points):
    """Signed area (positive for counterclockwise vertices)."""
    x, y = np.asarray(points, dtype=float).T
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def chebyshev_ball(points):
    """Largest ball in the intersection of the inner half-planes.

    The kernel of a simple polygon is the intersection of the
    half-planes on the left of its edges (Lee-Preparata).  The centre
    c and radius r of the largest ball in the kernel solve the linear
    program: maximize r subject to n_e . (c - a_e) >= r for every
    edge e, where n_e is the inward unit normal and a_e the first
    vertex of e.  A nonpositive r means that the kernel has empty
    interior.
    """
    rows, rhs = [], []
    for a, b in edges(points):
        t = b - a
        n = np.array([-t[1], t[0]]) / np.linalg.norm(t)   # inward normal
        # -n.c + r <= -n.a
        rows.append([-n[0], -n[1], 1.0])
        rhs.append(-float(n @ a))
    res = linprog(c=[0.0, 0.0, -1.0], A_ub=np.array(rows), b_ub=rhs,
                  bounds=[(None, None)] * 3, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:2], float(res.x[2])


def line_distances(points, c):
    """Distance of c from the line of each edge."""
    out = []
    for a, b in edges(points):
        t = b - a
        n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
        out.append(float(n @ (np.asarray(c) - a)))
    return np.array(out)


def fan(points, c):
    """Triangles (c, a_i, a_{i+1}) of the fan sub-triangulation."""
    c = np.asarray(c, dtype=float)
    return [np.array([c, a, b]) for a, b in edges(points)]


def inradius(tri):
    """Inradius 2|T|/perimeter of a triangle."""
    return 2.0 * abs(area(tri)) / perimeter(tri)


def incenter(tri):
    """Incentre of a triangle (vertices weighted by opposite sides)."""
    a, b, c = np.asarray(tri, dtype=float)
    la, lb, lc = (np.linalg.norm(b - c), np.linalg.norm(c - a),
                  np.linalg.norm(a - b))
    return (la * a + lb * b + lc * c) / (la + lb + lc)


def interior_angles(points):
    """Interior angle at each vertex, in radians."""
    pts = np.asarray(points, dtype=float)
    out = []
    n = len(pts)
    for i in range(n):
        u = pts[i - 1] - pts[i]
        v = pts[(i + 1) % n] - pts[i]
        ang = np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)
        # for counterclockwise polygons the interior angle is the
        # clockwise angle from v to u
        out.append(float((2 * np.pi - ang) % (2 * np.pi)))
    return np.array(out)
