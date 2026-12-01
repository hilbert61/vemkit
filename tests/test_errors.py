import numpy as np
import pytest
from meshmanager.generators import quad_mesh

from vemkit.errors import (
    ErrorRecord,
    compute_errors,
    convergence_rates,
    format_table,
    write_csv,
    write_err_dat,
)
from vemkit.problems import PoissonProblem, solution
from vemkit.solve import solve_poisson


def records():
    u = solution(30)
    return [compute_errors(solve_poisson(quad_mesh(n), 2,
                                         PoissonProblem(u)), u)
            for n in (2, 4, 8)]


def test_record_fields():
    r = records()[-1]
    assert (r.n_region, r.n_vertex) == (64, 81)
    assert r.n_dofs == 81 + 144 + 64
    assert np.isclose(r.h_max, np.sqrt(2) / 8)
    assert np.isclose(r.l2_rel * np.sqrt(0.25), r.l2_abs)
    assert set(r.as_dict()) == set(ErrorRecord.__dataclass_fields__)


def test_rates():
    recs = [ErrorRecord(1, 1, 1, 4 ** i, 2.0 ** -i, 0, 2.0 ** -i,
                        2.0 ** -i, 4.0 ** -i, 4.0 ** -i, 0, 0)
            for i in range(3)]
    r = convergence_rates(recs, "l2_rel")
    assert np.isnan(r[0]) and np.allclose(r[1:], 2.0)
    assert np.allclose(convergence_rates(recs, "h1_abs", "dofs")[1:], 1.0)
    with pytest.raises(ValueError):
        convergence_rates(recs, against="x")


def test_writers(tmp_path):
    recs = records()
    text = format_table(recs)
    assert len(text.splitlines()) == 4 and "L2_rel" in text
    write_err_dat(tmp_path / "err.dat", recs)
    data = np.loadtxt(tmp_path / "err.dat")
    assert data.shape == (3, 12)
    assert np.allclose(data[:, 0], [4, 16, 64])
    assert np.allclose(data[:, 9], [r.l2_rel for r in recs], rtol=1e-6)
    write_csv(tmp_path / "err.csv", recs)
    lines = (tmp_path / "err.csv").read_text().splitlines()
    assert lines[0].startswith("n_region,n_face")
    assert float(lines[-1].split(",")[9]) == recs[-1].l2_rel
