import importlib.util
from pathlib import Path

import numpy as np

EXAMPLE = Path(__file__).parents[1] / "examples" / "poisson_convergence.py"


def test_poisson_convergence_example(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("example", EXAMPLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.chdir(tmp_path)
    mod.main(["--soln", "31", "--k", "2", "--mesh", "101", "--wx", "0.1",
              "--wy", "0.1", "--n", "2", "4", "--write-meshes", "meshes"])
    assert "L2_rel" in capsys.readouterr().out
    data = np.loadtxt(tmp_path / "err.dat")
    assert data.shape == (2, 12)
    assert (tmp_path / "err.csv").exists()
    assert len(list((tmp_path / "meshes").glob("*.mesh"))) == 2


def test_elliptic_convergence_example(tmp_path, monkeypatch, capsys):
    path = EXAMPLE.parent / "elliptic_convergence.py"
    spec = importlib.util.spec_from_file_location("example2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.chdir(tmp_path)
    mod.main(["--soln", "5", "--perm", "0", "--kxx", "1", "--kyy", "0.1",
              "--k", "2", "--mesh", "100", "--n", "2", "4",
              "--pblm", "3", "--adve", "1", "--vx", "1", "--vy", "1",
              "--reac", "1"])
    assert "L2_rel" in capsys.readouterr().out
    assert np.loadtxt(tmp_path / "err.dat").shape == (2, 12)
