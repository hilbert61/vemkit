import meshmanager

import vemkit


def test_import_and_version():
    assert isinstance(vemkit.__version__, str)
    assert vemkit.__version__ == "0.0.10"


def test_meshmanager_version():
    version = tuple(int(x) for x in meshmanager.__version__.split("."))
    assert version >= (0, 0, 14)
    from meshmanager.quality import mesh_quality  # noqa: F401
