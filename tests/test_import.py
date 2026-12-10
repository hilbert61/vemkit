import meshmanager

import vemkit


def test_import_and_version():
    assert isinstance(vemkit.__version__, str)
    assert vemkit.__version__ == "0.0.28"


def test_meshmanager_version():
    version = tuple(int(x) for x in meshmanager.__version__.split("."))
    assert version >= (0, 0, 15)
    from meshmanager.generators import (  # noqa: F401
        collapsing_quad_mesh,
        small_edge_mesh,
    )
    from meshmanager.quality import mesh_quality  # noqa: F401
