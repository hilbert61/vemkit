import vemkit


def test_import_and_version():
    assert isinstance(vemkit.__version__, str)
    assert vemkit.__version__ == "0.0.4"
