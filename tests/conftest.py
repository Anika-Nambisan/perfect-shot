import pytest

from app import model


@pytest.fixture(scope="session")
def ensemble(tmp_path_factory):
    """A small ensemble, trained once for the whole test run. Never touches real data."""
    return model.train(use_real=False, samples=3000, epochs=12, path=None, compare=False,
                       cache_dir=tmp_path_factory.mktemp("sim"))
