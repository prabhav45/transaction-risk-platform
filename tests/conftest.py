import pytest

from riskplatform.session import get_spark


@pytest.fixture(scope="session")
def spark(tmp_path_factory):
    session = get_spark(str(tmp_path_factory.mktemp("warehouse")))
    yield session
    session.stop()
