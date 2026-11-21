"""Global test isolation: never write to the real project database."""

import pytest

from aqiaf.storage import db


@pytest.fixture(autouse=True)
def _isolated_db(tmp_path):
    db.set_db_path(tmp_path / "test.db")
    yield
    db.set_db_path(None)
