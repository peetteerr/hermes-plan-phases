"""Test isolation: a throwaway HOME and HERMES_HOME for the whole run.

Importing Hermes loads the home it sees (its .env included) and creates missing
folders there; on a developer machine the real ~/.hermes is a live agent's home.
"""
import atexit
import os
import shutil
import tempfile

_TEST_HOME = tempfile.mkdtemp(prefix="plan-phases-tests-home-")
os.environ["HOME"] = _TEST_HOME
os.environ["USERPROFILE"] = _TEST_HOME
os.environ["HERMES_HOME"] = os.path.join(_TEST_HOME, ".hermes")
atexit.register(shutil.rmtree, _TEST_HOME, True)

import pytest  # noqa: E402


@pytest.fixture
def fresh_state():
    from plan_phases import core

    return core.new_state()
