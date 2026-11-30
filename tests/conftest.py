import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


@pytest.fixture(autouse=True)
def project_root(monkeypatch):
    # the scripts use paths like data/train.csv, so run every test from the project root
    monkeypatch.chdir(ROOT)
