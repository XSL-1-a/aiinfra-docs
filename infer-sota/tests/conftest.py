# -*- coding: utf-8 -*-
"""pytest 共享 fixture：把项目根加入 sys.path，提供临时 SQLite Store / EvalService。"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from collector.storage import Store  # noqa: E402
from evals.service import EvalService  # noqa: E402


@pytest.fixture
def store(tmp_path):
    st = Store(str(tmp_path / "test.db"))
    yield st
    st.close()


@pytest.fixture
def svc(store, tmp_path):
    """不读取仓库真实 config/endpoints.json 的服务实例（避免触碰真实密钥/端点）。"""
    return EvalService(store, config_path=str(tmp_path / "no-such-endpoints.json"))
