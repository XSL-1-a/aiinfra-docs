# -*- coding: utf-8 -*-
"""评测套件注册表：名字 → 模块（build_cases / score）。

仅 4 个公开基准套件（固定公开数据、官方评分规则；数据缓存于 data/bench_cache/）：
multi_if / longbench_v2 / bfcl / jsonschema_bench。
"""
from . import bfcl, jsonschema_bench, longbench_v2, multi_if

MODULES = {
    "multi_if": multi_if,
    "longbench_v2": longbench_v2,
    "bfcl": bfcl,
    "jsonschema_bench": jsonschema_bench,
}

ALL_SUITES = list(MODULES.keys())

# 各套件 build_cases 可接受的选项（来自 CLI/Web 的 options dict）
SUITE_OPTIONS = {
    "multi_if": ("per_lang", "hard"),
    "longbench_v2": ("length", "max_context_chars"),
    "bfcl": ("cats",),
    "jsonschema_bench": ("cats", "max_schema_chars", "min_schema_chars"),
}


def resolve_suites(spec=None):
    """把 None / 'all' / 'open' / 'a,b,c' / list 解析成合法套件名列表（4 个公开基准）。"""
    if isinstance(spec, str):
        tokens = [s.strip() for s in spec.split(",") if s.strip()]
    elif spec is None:
        tokens = []
    else:
        tokens = [str(s).strip() for s in spec if str(s).strip()]
    if not tokens:
        return list(ALL_SUITES)
    out = []
    for t in tokens:
        if t in ("all", "open"):
            seq = ALL_SUITES
        elif t in MODULES:
            seq = [t]
        else:
            raise ValueError("未知套件: %s（可选: all / %s）" % (t, ", ".join(ALL_SUITES)))
        for n in seq:
            if n not in out:
                out.append(n)
    return out


def build_cases(suite, seed=0, limit=None, options=None):
    mod = MODULES[suite]
    raw = (options or {}).get(suite)
    opts = dict(raw) if isinstance(raw, dict) else {}
    allowed = SUITE_OPTIONS.get(suite, ())
    opts = {k: v for k, v in opts.items() if k in allowed and v is not None}
    return mod.build_cases(seed=seed, limit=limit, **opts)


def score(suite, case, output):
    return MODULES[suite].score(case, output)
