# -*- coding: utf-8 -*-
"""公开基准 · BFCL v4（UC Berkeley，函数调用榜）：单轮 AST 子集。

- 数据：ShishirPatil/gorilla `bfcl_eval/data/BFCL_v4_*.json` + `possible_answer/`（Apache-2.0）
- 类别（默认抽样 20 题）：multiple 4 / parallel 2 / parallel_multiple 12 / irrelevance 2
  权重偏向最难的 parallel_multiple（多函数并行调用，官方榜单里区分度最高、本模型实测约 70%）；
  irrelevance 测「不该调时不调」。live_multiple（真实 API 文档）在官方是独立的 live 赛道、
  本模型实测 7/7 全过，默认不抽，可用 options.bfcl.cats 手动加回。
- 调用协议：OpenAI `tools` + `tool_choice=auto`；函数名里的 "." 按 OpenAI 命名约束替换为 "_" 后再映射回原名。
- 打分：官方 AST 规则（evals/vendor/bfcl_ast_checker.py）：函数名 + 参数 AST 匹配（忽略大小写/标点/顺序，
  支持可选参数、嵌套 dict / list[dict]、int→float），沿用例二值计分（与榜单 accuracy 一致）。
  irrelevance：模型没有发起任何 tool_call 即通过。
"""
import json
import random

from .. import bench_data

SEED_MULT = 0x4246434C  # "BFCL"
DEFAULT_CATS = {
    "multiple": 4,
    "parallel": 2,
    "parallel_multiple": 12,
    "irrelevance": 2,
}
CAT_ORDER = ["multiple", "parallel", "parallel_multiple", "live_multiple", "irrelevance"]
MAX_TOKENS = 1024

_TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "bool": "boolean"}


def default_cases(seed=0):
    return sum(DEFAULT_CATS.values())


def _rel(cat):
    return "bfcl/BFCL_v4_%s.json" % cat


def _ans_rel(cat):
    return "bfcl/possible_answer/BFCL_v4_%s.json" % cat


def _load_jsonl(rel):
    path = bench_data.ensure(rel)
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _load_answers(rel):
    ans = {}
    for line in _load_jsonl(rel):
        ans[line["id"]] = line.get("ground_truth")
    return ans


def _clean_schema(s):
    """BFCL 的 doc schema（dict/float/tuple/any）→ OpenAI/JSON Schema 兼容类型。"""
    if not isinstance(s, dict):
        return s
    out = {}
    for k, v in s.items():
        if k == "type" and isinstance(v, str):
            if v == "any":
                continue  # 任意类型：省略 type
            out[k] = _TYPE_MAP.get(v, v)
        elif k == "properties" and isinstance(v, dict):
            out[k] = {kk: _clean_schema(vv) for kk, vv in v.items()}
        elif k == "items":
            out[k] = _clean_schema(v)
        else:
            out[k] = v
    return out


def _sanitize_name(name, used):
    """OpenAI 函数名只允许 [a-zA-Z0-9_-]{1,64}。"""
    base = "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in str(name))[:60] or "fn"
    cand = base
    i = 2
    while cand in used:
        cand = "%s_%d" % (base[:56], i)
        i += 1
    used.add(cand)
    return cand


def _minimal_doc(fn):
    """评分器只需 name + 参数 type/items 结构（不含 description，控制 payload 体积）。"""
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    slim = {}
    for p, spec in props.items():
        if not isinstance(spec, dict):
            continue
        item = {}
        if "type" in spec:
            item["type"] = spec["type"]
        if isinstance(spec.get("items"), dict) and "type" in spec["items"]:
            item["items"] = {"type": spec["items"]["type"]}
        slim[p] = item
    return {"name": fn["name"], "parameters": {"properties": slim, "required": list(params.get("required") or [])}}


def _make_case(item, cat, gt):
    fns = item.get("function") or []
    used = set()
    name_map, tools, docs = {}, [], []
    for fn in fns:
        orig = fn["name"]
        sname = _sanitize_name(orig, used)
        name_map[sname] = orig
        params = _clean_schema(fn.get("parameters") or {"type": "object", "properties": {}})
        if params.get("type") != "object":
            params["type"] = "object"
        params.setdefault("properties", {})
        tools.append({"type": "function", "function": {
            "name": sname,
            "description": fn.get("description") or "",
            "parameters": params,
        }})
        docs.append(_minimal_doc(fn))
    q = item.get("question") or []
    messages = q[0] if q and isinstance(q[0], list) else []
    return {
        "case_key": "bfcl:" + str(item.get("id")),
        "suite": "bfcl",
        "kind": cat,
        "messages": messages,
        "request": {"max_tokens": MAX_TOKENS, "tools": tools, "tool_choice": "auto"},
        "check": {
            "id": item.get("id"), "category": cat, "irrelevance": cat == "irrelevance",
            "func_docs": docs, "ground_truth": gt or [], "name_map": name_map,
        },
        "meta": {"bfcl_id": item.get("id"), "category": cat, "n_tools": len(tools)},
    }


def build_cases(seed=0, limit=None, cats=None, **opts):
    """按类别分层抽样（默认 DEFAULT_CATS），类内按 id 排序后由 seed 决定抽哪几题。"""
    rng = random.Random(int(seed) * SEED_MULT + 37)
    if cats:
        counts = dict(cats)
    else:
        counts = dict(DEFAULT_CATS)
    cases = []
    for cat in [c for c in CAT_ORDER if c in counts] + [c for c in counts if c not in CAT_ORDER]:
        k = int(counts.get(cat) or 0)
        if k <= 0:
            continue
        items = sorted(_load_jsonl(_rel(cat)), key=lambda x: str(x.get("id")))
        answers = {} if cat == "irrelevance" else _load_answers(_ans_rel(cat))
        if cat != "irrelevance":
            items = [it for it in items if it.get("id") in answers]
        pick = rng.sample(items, min(k, len(items))) if items else []
        for it in pick:
            cases.append(_make_case(it, cat, answers.get(it.get("id"))))
    if limit:
        cases = cases[:int(limit)]
    return cases


def _model_calls(output, name_map):
    """把 OpenAI tool_calls 还原成 BFCL 的 [{orig_func_name: {param: value}}]，并返回解析错误。"""
    calls, errs = [], []
    for tc in (output.get("tool_calls") or []):
        fn = (tc or {}).get("function") or {}
        sname = fn.get("name") or (tc or {}).get("name") or ""
        orig = name_map.get(sname, sname)
        raw = fn.get("arguments")
        if raw is None:
            raw = (tc or {}).get("arguments")
        if isinstance(raw, dict):
            args = raw
        else:
            try:
                args = json.loads(raw if raw not in (None, "") else "{}")
            except Exception as e:
                errs.append("%s: arguments 不是合法 JSON（%r）" % (orig, (raw or "")[:60]))
                args = None
        if args is not None and not isinstance(args, dict):
            errs.append("%s: arguments 不是 JSON 对象（%s）" % (orig, type(args).__name__))
            args = None
        if args is not None:
            calls.append({orig: args})
    return calls, errs


def score(case, output):
    chk = case["check"]
    if not output.get("ok"):
        err = output.get("error") or "request failed"
        return {
            "pass": False, "score": 0.0, "status": "error",
            "checks": [{"name": "request", "pass": False, "detail": err}],
            "detail": "请求失败: %s" % err,
        }
    raw_calls = output.get("tool_calls")
    raw_calls = raw_calls if isinstance(raw_calls, list) else []
    calls, errs = _model_calls({"tool_calls": raw_calls}, chk.get("name_map") or {})
    checks = []
    if chk.get("irrelevance"):
        ok = len(calls) == 0 and not errs
        got = ", ".join(k for c in calls for k in c) or "（无）"
        checks.append({"name": "no_tool_call", "pass": ok,
                       "detail": "ok（未调用函数）" if ok else "不应调用函数，但发起了: %s %s" % (got, "; ".join(errs))})
        return {"pass": ok, "score": 1.0 if ok else 0.0, "checks": checks,
                "detail": "ok" if ok else checks[0]["detail"], "status": "ok"}

    from ..vendor import bfcl_ast_checker as astc
    if errs:
        checks.append({"name": "arguments_json", "pass": False, "detail": "; ".join(errs[:3])})
    if not calls:
        detail = "模型没有发起任何 tool_call" if not errs else "; ".join(errs[:3])
        checks.append({"name": "tool_call_present", "pass": False, "detail": detail})
        return {"pass": False, "score": 0.0, "checks": checks, "detail": detail, "status": "ok"}
    try:
        res = astc.ast_checker(chk.get("func_docs") or [], calls, chk.get("ground_truth") or [],
                               chk.get("category") or "simple")
    except Exception as e:  # 评分器不应中断整轮
        res = {"valid": False, "error": ["checker 异常: %r" % (e,)], "error_type": "checker_error"}
    ok = bool(res.get("valid")) and not errs
    detail = "ok" if ok else "; ".join(str(x) for x in (res.get("error") or [])[:3])[:300]
    if not ok and errs and res.get("valid"):
        detail = "; ".join(errs[:3])
    checks.append({"name": "ast_match", "pass": ok,
                   "detail": detail if not ok else "ok（%d 个调用）" % len(calls)})
    if output.get("finish_reason") == "length":
        checks.append({"name": "not_truncated", "pass": False, "detail": "finish_reason=length（输出被截断）"})
        ok = False
        detail = "输出被 max_tokens 截断"
    return {"pass": ok, "score": 1.0 if ok else 0.0, "checks": checks,
            "detail": detail, "status": "ok"}
