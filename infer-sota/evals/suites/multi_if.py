# -*- coding: utf-8 -*-
"""公开基准 · Multi-IF（Meta，arXiv:2410.15553）：3 轮多语言指令遵循。

- 数据：facebook/Multi-IF `multiIF_20241018.csv`（4,501 段 × 3 轮 × 8 语言，含中文）
  许可 cc-by-nc-2.0（仅内部评测，不随仓库分发；首次使用自动缓存到 data/bench_cache/）。
- 题面：每段对话 1 个 case（turns = 各轮 user prompt；第 2/3 轮会把模型自己前一轮的真实回复拼进 messages）。
- 打分：官方 `ifeval.py`（evals/vendor/multi_if_ifeval.py，Apache-2.0，原样拷贝仅把泰语分词库改为可选）
  对每轮「累积的 instruction_id_list」逐条做 strict / loose 校验（与官方 metrics.py 一致的 4 项：
  prompt-level strict/loose、instruction-level strict/loose）。
- 通过（pass）= 最后一轮的全部累积指令在 strict 下全部满足；score = 各轮 4 项指标的平均（official overall）。
- 默认抽样（难子集）：只从「3 轮且末轮累积 ≥4 条指令」的段里按语言分层抽样
  （该子集约 1,457 / 4,501 段，8 个语种各 ≥136 段）；8 种语言各 2 段共 16 段
  （按语言轮转排列，--limit 截断时仍覆盖多种语言）。hard=False 可回归到全量池。
  3 轮、每轮累积指令数 3~4 条的段对本模型通过率偏高（~80%），故默认过滤到更难的一半。
"""
import csv
import json
import random

from .. import bench_data

DEFAULT_CASES = 16
SEED_MULT = 0x4D554C54  # "MULT"
PER_LANG = 2
HARD_MIN_INSTR = 4      # 难子集：末轮累积指令数 >= 4
MAX_TOKENS = 8192   # 推理模型单轮 reasoning 可能数千 token（4096 时约 1/4 段被截断，改 8192 避免把预算当能力）

LANG_CODE = {
    "English": "en", "French": "fr", "Spanish": "es", "Portuguese": "pt",
    "Hindi": "hi", "Chinese": "zh", "Russian": "ru", "Italian": "it",
}
LANG_ORDER = ["en", "fr", "es", "pt", "hi", "zh", "ru", "it"]

CSV_REL = "multi_if/multiIF_20241018.csv"


def default_cases(seed=0):
    return DEFAULT_CASES


def _is_none(v):
    return v is None or str(v).strip() in ("", "None", "nan")


def _load_rows():
    path = bench_data.ensure(CSV_REL)
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _row_to_case(row):
    lang_name = row.get("language") or ""
    lang = LANG_CODE.get(lang_name, lang_name.lower()[:2] or "xx")
    turns, checks = [], []
    for t in (1, 2, 3):
        tp = row.get("turn_%d_prompt" % t)
        if _is_none(tp):
            continue
        prompt = json.loads(tp)
        content = prompt.get("content") if isinstance(prompt, dict) else str(prompt)
        turns.append(content)
        ids = json.loads(row.get("turn_%d_instruction_id_list" % t) or "[]")
        kws = json.loads(row.get("turn_%d_kwargs" % t) or "[]")
        parsed = []
        for k in kws:
            parsed.append(json.loads(k) if isinstance(k, str) else (k or {}))
        checks.append({"instruction_id_list": ids, "kwargs": parsed})
    return {
        "case_key": "mif:" + str(row.get("key")),
        "suite": "multi_if",
        "kind": lang,
        "turns": turns,
        "request": {"max_tokens": MAX_TOKENS},
        "check": {"turns": checks},
        "meta": {"key": row.get("key"), "language": lang_name, "lang": lang,
                 "n_turns": len(turns), "n_instructions_last": len(checks[-1]["instruction_id_list"])},
    }


def _row_hard_ok(row):
    """难子集判定：恰好 3 轮，且末轮（累积）指令数 >= HARD_MIN_INSTR。"""
    turns = [t for t in (1, 2, 3) if not _is_none(row.get("turn_%d_prompt" % t))]
    if len(turns) != 3:
        return False
    try:
        ids = json.loads(row.get("turn_%d_instruction_id_list" % turns[-1]) or "[]")
    except Exception:
        return False
    return isinstance(ids, list) and len(ids) >= HARD_MIN_INSTR


def build_cases(seed=0, limit=None, per_lang=None, hard=True, **opts):
    """按语言分层抽样：每种语言 per_lang 段（默认 2），按语言轮转排列。

    hard=True（默认）只从「3 轮且末轮累积 >=4 条指令」的难子集抽样（若过滤后为空则回退全量池）。
    """
    rng = random.Random(int(seed) * SEED_MULT + 71)
    per_lang = int(per_lang) if per_lang else PER_LANG
    rows = _load_rows()
    if hard:
        hard_rows = [r for r in rows if _row_hard_ok(r)]
        if hard_rows:
            rows = hard_rows
    by_lang = {}
    for r in rows:
        code = LANG_CODE.get(r.get("language") or "", "xx")
        by_lang.setdefault(code, []).append(r)
    picked = {}
    for code in sorted(by_lang):
        pool = sorted(by_lang[code], key=lambda r: str(r.get("key")))
        k = min(per_lang, len(pool))
        picked[code] = rng.sample(pool, k) if k else []
    order = [c for c in LANG_ORDER if c in picked] + [c for c in sorted(picked) if c not in LANG_ORDER]
    cases = []
    for i in range(per_lang):
        for code in order:
            if i < len(picked[code]):
                cases.append(_row_to_case(picked[code][i]))
    if limit:
        cases = cases[:int(limit)]
    # 预热 nltk 分词器（线程池并发前先加载好，避免首次并发加载竞态）
    if cases:
        try:
            _warmup(cases[0])
        except Exception:
            pass
    return cases


def _warmup(case):
    """加载 nltk punkt 数据并跑一遍首轮校验，让 lru_cache 提前就绪。"""
    bench_data.ensure_nltk()
    tchk = (case.get("check") or {}).get("turns") or []
    if tchk:
        _check_list("Warm up reply. This is a sentence.", tchk[0].get("instruction_id_list") or [],
                    tchk[0].get("kwargs") or [])


def _check_list(reply, instruction_id_list, kwargs_list):
    """与官方 metrics.py 的 gen_acc_strict / gen_acc_loose 等价。返回 (strict_list, loose_list, errors)。"""
    from ..vendor import multi_if_ifeval as ifv
    response = "" if reply is None else str(reply)
    r = response.split("\n")
    response_remove_first = "\n".join(r[1:]).strip()
    response_remove_last = "\n".join(r[:-1]).strip()
    response_remove_both = "\n".join(r[1:-1]).strip()
    revised_response = response.replace("*", "")
    all_responses = [
        response,
        revised_response,
        response_remove_first,
        response_remove_last,
        response_remove_both,
        response_remove_first.replace("*", ""),
        response_remove_last.replace("*", ""),
        response_remove_both.replace("*", ""),
    ]
    strict_list, loose_list, errors = [], [], []
    for iid, kw in zip(instruction_id_list, kwargs_list):
        cls = ifv.INSTRUCTION_DICT.get(iid)
        if cls is None:
            strict_list.append(False)
            loose_list.append(False)
            errors.append("%s: 未知指令类型" % iid)
            continue
        try:
            inst = cls(iid)
            inst.build_description(**(kw or {}))
            s = bool(response) and bool(inst.check_following(response))
        except Exception as e:
            s = False
            errors.append("%s: strict 校验异常 %r" % (iid, e))
        strict_list.append(s)
        lo = False
        try:
            for resp in all_responses:
                if resp.strip() and inst.check_following(resp):
                    lo = True
                    break
        except Exception as e:
            errors.append("%s: loose 校验异常 %r" % (iid, e))
        loose_list.append(lo)
    return strict_list, loose_list, errors


def score(case, output):
    chk = case["check"]
    if not output.get("ok"):
        err = output.get("error") or "request failed"
        return {
            "pass": False, "score": 0.0, "status": "error",
            "checks": [{"name": "request", "pass": False, "detail": err}],
            "detail": "请求失败: %s" % err,
        }
    replies = output.get("replies") or []
    turn_checks = chk.get("turns") or []
    checks = []
    overall_rates = []
    last_prompt_strict = False
    first_fail = ""
    per_turn_stats = []
    for ti, tchk in enumerate(turn_checks):
        reply = replies[ti] if ti < len(replies) else ""
        ids = tchk.get("instruction_id_list") or []
        kws = tchk.get("kwargs") or []
        strict_l, loose_l, errs = _check_list(reply, ids, kws)
        for iid, kw, s, lo in zip(ids, kws, strict_l, loose_l):
            checks.append({"name": "t%d:%s" % (ti + 1, iid), "pass": bool(s),
                           "detail": "%s strict=%s loose=%s kwargs=%s" % (
                               "✓" if s else "✗", s, lo, json.dumps(kw, ensure_ascii=False)[:80])})
        for e in errs:
            checks.append({"name": "t%d:checker" % (ti + 1), "pass": False, "detail": e})
        n = max(1, len(ids))
        ps = bool(ids) and all(strict_l)
        pl = bool(ids) and all(loose_l)
        ist = sum(1 for x in strict_l if x) / n
        ilo = sum(1 for x in loose_l if x) / n
        if not ids:
            ps = pl = True
            ist = ilo = 1.0
        overall_rates.append((float(ps) + float(pl) + ist + ilo) / 4.0)
        per_turn_stats.append({"turn": ti + 1, "prompt_strict": ps, "prompt_loose": pl,
                               "inst_strict": round(ist, 4), "inst_loose": round(ilo, 4)})
        if not ps and not first_fail:
            bad = [iid for iid, s in zip(ids, strict_l) if not s]
            first_fail = "turn%d 未满足: %s" % (ti + 1, ", ".join(bad[:4]))
        last_prompt_strict = ps
    score_val = sum(overall_rates) / max(1, len(overall_rates))
    frs = output.get("finish_reasons")
    truncated = any(fr == "length" for fr in (frs if isinstance(frs, list) and frs else [output.get("finish_reason")]))
    if truncated:
        checks.append({"name": "not_truncated", "pass": False,
                       "detail": "有轮次 finish_reason=length（输出被 max_tokens 截断）"})
    passed = bool(turn_checks) and last_prompt_strict and not truncated
    detail = "ok" if passed else (first_fail or "未通过")
    if truncated and last_prompt_strict:
        detail = "有轮次 finish_reason=length（输出被 max_tokens 截断）"
    # 部分分：official turn overall 的均值（最后一轮全对但前面失败时也拿高分）
    return {
        "pass": passed,
        "score": round(float(score_val), 4),
        "checks": checks,
        "detail": detail,
        "status": "ok",
        "turns": per_turn_stats,
    }
