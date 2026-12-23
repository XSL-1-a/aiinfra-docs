# -*- coding: utf-8 -*-
"""公开基准 · LongBench v2（THUDM，arXiv:2412.15204）：真实长文四选一。

- 数据：THUDM/LongBench-v2 `data.json`（503 题，Apache-2.0；首次使用自动缓存到 data/bench_cache/，约 465MB）
  题面字段：_id/domain/sub_domain/difficulty/length/question/choice_A..D/answer/context。
- 题面：官方模板（"Please read the following text and answer the question below. <text>…</text>
  What is the correct answer to this question: … Choices: (A)…(D)… Format your response as follows:
  "The correct answer is (insert answer here)"."）。
- 打分：从回复里抽取选项字母（容忍 "The correct answer is (B)" / "The correct answer is B" /
  "Answer: B" / 独立一行 "B" 等写法）与标准答案逐题精确匹配，二值计分（EM），与论文口径一致。
- 成本控制：全部 503 题 context 长达 8k–2M words；默认只取 length=short 且 context ≤ 80,000 字符
  （约 1.6–2 万 token）的 53 题作为池，按 seed 抽 8 题。medium/long 档（中位 13 万 / 50 万 token 每题）
  与论文里的 50.1%→57.7% 分数口径更接近，但单题成本高，留作手动 --limit 扩展（见 README）。
- kind = 主领域（domain）简写；pass = 字母匹配；score = 1.0 / 0.0。
"""
import json
import random
import re

from .. import bench_data

SEED_MULT = 0x4C423256  # "LB2V"
DEFAULT_CASES = 8
MAX_CONTEXT_CHARS = 80000
DEFAULT_LENGTH = "short"
MAX_TOKENS = 4096   # 只需输出一个选项字母，但要给推理模型的 reasoning 留空间（512 时约 3/8 题被截断）

REL = "longbench_v2/data.json"

PROMPT_TPL = (
    "Please read the following text and answer the question below.\n\n"
    "<text>\n{context}\n</text>\n\n"
    "What is the correct answer to this question: {question}\n"
    "Choices:\n(A) {a}\n(B) {b}\n(C) {c}\n(D) {d}\n\n"
    'Format your response as follows: "The correct answer is (insert answer here)".'
)

_DOMAIN_CODE = {
    "Single-Document QA": "single_qa",
    "Multi-Document QA": "multi_qa",
    "Long In-context Learning": "icl",
    "Long-dialogue History Understanding": "dialogue",
    "Code Repository Understanding": "code_repo",
    "Long Structured Data Understanding": "structured",
}


def default_cases(seed=0):
    return DEFAULT_CASES


def _iter_records(path):
    """流式解析 465MB 的 JSON 数组（每次只保留一条记录 + 整份文本）。"""
    txt = path.read_text(encoding="utf-8")
    dec = json.JSONDecoder()
    i = txt.index("[") + 1
    n = len(txt)
    while i < n:
        while i < n and txt[i] in " \r\n\t,":
            i += 1
        if i >= n or txt[i] == "]":
            break
        obj, j = dec.raw_decode(txt, i)
        yield obj
        i = j


def load_pool(length=DEFAULT_LENGTH, max_context_chars=MAX_CONTEXT_CHARS, log=None):
    """返回满足档位/字符上限的候选池（按 _id 排序，保证 seed 抽样可复现）。"""
    path = bench_data.ensure(REL, log=log or (lambda *_a: None))
    pool = []
    n_total = 0
    for r in _iter_records(path):
        n_total += 1
        if length and r.get("length") != length:
            continue
        ctx = r.get("context") or ""
        if max_context_chars and len(ctx) > int(max_context_chars):
            continue
        pool.append(r)
    pool.sort(key=lambda r: str(r.get("_id")))
    return pool, n_total


def _make_case(r):
    prompt = PROMPT_TPL.format(
        context=r.get("context") or "", question=r.get("question") or "",
        a=r.get("choice_A") or "", b=r.get("choice_B") or "",
        c=r.get("choice_C") or "", d=r.get("choice_D") or "")
    ans = str(r.get("answer") or "").strip().upper()[:1]
    dom = r.get("domain") or ""
    return {
        "case_key": "lb2:" + str(r.get("_id")),
        "suite": "longbench_v2",
        "kind": _DOMAIN_CODE.get(dom, dom or "other"),
        "messages": [{"role": "user", "content": prompt}],
        "request": {"max_tokens": MAX_TOKENS},
        "check": {"answer": ans, "id": r.get("_id"), "domain": dom,
                  "sub_domain": r.get("sub_domain"), "difficulty": r.get("difficulty"),
                  "length": r.get("length"), "context_chars": len(r.get("context") or ""),
                  "question": r.get("question")},
        "meta": {"id": r.get("_id"), "domain": dom, "sub_domain": r.get("sub_domain"),
                 "difficulty": r.get("difficulty"), "length": r.get("length"),
                 "context_chars": len(r.get("context") or ""),
                 "choices": {"A": r.get("choice_A"), "B": r.get("choice_B"),
                             "C": r.get("choice_C"), "D": r.get("choice_D")}},
    }


def build_cases(seed=0, limit=None, length=None, max_context_chars=None, **opts):
    rng = random.Random(int(seed) * SEED_MULT + 97)
    length = DEFAULT_LENGTH if length is None else length
    mcc = MAX_CONTEXT_CHARS if max_context_chars is None else int(max_context_chars)
    pool, _ = load_pool(length=length, max_context_chars=mcc)
    if not pool:
        raise RuntimeError("LongBench v2 候选池为空（length=%r, max_context_chars=%r）" % (length, mcc))
    k = min(DEFAULT_CASES, len(pool))
    picked = rng.sample(pool, k)
    picked.sort(key=lambda r: str(r.get("_id")))
    cases = [_make_case(r) for r in picked]
    if limit:
        cases = cases[:int(limit)]
    return cases


_RE_EXPLICIT = re.compile(r"correct\s+answer\s+is\s*[:\-]?\s*\(?([A-D])\)?(?![A-Za-z])", re.I)
_RE_ANSWER = re.compile(r"(?:final\s+)?answer\s*(?:is|:)\s*\(?([A-D])\)?(?![A-Za-z])", re.I)
_RE_LINE = re.compile(r"^\s*[\(\[]?([A-D])[\)\]]?\s*[\.\)\:]?\s*$")
_RE_OPT = re.compile(r"(?:^|\n)\s*[\(\[]([A-D])[\)\]]")


def extract_choice(text):
    """从模型回复里抽取选项字母；抽不到返回 (None, '')。返回 (letter, how)。"""
    if not text:
        return None, ""
    cleaned = text.replace("*", "").replace("`", "")
    m = _RE_EXPLICIT.search(cleaned)
    if m:
        return m.group(1).upper(), "explicit"
    m = _RE_ANSWER.search(cleaned)
    if m:
        return m.group(1).upper(), "answer_kw"
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for ln in reversed(lines[-3:]):
        m = _RE_LINE.match(ln)
        if m:
            return m.group(1).upper(), "line"
    # 兜底：全文只出现一种「(X)」或独立的 A/B/C/D 选项标记
    cands = set(x.upper() for x in _RE_OPT.findall("\n" + cleaned))
    if len(cands) == 1:
        return cands.pop(), "paren_unique"
    return None, ""


def score(case, output):
    chk = case["check"]
    if not output.get("ok"):
        err = output.get("error") or "request failed"
        return {
            "pass": False, "score": 0.0, "status": "error",
            "checks": [{"name": "request", "pass": False, "detail": err}],
            "detail": "请求失败: %s" % err,
        }
    text = output.get("content") or ""
    want = chk.get("answer") or ""
    got, how = extract_choice(text)
    checks = [{"name": "answer_extract", "pass": got is not None,
               "detail": ("抽到 %s（%s）" % (got, how)) if got else "回复里未找到选项字母"}]
    ok = bool(got) and got == want
    checks.append({"name": "answer_match", "pass": ok,
                   "detail": "got %s want %s" % (got, want)})
    if output.get("finish_reason") == "length":
        checks.append({"name": "not_truncated", "pass": False,
                       "detail": "finish_reason=length（输出被 max_tokens 截断）"})
        ok = False
    detail = "ok" if ok else ("抽到 %s，正确答案 %s" % (got, want) if got else "未抽到答案（want %s）" % want)
    if output.get("finish_reason") == "length":
        detail += "；finish_reason=length 截断"
    return {"pass": ok, "score": 1.0 if ok else 0.0, "checks": checks,
            "detail": detail, "status": "ok"}
