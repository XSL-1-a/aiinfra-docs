# -*- coding: utf-8 -*-
"""程序化打分基础：文本计数、约束校验、JSON 提取与 schema 校验。

指令遵循（C）与多轮约束保持（F）共用这里的约束检查器：
每条约束是一个 dict：{"type": <类型>, ...参数}，同时可生成中文描述（写进 prompt）
与校验函数（只作用于最终回答文本，不看 reasoning）。
"""
import json
import re

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_EN_WORD_RE = re.compile(r"[A-Za-z0-9_]+(?:['\-][A-Za-z0-9_]+)*")


# ---------------------------------------------------------------- 文本计数
def count_words(text: str) -> int:
    """英文单词数（含数字串）。"""
    return len(_EN_WORD_RE.findall(text or ""))


def count_chars(text: str) -> int:
    """字数（不计空白）。"""
    return len(re.sub(r"\s", "", text or ""))


def count_sentences(text: str) -> int:
    """句子数：按 . ! ? 。 ！ ？ 切分后非空段数。"""
    parts = [s for s in re.split(r"[.!?。！？]+", (text or "").strip()) if s.strip()]
    return len(parts)


def count_paragraphs(text: str) -> int:
    """自然段数：按空行切分后非空段数（无空行 = 1 段）。"""
    parts = [p for p in re.split(r"\n\s*\n", (text or "").strip()) if p.strip()]
    return len(parts) if parts else 0


def count_bullets(text: str, dash_only: bool = True) -> int:
    """条目数：`- ` / `* ` / `• ` / `1. ` 等列表行数。"""
    n = 0
    for line in (text or "").splitlines():
        if dash_only:
            ok = re.match(r"^\s*[-*•]\s+\S", line) is not None
        else:
            ok = re.match(r"^\s*(?:[-*•]|\d+[.、)])\s+\S", line) is not None
        if ok:
            n += 1
    return n


def count_ascii_letters(text: str) -> int:
    return len(_LATIN_RE.findall(text or ""))


def count_cjk(text: str) -> int:
    return len(_CJK_RE.findall(text or ""))


def has_word(text: str, word: str) -> bool:
    """包含词语：纯 ASCII 词按词边界、大小写不敏感；其它按子串。"""
    if not word:
        return True
    if re.fullmatch(r"[A-Za-z0-9_\-]+", word):
        pat = r"(?<![A-Za-z0-9])" + re.escape(word) + r"(?![A-Za-z0-9])"
        return re.search(pat, text or "", re.I) is not None
    return word in (text or "")


def count_word(text: str, word: str) -> int:
    if not word:
        return 0
    if re.fullmatch(r"[A-Za-z0-9_\-]+", word):
        pat = r"(?<![A-Za-z0-9])" + re.escape(word) + r"(?![A-Za-z0-9])"
        return len(re.findall(pat, text or "", re.I))
    return (text or "").count(word)


# ---------------------------------------------------------------- 数值条件
def _num_ok(n: int, c: dict):
    """支持 exact / min / max 任意组合，返回 (ok, 描述片段)。"""
    bits = []
    ok = True
    if "exact" in c and c["exact"] is not None:
        bits.append("= %s" % c["exact"])
        ok = ok and n == int(c["exact"])
    if "min" in c and c["min"] is not None:
        bits.append(">= %s" % c["min"])
        ok = ok and n >= int(c["min"])
    if "max" in c and c["max"] is not None:
        bits.append("<= %s" % c["max"])
        ok = ok and n <= int(c["max"])
    return ok, " ".join(bits) if bits else "任意"


def _num_desc(unit: str, c: dict) -> str:
    if "exact" in c and c["exact"] is not None:
        return "%s恰好 %s %s" % (unit, c["exact"], _UNIT_WORD.get(unit, ""))
    lo = c.get("min")
    hi = c.get("max")
    if lo is not None and hi is not None:
        return "%s在 %s 到 %s 之间" % (unit, lo, hi)
    if lo is not None:
        return "%s不少于 %s" % (unit, lo)
    if hi is not None:
        return "%s不超过 %s" % (unit, hi)
    return "%s不限" % unit


_UNIT_WORD = {"字数": "字", "单词数": "个", "句子数": "句", "自然段数": "段", "条目数": "条"}


# ---------------------------------------------------------------- 约束描述
def describe_constraint(c: dict) -> str:
    """把约束 dict 转成写进 prompt 的中文要求（与 check_constraint 语义一一对应）。"""
    t = c.get("type")
    if t == "word_count":
        return "回答的英文单词数%s（按空格/标点分隔的单词计）" % _num_desc("单词数", c)
    if t == "char_count":
        return "回答的总字数%s（不计空格）" % _num_desc("字数", c)
    if t == "sentence_count":
        return "回答的句子数%s（按句号/问号/感叹号切分）" % _num_desc("句子数", c)
    if t == "paragraph_count":
        return "回答必须分为 %s 个自然段（段与段之间用空行分隔）" % _num_desc("自然段数", c)
    if t == "bullets":
        kw = "以「- 」开头的列表条目" if c.get("dash_only", True) else "列表条目"
        return "回答中%s%s（每条独立一行）" % (kw, _num_desc("条目数", c))
    if t == "must_include":
        return "回答中必须包含以下词语：%s" % "、".join("「%s」" % w for w in c.get("words", []))
    if t == "must_exclude":
        return "回答中不得出现以下词语：%s" % "、".join("「%s」" % w for w in c.get("words", []))
    if t == "min_occurrences":
        return "词语「%s」在回答中至少出现 %d 次" % (c.get("word"), int(c.get("count", 1)))
    if t == "exact_keyword_count":
        return "词语「%s」在回答中必须恰好出现 %d 次" % (c.get("word"), int(c.get("count", 1)))
    if t == "ordered_words":
        return "以下词语必须按顺序依次出现：%s" % "、".join("「%s」" % w for w in c.get("words", []))
    if t == "start_with":
        return "回答必须以「%s」开头" % c.get("text")
    if t == "end_with":
        return "回答必须以「%s」结尾" % c.get("text")
    if t == "json_valid":
        keys = c.get("required_keys") or []
        desc = "只输出一个合法的 JSON 对象（不要 markdown 代码块或多余文字）"
        if keys:
            desc += "，且必须包含字段：%s" % "、".join(keys)
        return desc
    if t == "case":
        return "回答中所有英文字母必须全部%s" % ("大写" if c.get("value") == "upper" else "小写")
    if t == "no_chars":
        return "回答中不得出现以下字符：%s" % " ".join("「%s」" % ch for ch in c.get("chars", []))
    if t == "forbidden_letter":
        return "回答中不得出现英文字母 %s（不区分大小写）" % c.get("letter")
    if t == "language":
        return "回答必须使用中文" if c.get("value") == "zh" else "回答必须完全使用英文（不得出现中文字符）"
    if t == "wrapped":
        word = c.get("word")
        if word:
            return "回答中必须出现用 %s 和 %s 括起来的「%s」" % (
                c.get("start", "《"), c.get("end", "》"), word)
        return "回答中必须包含用 %s 和 %s 括起来的标题" % (c.get("start", "《"), c.get("end", "》"))
    return "（未知约束 %s）" % t


# ---------------------------------------------------------------- 约束校验
def check_constraint(c: dict, text: str):
    """执行一条约束，返回 (pass: bool, detail: str)。"""
    text = text or ""
    t = c.get("type")
    if t == "word_count":
        n = count_words(text)
        ok, bits = _num_ok(n, c)
        return ok, "word_count=%d want %s" % (n, bits)
    if t == "char_count":
        n = count_chars(text)
        ok, bits = _num_ok(n, c)
        return ok, "char_count=%d want %s" % (n, bits)
    if t == "sentence_count":
        n = count_sentences(text)
        ok, bits = _num_ok(n, c)
        return ok, "sentence_count=%d want %s" % (n, bits)
    if t == "paragraph_count":
        n = count_paragraphs(text)
        ok, bits = _num_ok(n, c)
        return ok, "paragraph_count=%d want %s" % (n, bits)
    if t == "bullets":
        n = count_bullets(text, dash_only=c.get("dash_only", True))
        ok, bits = _num_ok(n, c)
        return ok, "bullets=%d want %s" % (n, bits)
    if t == "must_include":
        missing = [w for w in c.get("words", []) if not has_word(text, w)]
        return (not missing), ("all present" if not missing else "missing: %s" % missing)
    if t == "must_exclude":
        found = [w for w in c.get("words", []) if has_word(text, w)]
        return (not found), ("none present" if not found else "found forbidden: %s" % found)
    if t == "min_occurrences":
        n = count_word(text, c.get("word"))
        ok = n >= int(c.get("count", 1))
        return ok, "occurrences=%d want >=%d (word=%r)" % (n, int(c.get("count", 1)), c.get("word"))
    if t == "exact_keyword_count":
        n = count_word(text, c.get("word"))
        ok = n == int(c.get("count", 1))
        return ok, "occurrences=%d want ==%d (word=%r)" % (n, int(c.get("count", 1)), c.get("word"))
    if t == "ordered_words":
        words = c.get("words", [])
        pos, ok = 0, True
        low = text.casefold()
        for w in words:
            idx = low.find(w.casefold(), pos)
            if idx < 0:
                ok = False
                break
            pos = idx + len(w)
        return ok, "ordered=%s" % (ok,)
    if t == "start_with":
        want = str(c.get("text", ""))
        got = text.lstrip()
        ok = got.casefold().startswith(want.casefold())
        return ok, "start=%r want %r" % (got[:16], want)
    if t == "end_with":
        want = str(c.get("text", ""))
        got = text.rstrip()
        ok = got.casefold().endswith(want.casefold())
        return ok, "end=%r want %r" % (got[-16:], want)
    if t == "json_valid":
        obj, err = extract_json(text)
        if err:
            return False, "JSON 解析失败: %s" % err
        if not isinstance(obj, dict):
            return False, "顶层不是 JSON 对象: %s" % type(obj).__name__
        keys = c.get("required_keys") or []
        miss = [k for k in keys if k not in obj]
        return (not miss), ("valid JSON keys=%s" % list(obj)[:8]) if not miss else ("missing keys: %s" % miss)
    if t == "case":
        letters = "".join(_LATIN_RE.findall(text))
        if not letters:
            return False, "no ASCII letters found"
        want = c.get("value", "upper")
        ok = letters.isupper() if want == "upper" else letters.islower()
        return ok, "letters case=%s want %s (n=%d)" % ("upper" if letters.isupper() else "lower", want, len(letters))
    if t == "no_chars":
        found = [ch for ch in c.get("chars", []) if ch in text]
        return (not found), ("none present" if not found else "found: %s" % found)
    if t == "forbidden_letter":
        letter = str(c.get("letter", "")).lower()
        ok = bool(letter) and (letter not in text.lower())
        return ok, "letter=%r occurrences=%d" % (letter, text.lower().count(letter))
    if t == "language":
        want = c.get("value", "zh")
        cjk = count_cjk(text)
        latin = count_ascii_letters(text)
        if want == "zh":
            ok = cjk >= 10 and cjk >= 0.5 * (cjk + latin)
            return ok, "cjk=%d latin=%d" % (cjk, latin)
        # 英文：禁止任何中文字符；纯数字/极短回复（如 "42"、"OK"、"63"）也算合规
        s = (text or "").strip()
        ok = bool(s) and cjk == 0 and (latin >= 10 or len(s) <= 16)
        return ok, "cjk=%d latin=%d" % (cjk, latin)
    if t == "wrapped":
        s = re.escape(c.get("start", "《"))
        e = re.escape(c.get("end", "》"))
        word = c.get("word")
        if word:
            pat = s + r"[^%s%s]*" % (s, e) + re.escape(word) + r"[^%s%s]*" % (s, e) + e
        else:
            pat = s + r"[^%s%s]+" % (s, e) + e
        m = re.search(pat, text)
        return bool(m), ("found: %r" % m.group(0)[:40]) if m else "wrapped title not found"
    return False, "未知约束类型: %r" % t


def score_constraints(constraints: list, text: str) -> dict:
    """逐条校验约束并汇总：pass=全部满足（strict），score=满足比例。"""
    checks = []
    for c in constraints or []:
        ok, detail = check_constraint(c, text)
        checks.append({"name": c.get("type"), "pass": bool(ok), "detail": detail})
    n = len(checks)
    passed = sum(1 for c in checks if c["pass"])
    return {"pass": n > 0 and passed == n, "score": round(passed / n, 4) if n else 1.0,
            "checks": checks, "passed": passed, "total": n}


# ---------------------------------------------------------------- JSON 提取 / 校验
def _balanced_json_slice(text: str, start: int):
    """从 text[start] 的 { 或 [ 起找配平的 JSON 片段（忽略字符串内括号）。"""
    open_ch = text[start]
    close_ch = "}" if open_ch == "{" else "]"
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def extract_json(text: str):
    """从模型输出里提取 JSON 对象/数组，返回 (obj, error)。"""
    raw = (text or "").strip()
    if not raw:
        return None, "empty response"
    # 去掉 markdown 代码块围栏
    fence = re.search(r"```(?:json|JSON)?\s*\n?(.*?)```", raw, re.S)
    candidates = []
    if fence:
        candidates.append(fence.group(1).strip())
    candidates.append(raw)
    for cand in candidates:
        try:
            return json.loads(cand), None
        except Exception:
            pass
    # 从首个 { 或 [ 起做括号配平截取
    for cand in candidates:
        for m in re.finditer(r"[\[{]", cand):
            sl = _balanced_json_slice(cand, m.start())
            if not sl:
                continue
            try:
                return json.loads(sl), None
            except Exception:
                continue
    return None, "no valid JSON object found"


def validate_json_schema(instance, schema: dict):
    """JSON schema 校验，返回 (ok, errors:list[str])。优先 jsonschema，缺失时最小兜底。"""
    try:
        import jsonschema  # type: ignore
        v = jsonschema.Draft202012Validator(schema)
        errs = []
        for e in sorted(v.iter_errors(instance), key=lambda x: list(x.absolute_path)):
            path = "/".join(str(p) for p in e.absolute_path) or "$"
            errs.append("%s: %s" % (path, e.message))
        return (len(errs) == 0), errs
    except ImportError:
        return _mini_validate(instance, schema, "$")


def _mini_validate(inst, schema, path):
    """无 jsonschema 依赖时的最小校验：type/required/properties/items/enum/range/additionalProperties。"""
    errs = []
    t = schema.get("type")
    types = t if isinstance(t, list) else ([t] if t else [])
    if types:
        py = {"object": dict, "array": list, "string": str, "boolean": bool,
              "integer": int, "number": (int, float), "null": type(None)}
        ok_t = False
        for tt in types:
            if tt == "integer":
                ok_t = ok_t or (isinstance(inst, int) and not isinstance(inst, bool))
            elif tt == "number":
                ok_t = ok_t or (isinstance(inst, (int, float)) and not isinstance(inst, bool))
            else:
                ok_t = ok_t or isinstance(inst, py.get(tt, object))
        if not ok_t:
            return ["%s: expected type %s" % (path, types)]
    if "enum" in schema and inst not in schema["enum"]:
        errs.append("%s: not in enum %s" % (path, schema["enum"]))
    if isinstance(inst, dict):
        for k in schema.get("required", []):
            if k not in inst:
                errs.append("%s: missing required %r" % (path, k))
        props = schema.get("properties", {})
        for k, v in inst.items():
            if k in props:
                errs.extend(_mini_validate(v, props[k], path + "/" + k))
            elif schema.get("additionalProperties") is False:
                errs.append("%s: unexpected property %r" % (path, k))
    if isinstance(inst, list):
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for i, v in enumerate(inst):
                errs.extend(_mini_validate(v, item_schema, "%s/%d" % (path, i)))
        if "minItems" in schema and len(inst) < schema["minItems"]:
            errs.append("%s: minItems %s" % (path, schema["minItems"]))
        if "maxItems" in schema and len(inst) > schema["maxItems"]:
            errs.append("%s: maxItems %s" % (path, schema["maxItems"]))
    if isinstance(inst, (int, float)) and not isinstance(inst, bool):
        if "minimum" in schema and inst < schema["minimum"]:
            errs.append("%s: < minimum %s" % (path, schema["minimum"]))
        if "maximum" in schema and inst > schema["maximum"]:
            errs.append("%s: > maximum %s" % (path, schema["maximum"]))
    return errs


def get_path(obj, dotted: str):
    """按 a.b.c 取嵌套值，不存在抛 KeyError。"""
    cur = obj
    for part in dotted.split("."):
        if isinstance(cur, list):
            cur = cur[int(part)]
        else:
            cur = cur[part]
    return cur


def value_equal(got, want) -> bool:
    """数值容差 / 字符串去空白 / bool 严格 化的相等比较。"""
    if isinstance(want, bool):
        return isinstance(got, bool) and got == want
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        try:
            return abs(float(got) - float(want)) < 1e-6
        except (TypeError, ValueError):
            return False
    if isinstance(want, str) and isinstance(got, str):
        return got.strip() == want.strip()
    return got == want
