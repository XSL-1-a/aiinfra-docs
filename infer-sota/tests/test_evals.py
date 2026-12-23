# -*- coding: utf-8 -*-
"""evals 评测框架单测：checks / 套件构建与打分 / client / runner / report / service / storage。

全部离线：不请求真实端点（client 用注入的 fake session，runner 用注入的 FakeChatClient），
套件单测用 tmp 目录下的小 fixture 或测试专用假套件，不联网、不读真实 config/data。
"""
import json
import os
import random
import re

import pytest
import requests

from evals import bench_data, checks, report, runner
from evals import suites as suites_mod
from evals.client import ChatClient, ChatResult, normalize_usage
from evals.service import (EvalService, mask_secret, normalize_endpoint,
                           public_endpoint, suite_catalog)
from evals.suites import bfcl as bfcl_suite
from evals.suites import jsonschema_bench as jsb_suite
from evals.suites import longbench_v2 as lb2_suite
from evals.suites import multi_if as mif_suite

# =====================================================================
# checks：计数 / 约束 / JSON
# =====================================================================


def test_text_counters():
    assert checks.count_words("Hello world, it's 2024-01-02") == 4
    assert checks.count_words("") == 0
    assert checks.count_chars("你好 世界\n!") == 5
    assert checks.count_sentences("第一句。第二句！第三句？") == 3
    assert checks.count_sentences("Only one sentence") == 1
    assert checks.count_paragraphs("a\n\nb\n\nc") == 3
    assert checks.count_paragraphs("a\nb") == 1
    assert checks.count_paragraphs("") == 0
    assert checks.count_bullets("- a\n- b\n* c\n1. d") == 3
    assert checks.count_bullets("- a\n- b\n* c\n1. d", dash_only=False) == 4
    assert checks.count_bullets("no bullets here") == 0
    assert checks.count_cjk("abc 中文 123") == 2
    assert checks.count_ascii_letters("abc 中文 DEF") == 6


def test_has_word_and_count_word():
    assert checks.has_word("Hello world", "hello") is True
    assert checks.has_word("helloworld", "hello") is False
    assert checks.has_word("你好世界", "世界") is True
    assert checks.has_word("X-1 and x-1", "x-1") is True
    assert checks.has_word("anything", "") is True
    assert checks.count_word("a b a A", "a") == 3
    assert checks.count_word("aaa", "a") == 0          # ASCII 词按词边界
    assert checks.count_word("但是但是", "但是") == 2   # 非 ASCII 按子串
    assert checks.count_word("anything", "") == 0


@pytest.mark.parametrize("c,text,expect", [
    ({"type": "word_count", "exact": 3}, "one two three", True),
    ({"type": "word_count", "exact": 3}, "one two", False),
    ({"type": "word_count", "min": 2, "max": 4}, "one", False),
    ({"type": "char_count", "max": 5}, "你好 世界!", True),      # 不计空白 → 5
    ({"type": "char_count", "min": 6}, "你好 世界!", False),
    ({"type": "sentence_count", "exact": 3}, "第一句。第二句！第三句？", True),
    ({"type": "sentence_count", "max": 2}, "第一句。第二句！第三句？", False),
    ({"type": "paragraph_count", "exact": 3}, "a\n\nb\n\nc", True),
    ({"type": "paragraph_count", "exact": 2}, "a\nb\nc", False),
    ({"type": "bullets", "min": 3}, "- one\n- two\n- three", True),
    ({"type": "bullets", "exact": 2}, "- one\n- two\n- three", False),
    ({"type": "must_include", "words": ["foo", "世界"]}, "foo 你好世界", True),
    ({"type": "must_include", "words": ["foo", "世界"]}, "foo 你好", False),
    ({"type": "must_exclude", "words": ["bad"]}, "good answer", True),
    ({"type": "must_exclude", "words": ["bad"]}, "a bad answer", False),
    ({"type": "min_occurrences", "word": "apple", "count": 2}, "apple and Apple", True),
    ({"type": "min_occurrences", "word": "apple", "count": 2}, "apple only", False),
    ({"type": "exact_keyword_count", "word": "apple", "count": 1}, "an apple", True),
    ({"type": "exact_keyword_count", "word": "apple", "count": 1}, "apple apple", False),
    ({"type": "ordered_words", "words": ["first", "second", "third"]}, "first then second then third", True),
    ({"type": "ordered_words", "words": ["first", "second", "third"]}, "first third second", False),
    ({"type": "start_with", "text": "好的，"}, "好的，这是回答。", True),
    ({"type": "start_with", "text": "好的，"}, "这是回答。", False),
    ({"type": "end_with", "text": "以上。"}, "内容到此结束，以上。", True),
    ({"type": "end_with", "text": "以上。"}, "以上。后面还有", False),
    ({"type": "json_valid", "required_keys": ["a", "b"]}, '{"a": 1, "b": 2}', True),
    ({"type": "json_valid", "required_keys": ["a", "b"]}, '{"a": 1}', False),
    ({"type": "json_valid", "required_keys": []}, "[1, 2]", False),
    ({"type": "json_valid", "required_keys": []}, "not json", False),
    ({"type": "case", "value": "upper"}, "HELLO 123", True),
    ({"type": "case", "value": "upper"}, "Hello 123", False),
    ({"type": "case", "value": "upper"}, "12345", False),
    ({"type": "case", "value": "lower"}, "hello world", True),
    ({"type": "case", "value": "lower"}, "Hello world", False),
    ({"type": "no_chars", "chars": ["，", "；"]}, "你好世界、再见", True),
    ({"type": "no_chars", "chars": ["，", "；"]}, "你好，世界", False),
    ({"type": "forbidden_letter", "letter": "z"}, "The quick brown fox", True),
    ({"type": "forbidden_letter", "letter": "z"}, "a Zebra", False),
    ({"type": "language", "value": "zh"}, "这是中文回答，包含足够多的汉字。", True),
    ({"type": "language", "value": "zh"}, "This is an English answer only.", False),
    ({"type": "language", "value": "zh"}, "这是中文 This is English text", False),
    ({"type": "language", "value": "en"}, "This is an English answer.", True),
    ({"type": "language", "value": "en"}, "这是英文 This", False),
    ({"type": "language", "value": "en"}, "", False),
    ({"type": "wrapped", "start": "《", "end": "》", "word": "指南"}, "请阅读《安装指南》了解", True),
    ({"type": "wrapped", "start": "《", "end": "》", "word": "指南"}, "请阅读《说明书》了解", False),
    ({"type": "wrapped", "start": "《", "end": "》"}, "请阅读《安装手册》了解", True),
    ({"type": "wrapped", "start": "《", "end": "》"}, "请阅读 安装手册 了解", False),
])
def test_check_constraint(c, text, expect):
    ok, detail = checks.check_constraint(c, text)
    assert bool(ok) is expect, detail
    assert isinstance(detail, str) and detail


def test_language_en_accepts_short_numeric_replies():
    # 指令遵循的 filler “只回答数字” 回复 "63" / "42" 必须算合规英文回复
    for s in ("63", "42", "OK", "ok"):
        ok, detail = checks.check_constraint({"type": "language", "value": "en"}, s)
        assert ok is True, (s, detail)
    ok, _ = checks.check_constraint({"type": "language", "value": "en"}, "   ")
    assert ok is False


def test_unknown_constraint_fails():
    ok, detail = checks.check_constraint({"type": "no_such_type"}, "anything")
    assert ok is False and "未知约束" in detail


@pytest.mark.parametrize("c", [
    {"type": "word_count", "exact": 5},
    {"type": "char_count", "min": 10, "max": 20},
    {"type": "sentence_count", "min": 2, "max": 4},
    {"type": "paragraph_count", "exact": 2},
    {"type": "bullets", "min": 3},
    {"type": "must_include", "words": ["甲", "乙"]},
    {"type": "must_exclude", "words": ["丙"]},
    {"type": "min_occurrences", "word": "x", "count": 2},
    {"type": "exact_keyword_count", "word": "x", "count": 1},
    {"type": "ordered_words", "words": ["a", "b"]},
    {"type": "start_with", "text": "好的，"},
    {"type": "end_with", "text": "以上。"},
    {"type": "json_valid", "required_keys": ["a"]},
    {"type": "case", "value": "upper"},
    {"type": "no_chars", "chars": ["，"]},
    {"type": "forbidden_letter", "letter": "z"},
    {"type": "language", "value": "en"},
    {"type": "wrapped", "start": "《", "end": "》", "word": "指南"},
])
def test_describe_constraint_is_chinese_and_matches_checker(c):
    d = checks.describe_constraint(c)
    assert isinstance(d, str) and d
    assert "未知约束" not in d
    ok, _ = checks.check_constraint(c, "")
    assert isinstance(ok, bool)


def test_score_constraints_partial_and_strict():
    cs = [{"type": "must_include", "words": ["OK"]}, {"type": "char_count", "max": 5}]
    r = checks.score_constraints(cs, "OK")
    assert r["pass"] is True and r["score"] == 1.0 and r["passed"] == 2 and r["total"] == 2
    r = checks.score_constraints(cs, "NO")
    assert r["pass"] is False and r["score"] == 0.5 and r["passed"] == 1 and r["total"] == 2
    assert [c["name"] for c in r["checks"]] == ["must_include", "char_count"]


def test_extract_json_variants():
    assert checks.extract_json('{"a": 1}') == ({"a": 1}, None)
    obj, err = checks.extract_json('```json\n{"a": 1, "b": [1, 2]}\n```')
    assert err is None and obj == {"a": 1, "b": [1, 2]}
    obj, err = checks.extract_json('这是结果：\n{"a": {"b": 2}} \n以上。')
    assert err is None and obj == {"a": {"b": 2}}
    # 字符串里的括号 / 嵌套结构不能被括号配平截断
    obj, err = checks.extract_json('prefix {"a": "x}y", "b": [1, {"c": 2}]} suffix')
    assert err is None and obj == {"a": "x}y", "b": [1, {"c": 2}]}
    obj, err = checks.extract_json("结果 [1, 2, 3] 完")
    assert err is None and obj == [1, 2, 3]
    for bad in ("", "   "):
        obj, err = checks.extract_json(bad)
        assert obj is None and err == "empty response"
    for bad in ("not json at all", "prefix {broken} suffix", '{"a": 1'):
        obj, err = checks.extract_json(bad)
        assert obj is None and err, bad


SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "role": {"type": "string", "enum": ["admin", "user"]},
        "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
        "meta": {"type": "object", "properties": {"active": {"type": "boolean"}},
                 "required": ["active"], "additionalProperties": False},
    },
    "required": ["name", "age", "role", "tags"],
    "additionalProperties": False,
}
VALID_INSTANCE = {"name": "Alice", "age": 30, "role": "admin", "tags": ["a", "b"],
                  "meta": {"active": True}}


def _mut(**kw):
    d = json.loads(json.dumps(VALID_INSTANCE))
    d.update(kw)
    return d


@pytest.mark.parametrize("inst,ok", [
    (VALID_INSTANCE, True),
    ({"name": "A", "age": 0, "role": "user", "tags": ["x"]}, True),
    ({"age": 30, "role": "admin", "tags": ["a"]}, False),                     # 缺 required
    (_mut(age="30"), False),                                                  # 类型错
    (_mut(age=True), False),                                                  # bool 不算 integer
    (_mut(age=-1), False),                                                    # minimum
    (_mut(age=151), False),                                                   # maximum
    (_mut(role="root"), False),                                               # enum
    (_mut(tags=[]), False),                                                   # minItems
    (_mut(tags=["a", "b", "c", "d"]), False),                                 # maxItems
    (_mut(tags="a"), False),                                                  # 数组类型
    (_mut(tags=["a", 1]), False),                                             # items 类型
    (_mut(extra=1), False),                                                   # additionalProperties
    (_mut(meta={"active": "yes"}), False),
    (_mut(meta={}), False),
    (_mut(meta={"active": True, "x": 1}), False),
])
def test_validate_json_schema(inst, ok):
    got_ok, errs = checks.validate_json_schema(inst, SCHEMA)
    assert got_ok is ok, errs
    assert isinstance(errs, list)
    if not ok:
        assert errs
    # 兜底实现（无 jsonschema 依赖时）语义一致
    mini = checks._mini_validate(inst, SCHEMA, "$")
    assert (len(mini) == 0) is ok, mini


def test_get_path_and_value_equal():
    obj = {"a": {"b": [10, {"c": 20}]}, "empty": {}}
    assert checks.get_path(obj, "a.b.0") == 10
    assert checks.get_path(obj, "a.b.1.c") == 20
    assert checks.get_path(obj, "empty") == {}
    with pytest.raises(KeyError):
        checks.get_path(obj, "a.x")
    with pytest.raises(IndexError):
        checks.get_path(obj, "a.b.5")

    assert checks.value_equal(True, True) is True
    assert checks.value_equal(1, True) is False        # want bool 时要求 got 也是 bool
    assert checks.value_equal(128.0000001, 128) is True
    assert checks.value_equal(129, 128) is False
    assert checks.value_equal("128.0", 128) is True
    assert checks.value_equal("abc", 128) is False
    assert checks.value_equal("  x ", "x") is True
    assert checks.value_equal([1, 2], [1, 2]) is True
    assert checks.value_equal({"a": 1}, {"a": 1}) is True


# =====================================================================
# suites：注册表 / 各套件构建
# =====================================================================


def test_resolve_suites():
    ALL = ["multi_if", "longbench_v2", "bfcl", "jsonschema_bench"]
    assert suites_mod.ALL_SUITES == ALL and len(suites_mod.ALL_SUITES) == 4
    assert set(suites_mod.MODULES) == set(ALL)
    # 默认 / open / all 都 = 4 个公开基准（55 题）
    assert suites_mod.resolve_suites(None) == ALL
    assert suites_mod.resolve_suites("") == ALL
    assert suites_mod.resolve_suites([]) == ALL
    assert suites_mod.resolve_suites("open") == ALL
    assert suites_mod.resolve_suites("all") == ALL
    assert suites_mod.resolve_suites("bfcl") == ["bfcl"]
    assert suites_mod.resolve_suites("multi_if,bfcl") == ["multi_if", "bfcl"]
    assert suites_mod.resolve_suites(["bfcl", "bfcl", "longbench_v2"]) == ["bfcl", "longbench_v2"]
    assert suites_mod.resolve_suites("all,bfcl") == ALL
    assert suites_mod.resolve_suites("open,bfcl") == ALL
    # 混写：按出现顺序去重（bfcl 在前 → bfcl 先，再补其余 3 个公开基准）
    assert suites_mod.resolve_suites("bfcl,open") == ["bfcl", "multi_if", "longbench_v2", "jsonschema_bench"]
    # 自建套件与 self 已删除
    for bad in ("tool_call", "instruction_following", "self", "self,bfcl", "bfcl,nope", "nope"):
        with pytest.raises(ValueError):
            suites_mod.resolve_suites(bad)


def _check_map(score):
    return {c["name"]: c for c in score["checks"]}


# =====================================================================
# client：fake session 下的解析 / 重试 / 错误分类
# =====================================================================


class FakeResp:
    def __init__(self, status=200, payload=None, headers=None, text=""):
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    def __init__(self, posts=None, gets=None):
        self.posts = list(posts or [])
        self.gets = list(gets or [])
        self.calls = []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"method": "POST", "url": url, "headers": headers,
                           "json": json, "timeout": timeout})
        r = self.posts.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    def get(self, url, headers=None, timeout=None):
        self.calls.append({"method": "GET", "url": url, "headers": headers,
                           "json": None, "timeout": timeout})
        r = self.gets.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _ok_payload(content="hi", reasoning="think", tool_calls=None, finish="stop",
                usage=None, reasoning_content=None, include_reasoning=True):
    msg = {"role": "assistant", "content": content}
    if include_reasoning and reasoning is not None:
        msg["reasoning"] = reasoning
    if reasoning_content is not None:
        msg["reasoning_content"] = reasoning_content
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    if usage is None:
        usage = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30,
                 "completion_tokens_details": {"reasoning_tokens": 7}}
    return {"id": "cmpl-1", "model": "m-served",
            "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
            "usage": usage}


def _client(sess, **kw):
    kw.setdefault("sleep", lambda s: None)
    return ChatClient("https://h/proxy/model/api", api_key="sk-test", model="m",
                      session_factory=lambda: sess, **kw)


def test_normalize_usage():
    assert normalize_usage(None) == {"prompt_tokens": 0, "completion_tokens": 0,
                                     "total_tokens": 0, "reasoning_tokens": 0}
    u = normalize_usage({"prompt_tokens": "5", "completion_tokens": 6, "total_tokens": 11,
                         "completion_tokens_details": {"reasoning_tokens": 4}})
    assert u == {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11,
                 "reasoning_tokens": 4}
    # 顶层 reasoning_tokens 兜底
    assert normalize_usage({"prompt_tokens": 1, "reasoning_tokens": 3})["reasoning_tokens"] == 3


def test_client_url_and_headers():
    c = ChatClient("https://h/proxy/model/api", api_key="sk-test", model="m")
    assert c.url("/chat/completions") == "https://h/proxy/model/api/v1/chat/completions"
    assert c.url("models") == "https://h/proxy/model/api/v1/models"
    assert ChatClient("https://h/v1/").url("/models") == "https://h/v1/models"
    assert ChatClient("https://h/").url("models") == "https://h/v1/models"
    assert c._headers() == {"Content-Type": "application/json",
                            "Authorization": "Bearer sk-test"}
    assert ChatClient("https://h")._headers() == {"Content-Type": "application/json"}


def test_client_chat_success_parses_reasoning_tool_calls_usage():
    calls = [{"id": "call_1", "type": "function",
              "function": {"name": "get_weather", "arguments": '{"city":"北京"}'}}]
    payload = _ok_payload(content="天气晴", reasoning="我先想一想", tool_calls=calls,
                          finish="tool_calls")
    sess = FakeSession(posts=[FakeResp(200, payload)])
    c = _client(sess)
    r = c.chat([{"role": "user", "content": "北京天气?"}], temperature=0.0, max_tokens=64,
               tools=[{"type": "function", "function": {"name": "get_weather"}}],
               tool_choice="auto", extra={"chat_template_kwargs": {"thinking": True},
                                          "temperature": 9.9})
    assert r.ok is True and r.status_code == 200
    assert r.content == "天气晴" and r.reasoning == "我先想一想"
    assert r.tool_calls == calls and r.finish_reason == "tool_calls"
    assert r.usage == {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30,
                       "reasoning_tokens": 7}
    assert r.attempts == 1 and r.error is None and r.error_type is None
    assert r.response_id == "cmpl-1" and r.model == "m-served"
    assert r.latency_s is not None and r.latency_s >= 0
    sent = sess.calls[0]
    assert sent["url"] == "https://h/proxy/model/api/v1/chat/completions"
    assert sent["headers"]["Authorization"] == "Bearer sk-test"
    body = sent["json"]
    assert body["model"] == "m" and body["messages"] == [{"role": "user", "content": "北京天气?"}]
    assert body["temperature"] == 0.0 and body["max_tokens"] == 64
    assert body["tool_choice"] == "auto" and len(body["tools"]) == 1
    # extra 里已存在的键不覆盖显式参数
    assert body["chat_template_kwargs"] == {"thinking": True}
    assert body["temperature"] == 0.0
    assert "response_format" not in body and "top_p" not in body and "seed" not in body


def test_client_chat_reasoning_content_fallback_and_content_variants():
    # reasoning_content 兜底
    sess = FakeSession(posts=[FakeResp(200, _ok_payload(
        reasoning_content="rc", include_reasoning=False))])
    r = _client(sess).chat([{"role": "user", "content": "x"}])
    assert r.ok is True and r.reasoning == "rc"

    # content 为多段数组
    payload = _ok_payload(content=None)
    payload["choices"][0]["message"]["content"] = [{"type": "text", "text": "ab"}, "cd"]
    sess = FakeSession(posts=[FakeResp(200, payload)])
    r = _client(sess).chat([{"role": "user", "content": "x"}])
    assert r.ok is True and r.content == "abcd"

    # content=None + tool_calls → content 归一为空串，reasoning 缺省为空串
    tc = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
    payload = _ok_payload(content=None, tool_calls=tc, include_reasoning=False)
    sess = FakeSession(posts=[FakeResp(200, payload)])
    r = _client(sess).chat([{"role": "user", "content": "x"}])
    assert r.ok is True and r.content == "" and r.reasoning == "" and r.tool_calls == tc

    # usage 缺失 → 全 0
    payload = _ok_payload()
    payload.pop("usage")
    sess = FakeSession(posts=[FakeResp(200, payload)])
    r = _client(sess).chat([{"role": "user", "content": "x"}])
    assert r.ok is True and r.usage == {"prompt_tokens": 0, "completion_tokens": 0,
                                        "total_tokens": 0, "reasoning_tokens": 0}


def test_client_retry_on_429_respects_retry_after():
    sleeps = []
    sess = FakeSession(posts=[
        FakeResp(429, {"error": {"message": "rate limited"}}, headers={"Retry-After": "2"}),
        FakeResp(200, _ok_payload()),
    ])
    c = ChatClient("https://h/api", api_key="k", model="m", max_retries=3,
                   sleep=sleeps.append, session_factory=lambda: sess)
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok is True and r.attempts == 2 and r.content == "hi"
    assert sleeps == [2.0]
    assert len(sess.calls) == 2


def test_client_retry_exhausted_on_500():
    sleeps = []
    sess = FakeSession(posts=[FakeResp(500, {"error": {"message": "boom"}})] * 3)
    c = ChatClient("https://h/api", api_key="k", model="m", max_retries=2,
                   backoff_base=1.5, sleep=sleeps.append, session_factory=lambda: sess)
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok is False and r.status_code == 500 and r.attempts == 3
    assert r.error_type == "http_error"
    assert r.error == "HTTP 500: boom"
    assert sleeps == [1.5, 3.0]
    assert len(sess.calls) == 3


def test_client_4xx_not_retried():
    for status, etype in ((400, "bad_request"), (401, "auth"), (403, "auth"),
                          (404, "not_found"), (422, "bad_request")):
        sleeps = []
        sess = FakeSession(posts=[FakeResp(status, {"error": {"message": "nope"}})])
        c = ChatClient("https://h/api", api_key="k", model="m", max_retries=3,
                       sleep=sleeps.append, session_factory=lambda: sess)
        r = c.chat([{"role": "user", "content": "x"}])
        assert r.ok is False and r.status_code == status and r.attempts == 1, status
        assert r.error_type == etype and r.error == "HTTP %d: nope" % status
        assert sleeps == [] and len(sess.calls) == 1


def test_client_network_error_retry_and_exhaust():
    sleeps = []
    sess = FakeSession(posts=[requests.ConnectionError("boom"), FakeResp(200, _ok_payload())])
    c = ChatClient("https://h/api", api_key="k", model="m", max_retries=2,
                   sleep=sleeps.append, session_factory=lambda: sess)
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok is True and r.attempts == 2 and sleeps == [1.5]

    sleeps = []
    sess = FakeSession(posts=[requests.ConnectionError("boom"), requests.Timeout("slow")])
    c = ChatClient("https://h/api", api_key="k", model="m", max_retries=1,
                   sleep=sleeps.append, session_factory=lambda: sess)
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok is False and r.error_type == "network" and r.attempts == 2
    assert r.status_code is None and "network error" in r.error and "slow" in r.error
    assert len(sleeps) == 1


def test_client_bad_json_and_bad_response():
    # 200 但响应不是 JSON → 重试
    sleeps = []
    sess = FakeSession(posts=[FakeResp(200, ValueError("not json")), FakeResp(200, _ok_payload())])
    c = ChatClient("https://h/api", api_key="k", model="m", max_retries=2,
                   sleep=sleeps.append, session_factory=lambda: sess)
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok is True and r.attempts == 2

    sleeps = []
    sess = FakeSession(posts=[FakeResp(200, ValueError("not json"))] * 2)
    c = ChatClient("https://h/api", api_key="k", model="m", max_retries=1,
                   sleep=sleeps.append, session_factory=lambda: sess)
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok is False and r.error_type == "bad_json" and r.attempts == 2

    # 200 但没有 choices → 不重试，bad_response
    sleeps = []
    sess = FakeSession(posts=[FakeResp(200, {"error": {"message": "oops"}})])
    c = ChatClient("https://h/api", api_key="k", model="m", max_retries=3,
                   sleep=sleeps.append, session_factory=lambda: sess)
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok is False and r.error_type == "bad_response" and r.attempts == 1
    assert "oops" in r.error and sleeps == []


def test_client_list_models_and_ping():
    sess = FakeSession(gets=[FakeResp(200, {"data": [{"id": "m1"}, {"id": "m2"}, {"x": 1}]})])
    c = _client(sess)
    assert c.list_models() == ["m1", "m2"]
    call = sess.calls[0]
    assert call["method"] == "GET" and call["url"] == "https://h/proxy/model/api/v1/models"
    assert call["headers"]["Authorization"] == "Bearer sk-test"

    sess = FakeSession(gets=[FakeResp(500, {"error": {"message": "down"}})])
    with pytest.raises(RuntimeError) as ei:
        _client(sess).list_models()
    assert "HTTP 500" in str(ei.value) and "down" in str(ei.value)

    sess = FakeSession(gets=[FakeResp(200, ValueError("x"))])
    with pytest.raises(RuntimeError):
        _client(sess).list_models()

    sess = FakeSession(posts=[FakeResp(200, _ok_payload(content="收到"))])
    r = _client(sess).ping()
    assert r.ok is True
    body = sess.calls[0]["json"]
    assert body["max_tokens"] == 64 and body["temperature"] == 0
    assert body["messages"] == [{"role": "user", "content": "只回复两个字：收到"}]


# =====================================================================
# runner：execute_case / 端到端落库 / 指纹 / dry-run / 校准
# =====================================================================


def _chat_ok(content="ok", reasoning="r" * 5000, tool_calls=None, finish_reason="stop",
             usage=None, latency_s=0.05):
    if usage is None:
        usage = {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16,
                 "reasoning_tokens": 3}
    return ChatResult(ok=True, status_code=200, content=content, reasoning=reasoning,
                      tool_calls=tool_calls or [], finish_reason=finish_reason,
                      usage=dict(usage), latency_s=latency_s, error=None, error_type=None,
                      model="fake-model", response_id="resp-1", attempts=1)


def _chat_err(error="HTTP 500: boom", status_code=500, error_type="http_error", attempts=3):
    return ChatResult(ok=False, status_code=status_code, content="", reasoning="",
                      tool_calls=[], finish_reason=None,
                      usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                             "reasoning_tokens": 0},
                      latency_s=0.01, error=error, error_type=error_type,
                      model="fake-model", response_id="", attempts=attempts)


class FakeChatClient:
    """按脚本返回 ChatResult；responder(messages, params) 返回 None 时用默认成功结果。"""

    def __init__(self, responder=None):
        self.calls = []
        self.responder = responder

    def chat(self, messages, **params):
        self.calls.append({"messages": [dict(m) for m in messages], "params": dict(params)})
        if self.responder is not None:
            r = self.responder(messages, params)
            if r is not None:
                return r
        return _chat_ok("ok")


EP = {"name": "fake-ep", "base_url": "http://127.0.0.1:9/v1", "model": "fake-model",
      "temperature": 0.0, "price_in": None, "price_out": None, "provider": "test"}


def _quiet(*a, **k):
    pass


# ---- 测试专用假套件（不依赖公开基准数据，只经 suites_mod.MODULES 注入） ----
def _demo_cases(seed=0, limit=None):
    cases = [{
        "case_key": "demo:%02d" % i, "suite": "demo",
        "kind": "single" if i < 2 else "other",
        "messages": [{"role": "user", "content": "Q%d" % i}],
        "request": {"max_tokens": 256}, "check": {"expect": "ok"},
        "meta": {"i": i},
    } for i in range(3)]
    return cases[:limit] if limit else cases


def _demo_score(case, output):
    if not output.get("ok"):
        return {"pass": False, "score": 0.0, "status": "error",
                "checks": [{"name": "request", "pass": False,
                            "detail": output.get("error") or "request failed"}]}
    expect = case["check"]["expect"]
    ok = output.get("content") == expect
    return {"pass": ok, "score": 1.0 if ok else 0.0,
            "checks": [{"name": "content", "pass": ok,
                        "detail": "content=%r expect=%r" % (output.get("content"), expect)}]}


def _demo_mt_cases(seed=0, limit=None):
    cases = [{
        "case_key": "demo_mt:00", "suite": "demo_mt", "kind": "multi",
        "turns": ["t1", "t2", "t3"], "request": {"max_tokens": 512},
        "check": {"expect": "ok"}, "meta": {},
    }]
    return cases[:limit] if limit else cases


def _demo_mt_score(case, output):
    if not output.get("ok"):
        return {"pass": False, "score": 0.0, "status": "error",
                "checks": [{"name": "request", "pass": False,
                            "detail": output.get("error") or "request failed"}]}
    replies = output.get("replies") or []
    ok = len(replies) == len(case["turns"]) and all(r == "ok" for r in replies)
    return {"pass": ok, "score": 1.0 if ok else 0.0,
            "checks": [{"name": "replies", "pass": ok, "detail": "replies=%r" % (replies,)}]}


class _DemoSuite:
    NAME = "demo"
    MAX_TOKENS = 256

    def default_cases(self, seed=0):
        return 3

    def build_cases(self, seed=0, limit=None, **opts):
        return _demo_cases(seed=seed, limit=limit)

    def score(self, case, output):
        return _demo_score(case, output)


class _DemoMultiSuite:
    NAME = "demo_mt"
    MAX_TOKENS = 512

    def default_cases(self, seed=0):
        return 1

    def build_cases(self, seed=0, limit=None, **opts):
        return _demo_mt_cases(seed=seed, limit=limit)

    def score(self, case, output):
        return _demo_mt_score(case, output)


@pytest.fixture
def demo_suites(monkeypatch):
    """向套件注册表注入两个测试假套件（不触碰真实 4 个公开基准，测试结束自动还原）。"""
    monkeypatch.setitem(suites_mod.MODULES, "demo", _DemoSuite())
    monkeypatch.setitem(suites_mod.MODULES, "demo_mt", _DemoMultiSuite())
    return _DemoSuite, _DemoMultiSuite


def test_gen_eval_id_and_fingerprint(store, demo_suites):
    rid = runner.gen_eval_id(store)
    assert re.fullmatch(r"E\d{17}", rid), rid
    assert store.has_eval_run(rid) is False

    plan = runner.build_plan(["demo"], seed=0, limit=2)
    assert list(plan) == ["demo"] and len(plan["demo"]) == 2
    fp1 = runner.dataset_fingerprint(plan, 0, 1)
    assert re.fullmatch(r"[0-9a-f]{16}", fp1)
    # 同参数可复现；seed / repeat 改变则不同
    assert runner.dataset_fingerprint(runner.build_plan(["demo"], seed=0, limit=2), 0, 1) == fp1
    assert runner.dataset_fingerprint(runner.build_plan(["demo"], seed=1, limit=2), 1, 1) != fp1
    assert runner.dataset_fingerprint(plan, 0, 2) != fp1
    assert runner.dataset_fingerprint(plan, 1, 1) != fp1
    # 套件范围不同指纹也不同（多了 demo_mt），但共同套件内单题 check 稳定
    fp_all = runner.dataset_fingerprint(runner.build_plan(["demo", "demo_mt"], seed=0), 0, 1)
    assert fp_all != fp1
    # 题面（messages/turns）参与指纹：改题干不改 case_key/check 也会换指纹
    import copy
    plan_mod = copy.deepcopy(plan)
    plan_mod["demo"][0]["messages"][0]["content"] += "（补充说明）"
    assert runner.dataset_fingerprint(plan_mod, 0, 1) != fp1
    assert runner.prompt_digest(plan_mod["demo"][0]) != runner.prompt_digest(plan["demo"][0])
    assert re.fullmatch(r"[0-9a-f]{12}", runner.prompt_digest(plan["demo"][0]))
    assert runner.prompt_digest(runner.build_plan(["demo"], seed=0, limit=2)["demo"][0]) \
        == runner.prompt_digest(plan["demo"][0])
    mt_plan = runner.build_plan(["demo_mt"], seed=0, limit=1)
    mt_mod = copy.deepcopy(mt_plan)
    mt_mod["demo_mt"][0]["turns"][0] += "（补充说明）"
    assert runner.dataset_fingerprint(mt_mod, 0, 1) != runner.dataset_fingerprint(mt_plan, 0, 1)
    assert runner.prompt_digest(mt_mod["demo_mt"][0]) != runner.prompt_digest(mt_plan["demo_mt"][0])


def test_run_eval_end_to_end(store, tmp_path, demo_suites):
    fc = FakeChatClient()
    run = runner.run_eval(store, EP, suites="demo", limit=3, seed=0,
                          conc=2, client=fc, log=_quiet)
    rid = run["id"]
    assert re.fullmatch(r"E\d{17}", rid)
    assert run["status"] == "ok" and run["endpoint"] == "fake-ep" and run["model"] == "fake-model"
    assert run["suites"] == ["demo"]
    assert run["started_at"] and run["finished_at"]
    s = run["summary"]
    t = s["totals"]
    cases = store.get_eval_cases(rid)
    assert len(cases) == 3 and len(fc.calls) == 3
    assert {c["status"] for c in cases} == {"ok"}
    # payload 记录题面摘要，供 eval-compare 判断同 case_key 是否同一道题
    assert all(re.fullmatch(r"[0-9a-f]{12}", (c.get("payload") or {}).get("prompt_sha") or "")
               for c in cases)
    assert t["cases"] == 3
    assert t["passed"] == sum(1 for c in cases if c["score"]["pass"])
    assert t["pass_rate"] == round(t["passed"] / 3, 4)
    assert t["errors"] == 0 and t["unsupported"] == 0 and t["truncated"] == 0
    assert t["requests"] == 3
    assert t["prompt_tokens"] == 33 and t["completion_tokens"] == 15
    assert t["reasoning_tokens"] == 9 and t["total_tokens"] == 48
    assert t["avg_latency_s"] == 0.05 and t["est_cost"] is None
    su = s["suites"]["demo"]
    assert su["label"] == "demo"          # 未知套件名回退为原名
    assert su["cases"] == 3 and su["dataset_cases"] == 3 and su["passed"] == t["passed"]
    assert su["score"] == round(sum(c["score"]["score"] for c in cases) / 3, 4)
    assert su["total_tokens"] == 48 and su["reasoning_tokens"] == 9 and su["avg_latency_s"] == 0.05
    assert su["est_cost"] is None
    assert sum(v["cases"] for v in su["by_kind"].values()) == 3
    assert s["dataset_fingerprint"] == run["config"]["dataset_fingerprint"]
    assert re.fullmatch(r"[0-9a-f]{16}", s["dataset_fingerprint"])
    assert s["seed"] == 0 and s["limit"] == 3 and s["repeat"] == 1
    assert s["temperature"] == 0.0 and s["options"] == {}
    assert s["endpoint"] == {"name": "fake-ep", "model": "fake-model",
                             "base_url": "http://127.0.0.1:9/v1", "provider": "test"}

    # 请求参数：temperature 取端点配置，max_tokens 取套件默认，不带 tools/response_format
    for call in fc.calls:
        p = call["params"]
        assert p["temperature"] == 0.0 and p["max_tokens"] == _DemoSuite.MAX_TOKENS
        assert set(p) == {"temperature", "max_tokens"}

    # 落库用例：payload 含 meta/check/prompt_sha/prompt_chars；reasoning 截断到 4000；usage 齐全
    for c in cases:
        assert c["suite"] == "demo" and c["kind"] in ("single", "other")
        assert set(c["payload"]) == {"meta", "check", "prompt_sha", "prompt_chars"}
        assert c["payload"]["prompt_chars"] > 0
        assert c["payload"]["check"] == {"expect": "ok"}
        assert c["payload"]["meta"]["i"] in (0, 1, 2)
        resp = c["response"]
        assert resp["ok"] is True and resp["content"] == "ok"
        assert len(resp["reasoning"]) == runner.RAW_KEEP_REASONING_CHARS
        assert resp["usage"]["prompt_tokens"] == 11 and resp["turns"] == 1
        assert resp["truncated"] is False and resp["finish_reason"] == "stop"
        assert c["raw_file"].endswith("demo.jsonl")
        assert c["duration_s"] == 0.05

    # 原始 JSONL 轨迹：每用例一行，含 prompt 快照与 output/score
    raw = os.path.join(os.path.dirname(store.db_path), "evals", rid, "demo.jsonl")
    assert c["raw_file"] == raw
    with open(raw, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    assert len(recs) == 3
    for rec in recs:
        assert rec["run_id"] == rid and rec["suite"] == "demo"
        assert rec["status"] == "ok" and rec["temperature"] == 0.0
        assert rec["prompt"]["messages"][0]["role"] == "user"
        assert rec["output"]["content"] == "ok"
        assert len(rec["output"]["reasoning"]) == runner.RAW_KEEP_REASONING_CHARS
        assert rec["score"]["pass"] in (True, False) and "checks" in rec["score"]
    assert {r["case_key"] for r in recs} == {c["case_key"] for c in cases}

    # 列表 / 查询 / 计数
    assert store.list_eval_runs()[0]["id"] == rid
    got = store.get_eval_run(rid, with_cases=True)
    assert len(got["cases"]) == 3 and got["summary"]["totals"]["cases"] == 3
    assert store.stats()["eval_runs"] == 1
    text = report.render_run(run)
    assert rid in text and "demo" in text and "合计" in text


def test_run_eval_repeat_produces_r1_r2(store, demo_suites):
    fc = FakeChatClient()
    run = runner.run_eval(store, EP, suites="demo_mt", limit=1, repeat=2, seed=0,
                          conc=2, client=fc, log=_quiet)
    rid = run["id"]
    cases = store.get_eval_cases(rid)
    assert [c["case_key"] for c in cases] == ["demo_mt:00#r1", "demo_mt:00#r2"]
    # 每轮 3 次请求 × 2 次采样 = 6 次
    assert len(fc.calls) == 6
    t = run["summary"]["totals"]
    assert t["cases"] == 2 and t["requests"] == 6 and t["prompt_tokens"] == 66
    assert t["completion_tokens"] == 30 and t["total_tokens"] == 96 and t["reasoning_tokens"] == 18
    for c in cases:
        assert c["response"]["turns"] == 3 and len(c["response"]["replies"]) == 3
        assert c["response"]["usage"]["prompt_tokens"] == 33
        assert c["response"]["usage"]["completion_tokens"] == 15
        assert c["response"]["usage"]["total_tokens"] == 48
        assert c["response"]["truncated"] is False
    raw = os.path.join(os.path.dirname(store.db_path), "evals", rid, "demo_mt.jsonl")
    with open(raw, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    assert sorted(r["case_key"] for r in recs) == ["demo_mt:00#r1", "demo_mt:00#r2"]
    # 指纹包含 repeat
    fp_expected = runner.dataset_fingerprint(
        runner.build_plan(["demo_mt"], seed=0, limit=1), 0, 2)
    assert run["summary"]["dataset_fingerprint"] == fp_expected
    assert run["config"]["repeat"] == 2


def test_run_eval_dry_does_not_call_or_persist(store, demo_suites):
    fc = FakeChatClient()
    r = runner.run_eval(store, EP, suites="demo", limit=2, seed=0, dry=True,
                        client=fc, log=_quiet)
    assert r["dry"] is True and r["suites"] == ["demo"]
    assert r["seed"] == 0 and r["limit"] == 2 and r["repeat"] == 1 and r["options"] == {}
    assert r["plan"]["demo"]["cases"] == 2
    assert r["plan"]["demo"]["kinds"] == {"single": 2}
    assert r["plan"]["demo"]["sample_keys"] == ["demo:00", "demo:01"]
    fp_expected = runner.dataset_fingerprint(
        runner.build_plan(["demo"], seed=0, limit=2), 0, 1)
    assert r["dataset_fingerprint"] == fp_expected
    assert fc.calls == []
    assert store.list_eval_runs() == []
    assert not os.path.exists(os.path.join(os.path.dirname(store.db_path), "evals"))


def test_run_eval_request_error_and_unsupported(store, demo_suites, bench_cache, monkeypatch):
    # 1) 请求失败 → status=error，计入 errors（不是 unsupported），run 本身仍 ok
    fc = FakeChatClient(responder=lambda m, p: _chat_err())
    run = runner.run_eval(store, EP, suites="demo", limit=1, seed=0, client=fc, log=_quiet)
    t = run["summary"]["totals"]
    assert run["status"] == "ok" and t["cases"] == 1 and t["errors"] == 1
    assert t["unsupported"] == 0 and t["passed"] == 0
    case = store.get_eval_cases(run["id"])[0]
    assert case["status"] == "error" and case["case_key"] == "demo:00"
    assert case["response"]["ok"] is False and case["response"]["error"] == "HTTP 500: boom"
    assert case["response"]["status_code"] == 500
    assert case["score"]["pass"] is False and case["score"]["checks"][0]["name"] == "request"
    assert "status" not in case["score"]          # status 被 runner 提走存到列里
    assert run["summary"]["suites"]["demo"]["errors"] == 1

    # 2) jsonschema_bench：评分时校验器异常（远程 $ref 等）→ status=unsupported，不计 errors
    # （只替换评分阶段的 _validate；建题池仍用真实 jsonschema 校验 schema 合法性）
    _write_jsb(bench_cache)
    monkeypatch.setattr(jsb_suite, "_validate",
                        lambda obj, schema: (False, [], RuntimeError("remote ref not allowed")))
    fc = FakeChatClient(responder=lambda m, p: _chat_ok('{"k": "v"}', reasoning=""))
    run = runner.run_eval(store, EP, suites="jsonschema_bench", limit=1, seed=0, client=fc,
                          log=_quiet)
    t = run["summary"]["totals"]
    assert t["cases"] == 1 and t["unsupported"] == 1 and t["errors"] == 0 and t["passed"] == 0
    case = store.get_eval_cases(run["id"])[0]
    assert case["case_key"] == "jsb:github_ultra:ultra_1"
    assert case["status"] == "unsupported" and case["suite"] == "jsonschema_bench"
    assert case["score"]["pass"] is False and case["score"]["score"] == 0.0
    su = run["summary"]["suites"]["jsonschema_bench"]
    assert su["unsupported"] == 1 and su["errors"] == 0
    # 请求只带通用参数：不启用 response_format / tools
    assert set(fc.calls[0]["params"]) == {"temperature", "max_tokens"}
    assert fc.calls[0]["params"]["max_tokens"] == jsb_suite.MAX_TOKENS


def test_execute_case_multi_turn_accumulates_and_tracks_messages(demo_suites):
    case = suites_mod.build_cases("demo_mt", seed=0, limit=1)[0]
    fc = FakeChatClient()
    out = runner.execute_case(fc, case, 0.0)
    assert out["ok"] is True and out["requests"] == 3 and out["turns"] == 3
    assert len(out["replies"]) == 3 and out["replies"] == ["ok"] * 3
    assert out["finish_reasons"] == ["stop"] * 3 and out["truncated"] is False
    assert out["usage"] == {"prompt_tokens": 33, "completion_tokens": 15,
                            "total_tokens": 48, "reasoning_tokens": 9}
    assert out["content"] == "ok"
    # 每轮 messages 逐步累积：user / (user, assistant, user) / 5 条
    assert [len(c["messages"]) for c in fc.calls] == [1, 3, 5]
    assert fc.calls[0]["messages"][0] == {"role": "user", "content": case["turns"][0]}
    assert fc.calls[1]["messages"][1] == {"role": "assistant", "content": "ok"}
    assert fc.calls[1]["messages"][2] == {"role": "user", "content": case["turns"][1]}
    for c in fc.calls:
        assert c["params"]["temperature"] == 0.0
        assert c["params"]["max_tokens"] == _DemoMultiSuite.MAX_TOKENS


def test_execute_case_multi_turn_failure_midway(demo_suites):
    case = suites_mod.build_cases("demo_mt", seed=0, limit=1)[0]
    state = {"n": 0}

    def responder(messages, params):
        state["n"] += 1
        if state["n"] == 2:
            return _chat_err(error="HTTP 500: mid fail", attempts=1)
        return _chat_ok("hi", reasoning="")

    fc = FakeChatClient(responder=responder)
    out = runner.execute_case(fc, case, 0.0)
    assert out["ok"] is False and out["error"] == "HTTP 500: mid fail"
    assert out["error_type"] == "http_error" and out["status_code"] == 500
    assert out["requests"] == 2 and out["turns"] == 2 and out["failed_turn"] == 2
    assert out["replies"] == ["hi"] and out["content"] == ""
    assert out["truncated"] is False
    assert out["usage"]["prompt_tokens"] == 11        # 只累计成功的那一轮
    # 失败的多轮用例打分 → request 失败
    r = suites_mod.score("demo_mt", case, out)
    assert r["pass"] is False and r["score"] == 0.0 and r["checks"][0]["name"] == "request"
    assert r["status"] == "error"


# =====================================================================
# report：McNemar / 配对对比 / 文本渲染
# =====================================================================


def test_mcnemar_exact_known_values():
    assert report.mcnemar_exact(0, 0) == 1.0
    assert report.mcnemar_exact(1, 0) == 1.0
    assert report.mcnemar_exact(1, 1) == 1.0            # 2 * 3/4 = 1.5 → 截到 1.0
    assert report.mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert report.mcnemar_exact(5, 0) == report.mcnemar_exact(0, 5)
    assert report.mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert report.mcnemar_exact(2, 8) == pytest.approx(0.109375)
    assert report.mcnemar_exact(8, 2) == report.mcnemar_exact(2, 8)


def _resp(tokens=100, latency=1.0):
    return {"ok": True, "content": "x",
            "usage": {"total_tokens": tokens, "prompt_tokens": tokens - 10,
                      "completion_tokens": 10, "reasoning_tokens": 1},
            "latency_s": latency}


def _check_of(check=None):
    return {"check": check if check is not None else {"scenario": "single"}, "meta": {}}


def _mk_saved_run(store, rid, rows, fp="fp-a", seed=0, repeat=1, suites_summary=None):
    n = len(rows)
    passed = sum(1 for r in rows if r["pass"])
    summary = {
        "suites": suites_summary or {},
        "totals": {"cases": n, "passed": passed,
                   "pass_rate": round(passed / n, 4) if n else 0.0,
                   "errors": 0, "unsupported": 0, "truncated": 0, "requests": n,
                   "prompt_tokens": 90 * n, "completion_tokens": 10 * n,
                   "reasoning_tokens": n, "total_tokens": 100 * n,
                   "avg_latency_s": 1.0, "est_cost": None},
        "dataset_fingerprint": fp, "seed": seed, "limit": None, "repeat": repeat,
        "temperature": 0.0,
        "endpoint": {"name": "ep-x", "model": "model-x", "base_url": "https://x/api",
                     "provider": "test"},
        "options": {}, "duration_s": 1.5,
    }
    run = {"id": rid, "endpoint": "ep-x", "model": "model-x",
           "collected_at": "2026-01-01 00:00:00", "status": "ok",
           "suites": sorted({r["suite"] for r in rows}),
           "config": {"seed": seed, "limit": None, "repeat": repeat, "conc": 2,
                      "temperature": 0.0, "options": {}, "dataset_fingerprint": fp},
           "summary": summary, "error": None, "started_at": "2026-01-01 00:00:00",
           "finished_at": "2026-01-01 00:00:02"}
    store.save_eval_run(run)          # eval_cases 有外键指向 eval_runs，先存运行再存用例
    for r in rows:
        store.save_eval_case({
            "run_id": rid, "case_key": r["key"], "suite": r["suite"],
            "kind": r.get("kind", "k"), "status": r.get("status", "ok"),
            "payload": r.get("payload", _check_of()),
            "response": r.get("response", _resp()),
            "score": {"pass": r["pass"], "score": r["score"],
                      "checks": r.get("checks", [] if r["pass"] else
                                      [{"name": "c1", "pass": False, "detail": "bad"}])},
            "raw_file": "", "duration_s": 0.1})
    return run


def _suite_summary(tokens=0, reasoning=0, latency=0.0, cases=0, passed=0, **kw):
    d = {"total_tokens": tokens, "reasoning_tokens": reasoning, "avg_latency_s": latency,
         "cases": cases, "passed": passed, "pass_rate": 0.0, "score": 0.0, "errors": 0,
         "unsupported": 0, "truncated": 0, "prompt_tokens": 0, "completion_tokens": 0,
         "requests": cases, "by_kind": {}, "est_cost": None}
    d.update(kw)
    return d


A_SUITES = {"bfcl": _suite_summary(500, 40, 1.5, cases=4, passed=3,
                                   pass_rate=0.75, score=0.875)}
A_ROWS = [
    {"key": "bfcl:00:single", "suite": "bfcl", "pass": True, "score": 1.0,
     "response": _resp(100, 1.0)},
    {"key": "bfcl:01:single", "suite": "bfcl", "pass": False, "score": 0.5,
     "response": _resp(200, 2.0),
     "checks": [{"name": "tool:get_weather", "pass": False, "detail": "args mismatch"}]},
    {"key": "bfcl:02:single", "suite": "bfcl", "pass": True, "score": 1.0,
     "response": _resp(100, 1.0)},
    {"key": "bfcl:03:single", "suite": "bfcl", "pass": True, "score": 1.0,
     "response": _resp(100, 1.0)},
]
B_SUITES = {"bfcl": _suite_summary(250, 20, 1.0, cases=3, passed=2),
            "jsonschema_bench": _suite_summary(40, 2, 0.4, cases=1, passed=0)}
B_ROWS = [
    {"key": "bfcl:00:single", "suite": "bfcl", "pass": False, "score": 0.0,
     "response": _resp(50, 0.5)},
    {"key": "bfcl:01:single", "suite": "bfcl", "pass": True, "score": 1.0,
     "response": _resp(100, 1.0)},
    {"key": "bfcl:02:single", "suite": "bfcl", "pass": True, "score": 1.0,
     "response": _resp(100, 1.0)},
    {"key": "jsb:00:github_ultra:u1", "suite": "jsonschema_bench", "pass": False, "score": 0.0,
     "response": _resp(40, 0.4)},
]


def test_compare_runs_paired_stats_and_render(store):
    ra = _mk_saved_run(store, "EA000000000000001", A_ROWS, fp="fp-a", suites_summary=A_SUITES)
    rb = _mk_saved_run(store, "EB000000000000001", B_ROWS, fp="fp-a", suites_summary=B_SUITES)
    cmp = report.compare_runs(store, ra["id"], rb["id"])
    assert cmp["a"]["id"] == ra["id"] and cmp["b"]["id"] == rb["id"]
    assert cmp["a"]["dataset_fingerprint"] == "fp-a" and cmp["b"]["dataset_fingerprint"] == "fp-a"
    assert cmp["warnings"] == []
    assert cmp["check_mismatch"] == 0
    assert cmp["unpaired_a"] == 1 and cmp["unpaired_b"] == 1

    st = cmp["suites"]["bfcl"]
    assert st["label"] == "BFCL v4 函数调用 AST（Berkeley 开源基准）"
    assert st["n_paired"] == 3
    assert st["a_pass"] == 2 and st["b_pass"] == 2
    assert st["a_pass_rate"] == round(2 / 3, 4) and st["b_pass_rate"] == round(2 / 3, 4)
    assert st["delta_pass_rate"] == 0.0
    assert st["a_only"] == 1 and st["b_only"] == 1
    assert st["both_pass"] == 1 and st["both_fail"] == 0
    assert st["agree_rate"] == round(1 / 3, 4)      # 只有 bfcl:02 双方结论一致（同过）
    assert st["mcnemar_p"] == 1.0
    assert st["a_mean_score"] == 0.8333 and st["b_mean_score"] == 0.6667
    assert st["delta_mean_score"] == -0.1667
    assert st["median_token_ratio_a_over_b"] == 2.0
    assert st["median_token_ratio_when_both_pass"] == 1.0
    assert st["median_latency_ratio_a_over_b"] == 2.0
    assert st["a_only_cases"] == 1 and st["b_only_cases"] == 0
    assert st["a_tokens"] == 500 and st["b_tokens"] == 250
    assert st["a_reasoning_tokens"] == 40 and st["b_reasoning_tokens"] == 20
    assert st["a_avg_latency_s"] == 1.5 and st["b_avg_latency_s"] == 1.0

    js = cmp["suites"]["jsonschema_bench"]
    assert js["label"] == "JSONSchemaBench 真实 schema 原生合规（EPFL 开源基准）"
    assert js["n_paired"] == 0 and js["a_only_cases"] == 0 and js["b_only_cases"] == 1
    assert js["a_tokens"] == 0 and js["b_tokens"] == 40

    tot = cmp["total"]
    assert tot["n_paired"] == 3 and tot["a_pass"] == 2 and tot["b_pass"] == 2
    assert tot["a_only"] == 1 and tot["b_only"] == 1 and tot["both_pass"] == 1
    assert tot["mcnemar_p"] == 1.0 and tot["median_token_ratio_a_over_b"] == 2.0
    assert tot["a_mean_score"] == 0.8333 and tot["b_mean_score"] == 0.6667

    # 文本渲染
    txt = report.render_compare(cmp)
    assert "配对对比" in txt and ra["id"] in txt and rb["id"] in txt
    assert "A独胜" in txt and "McNemar" in txt and "合计" in txt
    assert "75.0%" in txt and "66.7%" in txt or "75.0%" in txt
    assert "bfcl" in txt and "jsonschema_bench" in txt
    assert "无配对用例（A 独有 0 / B 独有 1" in txt
    assert "未配对: A 独有 1 条, B 独有 1 条" in txt
    assert "⚠" not in txt

    # 单次运行报告
    txt = report.render_run(ra)
    assert ra["id"] in txt and "model-x" in txt and "ep-x" in txt
    assert "bfcl" in txt and "合计" in txt and "75.0%" in txt
    assert "seed=0 limit=None repeat=1 conc=2 temperature=0.0" in txt
    assert "指纹=fp-a" in txt
    assert "kinds:" not in txt                         # 只有 1 种 kind 时不展开
    txt = report.render_run(ra, failures_only=True)
    assert "未通过用例（0 / 0）" in txt             # 没带 cases 的 run 无法列出失败用例
    ra_cases = store.get_eval_run(ra["id"], with_cases=True)
    txt = report.render_run(ra_cases, failures_only=True)
    assert "未通过用例（1 / 4）" in txt
    assert "bfcl:01:single" in txt and "tool:get_weather→args mismatch" in txt
    assert "content: x" in txt
    # without cases → failures 列表为空
    ra_plain = store.get_eval_run(ra["id"])
    assert "未通过用例（0 / 0）" in report.render_run(ra_plain, failures_only=True)
    assert report.render_run(store.get_eval_run(rb["id"])).count("jsonschema_bench") >= 1


def test_compare_runs_warnings_and_check_mismatch(store):
    ra = _mk_saved_run(store, "EAAAAAAAAAAAAAA1", A_ROWS, fp="fp-a", suites_summary=A_SUITES)

    # 1) 同 case_key 但 check 不一致 → 排除配对并 warning
    c_rows = [
        {"key": "bfcl:00:single", "suite": "bfcl", "pass": True, "score": 1.0},
        {"key": "bfcl:01:single", "suite": "bfcl", "pass": True, "score": 1.0,
         "payload": _check_of({"scenario": "different"})},
        {"key": "bfcl:02:single", "suite": "bfcl", "pass": True, "score": 1.0},
    ]
    rc = _mk_saved_run(store, "ECCCCCCCCCCCCCCC1", c_rows, fp="fp-a",
                       suites_summary={"bfcl": _suite_summary(300, 3, 1.0, 3, 3)})
    cmp = report.compare_runs(store, ra["id"], rc["id"])
    assert cmp["check_mismatch"] == 1
    assert cmp["unpaired_a"] == 2 and cmp["unpaired_b"] == 1        # A: bfcl:01(check 不同) + bfcl:03；C: bfcl:01
    assert cmp["total"]["n_paired"] == 2
    assert cmp["total"]["a_pass"] == 2 and cmp["total"]["b_pass"] == 2
    assert len(cmp["warnings"]) == 1 and "约束定义" in cmp["warnings"][0]
    assert "bfcl:01:single" in cmp["warnings"][0]
    txt = report.render_compare(cmp)
    assert "其中同 case_key 但 check 不同被排除 1 条" in txt

    # 2) repeat>1 提示（指纹相同，仅 repeat 不同）
    d_rows = [{"key": k, "suite": "bfcl", "pass": True, "score": 1.0}
              for k in ("bfcl:00:single", "bfcl:01:single", "bfcl:02:single")]
    rd = _mk_saved_run(store, "EDDDDDDDDDDDDDDD1", d_rows, fp="fp-a", repeat=2,
                       suites_summary={"bfcl": _suite_summary(300, 3, 1.0, 3, 3)})
    cmp = report.compare_runs(store, ra["id"], rd["id"])
    assert len(cmp["warnings"]) == 1 and "repeat>1" in cmp["warnings"][0]
    assert cmp["total"]["n_paired"] == 3

    # 2b) 同 case_key / 同 check，但题面摘要不同（题干改过）→ 排除配对并 warning
    def _with_sha(key, sha):
        return {"key": key, "suite": "bfcl", "pass": True, "score": 1.0,
                "payload": {"check": {"scenario": "single"}, "meta": {}, "prompt_sha": sha}}

    p_rows_a = [_with_sha("bfcl:00:single", "aaaaaaaaaaaa"), _with_sha("bfcl:01:single", "bbbbbbbbbbbb"),
                _with_sha("bfcl:02:single", "cccccccccccc")]
    p_rows_b = [_with_sha("bfcl:00:single", "aaaaaaaaaaaa"), _with_sha("bfcl:01:single", "bbbbbbbbbbbb"),
                _with_sha("bfcl:02:single", "cccccccccccc")]
    rp_a = _mk_saved_run(store, "EPAAAAAAAAAAAAA1", p_rows_a, fp="fp-p",
                         suites_summary={"bfcl": _suite_summary(300, 3, 1.0, 3, 3)})
    rp_b = _mk_saved_run(store, "EPBBBBBBBBBBBBB1", p_rows_b, fp="fp-p",
                         suites_summary={"bfcl": _suite_summary(300, 3, 1.0, 3, 3)})
    cmp = report.compare_runs(store, rp_a["id"], rp_b["id"])
    assert cmp["total"]["n_paired"] == 3 and cmp["prompt_mismatch"] == 0 and cmp["warnings"] == []

    p_rows_c = [_with_sha("bfcl:00:single", "aaaaaaaaaaaa"), _with_sha("bfcl:01:single", "XXXXbbbbbbbb"),
                _with_sha("bfcl:02:single", "cccccccccccc")]
    rp_c = _mk_saved_run(store, "EPCCCCCCCCCCCCC1", p_rows_c, fp="fp-p",
                         suites_summary={"bfcl": _suite_summary(300, 3, 1.0, 3, 3)})
    cmp = report.compare_runs(store, rp_a["id"], rp_c["id"])
    assert cmp["prompt_mismatch"] == 1 and cmp["check_mismatch"] == 0
    assert cmp["total"]["n_paired"] == 2
    assert cmp["unpaired_a"] == 1 and cmp["unpaired_b"] == 1
    assert any("题面" in w and "bfcl:01:single" in w for w in cmp["warnings"])
    txt = report.render_compare(cmp)
    assert "题面不同被排除 1 条" in txt
    # 旧记录没有 prompt_sha → 退回只比 check，不误排除
    cmp = report.compare_runs(store, rp_a["id"], rd["id"])
    assert cmp["prompt_mismatch"] == 0 and cmp["total"]["n_paired"] == 3

    # 3) 指纹 / seed 不一致 → warning；完全没有可配对用例
    e_rows = [{"key": "zz:01", "suite": "bfcl", "pass": True, "score": 1.0}]
    re_ = _mk_saved_run(store, "EEEEEEEEEEEEEEE1", e_rows, fp="fp-e", seed=5,
                        suites_summary={"bfcl": _suite_summary(50, 1, 0.5, 1, 1)})
    cmp = report.compare_runs(store, ra["id"], re_["id"])
    assert cmp["total"]["n_paired"] == 0
    assert cmp["unpaired_a"] == 4 and cmp["unpaired_b"] == 1
    assert any("指纹不一致" in w for w in cmp["warnings"])
    assert cmp["suites"]["bfcl"]["n_paired"] == 0
    assert cmp["suites"]["bfcl"]["median_token_ratio_a_over_b"] is None
    txt = report.render_compare(cmp)
    assert "没有任何可配对的用例" in txt
    assert len(cmp["warnings"]) == 1 and "指纹不一致" in cmp["warnings"][0]

    # 不存在的运行
    with pytest.raises(ValueError):
        report.compare_runs(store, ra["id"], "E-NOT-EXIST")
    with pytest.raises(ValueError):
        report.compare_runs(store, "E-NOT-EXIST", ra["id"])


def test_render_run_with_kinds_and_cost():
    run = {
        "id": "EX", "endpoint": "ep", "model": "m", "status": "ok",
        "started_at": "t0", "finished_at": "t1", "config": {},
        "summary": {
            "suites": {
                "bfcl": {
                    "cases": 3, "passed": 2, "pass_rate": 0.6667, "score": 0.8,
                    "errors": 1, "unsupported": 0, "truncated": 1,
                    "prompt_tokens": 1500, "completion_tokens": 600,
                    "reasoning_tokens": 300, "total_tokens": 2100,
                    "avg_latency_s": 2.5, "est_cost": 0.0123,
                    "by_kind": {"single": {"cases": 2, "passed": 2, "pass_rate": 1.0, "score": 1.0},
                                "parallel": {"cases": 1, "passed": 0, "pass_rate": 0.0, "score": 0.4}},
                },
            },
            "totals": {"cases": 3, "passed": 2, "pass_rate": 0.6667, "errors": 1,
                       "unsupported": 0, "truncated": 1, "prompt_tokens": 1500,
                       "completion_tokens": 600, "reasoning_tokens": 300,
                       "total_tokens": 2100, "avg_latency_s": 2.5, "est_cost": 0.0123},
            "dataset_fingerprint": "abcd1234abcd1234", "duration_s": 9.9,
            "endpoint": {"base_url": "https://x/api", "provider": "vllm"},
            "options": {},
        },
    }
    txt = report.render_run(run)
    assert "EX" in txt and "状态=ok" in txt
    assert "Base: https://x/api  供应商: vllm" in txt
    assert "长上下文" not in txt
    assert "kinds: single 2/2  parallel 0/1" in txt
    assert "估算成本: ¥0.0123" in txt
    assert "估算总成本: ¥0.0123" in txt
    assert "66.7%" in txt and "50.0%" in txt
    assert "推理 token 300，占 completion 的 50.0%" in txt
    assert "合计" in txt and "1500" in txt and "600" in txt and "2.50" in txt


# =====================================================================
# service：端点配置 / 服务层编排
# =====================================================================


def test_mask_secret_and_public_endpoint():
    assert mask_secret("") == ""
    assert mask_secret(None) == ""
    assert mask_secret("abc") == "ab***"
    assert mask_secret("sk-1234567890") == "sk-123…7890"

    ep = {"name": "e", "api_key": "sk-1234567890abcdef", "base_url": "https://x/api",
          "model": "m", "extra": {"note": "n"}}
    pub = public_endpoint(ep)
    assert "api_key" not in pub
    assert pub["has_key"] is True and pub["api_key_masked"] == "sk-123…cdef"
    assert "sk-1234567890abcdef" not in json.dumps(pub, ensure_ascii=False)
    assert ep["api_key"] == "sk-1234567890abcdef"          # 不修改入参

    pub = public_endpoint({"name": "e2", "api_key": ""})
    assert pub["has_key"] is False and pub["api_key_masked"] == "" and "api_key" not in pub
    assert public_endpoint(None) is None


def test_normalize_endpoint_defaults_and_full(monkeypatch):
    ep = normalize_endpoint({"name": "ep-1", "base_url": "https://example.com/api/", "model": "m1"})
    assert ep["base_url"] == "https://example.com/api"
    assert ep["temperature"] == 0.0 and ep["display_name"] == "ep-1" and ep["provider"] == ""
    assert ep["api_key"] == ""
    assert ep["context_window"] is None and ep["max_tokens"] is None
    assert ep["price_in"] is None and ep["price_out"] is None and ep["extra"] == {}

    ep = normalize_endpoint({"name": "ds.v41-prod_1", "display_name": "显示", "provider": "vllm",
                             "base_url": " https://h/proxy/model/api ", "api_key": " sk-abcdef123456 ",
                             "model": "DeepSeek-V4.1-Flash", "context_window": "262144",
                             "max_tokens": "32764", "temperature": "0.2", "price_in": "1.5",
                             "price_out": 2, "extra": {"note": "x"}})
    assert ep["api_key"] == "sk-abcdef123456"
    assert ep["context_window"] == 262144 and ep["max_tokens"] == 32764
    assert ep["temperature"] == 0.2 and ep["price_in"] == 1.5 and ep["price_out"] == 2.0
    assert ep["extra"] == {"note": "x"} and ep["base_url"] == "https://h/proxy/model/api"

    # 非法数值回退默认值
    ep = normalize_endpoint({"name": "ep-2", "base_url": "https://x", "model": "m",
                             "context_window": "abc", "max_tokens": "", "temperature": "hot",
                             "price_in": "n/a", "extra": "not-a-dict"})
    assert ep["context_window"] is None and ep["max_tokens"] is None
    assert ep["temperature"] == 0.0 and ep["price_in"] is None and ep["extra"] == {}

    # api_key_env：从环境变量读 key；显式 api_key 优先
    monkeypatch.setenv("EVALS_TEST_API_KEY", "sk-from-env-0001")
    ep = normalize_endpoint({"name": "ep-3", "base_url": "https://x", "model": "m",
                             "api_key_env": "EVALS_TEST_API_KEY"})
    assert ep["api_key"] == "sk-from-env-0001"
    ep = normalize_endpoint({"name": "ep-3", "base_url": "https://x", "model": "m",
                             "api_key": "sk-explicit-0002", "api_key_env": "EVALS_TEST_API_KEY"})
    assert ep["api_key"] == "sk-explicit-0002"
    monkeypatch.delenv("EVALS_TEST_API_KEY", raising=False)
    ep = normalize_endpoint({"name": "ep-3", "base_url": "https://x", "model": "m",
                             "api_key_env": "EVALS_TEST_API_KEY"})
    assert ep["api_key"] == ""


@pytest.mark.parametrize("bad", [
    {"name": "a", "base_url": "https://x", "model": "m"},               # 名字太短
    {"name": "bad name", "base_url": "https://x", "model": "m"},        # 空格
    {"name": "-lead", "base_url": "https://x", "model": "m"},           # 非字母数字开头
    {"name": "ok-name", "base_url": "ftp://x", "model": "m"},           # 协议
    {"name": "ok-name", "base_url": "", "model": "m"},
    {"name": "ok-name", "base_url": "https://x", "model": ""},           # 缺 model
    {"name": "ok-name", "base_url": "https://x"},
    {"name": "x" * 60, "base_url": "https://x", "model": "m"},           # 名字太长
    {"base_url": "https://x", "model": "m"},
])
def test_normalize_endpoint_rejects(bad):
    with pytest.raises(ValueError):
        normalize_endpoint(bad)


def test_service_sync_save_delete(store, tmp_path, monkeypatch):
    cfg = tmp_path / "endpoints.json"
    cfg.write_text(json.dumps({"endpoints": [
        {"name": "ep-a", "base_url": "https://a/api", "model": "m-a",
         "api_key": "sk-aaaa11112222"},
        {"name": "ep-b", "base_url": "https://b/api", "model": "m-b",
         "api_key_env": "EVALS_TEST_KEY_XYZ"},
        {"name": "bad name!", "base_url": "https://c/api", "model": "m-c"},
    ]}), encoding="utf-8")
    monkeypatch.setenv("EVALS_TEST_KEY_XYZ", "sk-bbbb33334444")
    svc = EvalService(store, config_path=str(cfg))
    logs = []
    assert svc.sync_from_config(log=logs.append) == ["ep-a", "ep-b"]
    assert any("跳过非法端点" in x for x in logs)
    assert [e["name"] for e in svc.list_endpoints()] == ["ep-a", "ep-b"]
    assert svc.get_endpoint("ep-b")["api_key"] == "sk-bbbb33334444"
    assert svc.get_endpoint("bad name!") is None
    # 再次同步幂等
    assert svc.sync_from_config() == ["ep-a", "ep-b"]
    assert len(svc.list_endpoints()) == 2

    # 文件不存在 / 内容非法：返回空、不抛异常
    svc2 = EvalService(store, config_path=str(tmp_path / "missing.json"))
    assert svc2.sync_from_config() == []
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text("{not json", encoding="utf-8")
    logs = []
    assert EvalService(store, config_path=str(bad_cfg)).sync_from_config(log=logs.append) == []
    assert any("读取" in x for x in logs)

    # 保存：更新时不回传 key 则保留旧值
    ep = svc.save_endpoint({"name": "ep-a", "base_url": "https://a2/api", "model": "m-a2",
                            "api_key": ""})
    assert ep["api_key"] == "sk-aaaa11112222"
    got = svc.get_endpoint("ep-a")
    assert got["base_url"] == "https://a2/api" and got["api_key"] == "sk-aaaa11112222"
    assert got["model"] == "m-a2"
    # 显式新 key 覆盖
    svc.save_endpoint({"name": "ep-a", "base_url": "https://a2/api", "model": "m-a2",
                       "api_key": "sk-new99998888"})
    assert svc.get_endpoint("ep-a")["api_key"] == "sk-new99998888"
    # 新端点
    svc.save_endpoint({"name": "ep-c", "base_url": "https://c/api", "model": "m-c"})
    assert [e["name"] for e in svc.list_endpoints()] == ["ep-a", "ep-b", "ep-c"]
    # 非法配置
    with pytest.raises(ValueError):
        svc.save_endpoint({"name": "x", "base_url": "https://x", "model": "m"})
    # 删除
    assert svc.delete_endpoint("ep-c") is True
    assert svc.get_endpoint("ep-c") is None
    assert svc.delete_endpoint("ep-c") is False
    assert [e["name"] for e in svc.list_endpoints()] == ["ep-a", "ep-b"]


def test_service_test_endpoint(store, svc, monkeypatch):
    svc.save_endpoint({"name": "ep-t", "base_url": "https://t/api", "model": "m",
                       "api_key": "sk-1234567890"})
    seen = {}

    class FakeC:
        def __init__(self, ep, timeout):
            seen["base"] = ep["base_url"]
            seen["timeout"] = timeout
            seen["key"] = ep["api_key"]

        def list_models(self):
            return {"ok": True, "status_code": 200, "models": ["m", "m2"],
                    "error": None, "latency_s": 0.01}

    monkeypatch.setattr(runner, "client_from_endpoint", lambda ep, timeout=600: FakeC(ep, timeout))
    r = svc.test_endpoint("ep-t")
    assert r["ok"] is True and r["models"] == ["m", "m2"] and r["status_code"] == 200
    assert seen == {"base": "https://t/api", "timeout": 30, "key": "sk-1234567890"}
    with pytest.raises(ValueError):
        svc.test_endpoint("no-such-endpoint")


def test_service_run_dry_list_delete(store, svc, demo_suites):
    svc.save_endpoint({"name": "ep-run", "base_url": "https://r/api", "model": "m-run",
                       "api_key": "sk-1234567890"})

    # dry_run 不落库、不请求
    d = svc.dry_run("ep-run", suites=["demo"], limit=2)
    assert d["dry"] is True and d["plan"]["demo"]["cases"] == 2
    assert svc.list_runs() == []

    fc = FakeChatClient(responder=lambda m, p: _chat_ok("not-ok", reasoning=""))
    run = svc.run("ep-run", suites="demo", limit=2, seed=0, conc=2, client=fc,
                  log=_quiet)
    rid = run["id"]
    assert run["status"] == "ok" and run["summary"]["totals"]["cases"] == 2
    assert len(fc.calls) == 2
    runs = svc.list_runs()
    assert [r["id"] for r in runs] == [rid]
    assert svc.get_run(rid)["id"] == rid
    assert svc.list_runs(endpoint="other") == []
    txt = svc.render_run(rid)
    assert rid in txt and "demo" in txt and "合计" in txt
    txt = svc.render_run(rid, failures_only=True)
    assert "未通过用例（2 / 2）" in txt and "demo:00" in txt

    raw = svc.raw_path(rid, "demo")
    assert os.path.isfile(raw)
    raw_dir = os.path.dirname(raw)
    assert os.path.isdir(raw_dir)
    assert svc.delete_run(rid) is True
    assert svc.get_run(rid) is None
    assert not os.path.exists(raw_dir)
    assert svc.delete_run(rid) is False
    with pytest.raises(ValueError):
        svc.render_run(rid)
    with pytest.raises(ValueError):
        svc.run("no-such-endpoint", suites="demo", limit=1, client=FakeChatClient(),
                log=_quiet)
    with pytest.raises(ValueError):
        svc.run("ep-run", suites="no_such_suite", limit=1, client=FakeChatClient(), log=_quiet)


def test_service_compare_and_catalog(store, svc, demo_suites):
    svc.save_endpoint({"name": "ep-cmp", "base_url": "https://r/api", "model": "m"})
    a = svc.run("ep-cmp", suites="demo", limit=3, seed=0, client=FakeChatClient(), log=_quiet)
    b = svc.run("ep-cmp", suites="demo", limit=3, seed=0, client=FakeChatClient(), log=_quiet)
    cmp = svc.compare(a["id"], b["id"])
    assert cmp["total"]["n_paired"] == 3
    assert cmp["warnings"] == []
    t = cmp["total"]
    assert t["both_fail"] + t["both_pass"] + t["a_only"] + t["b_only"] == 3
    txt = svc.render_compare(a["id"], b["id"])
    assert "配对对比" in txt and "合计" in txt and a["id"] in txt
    # 不同参数（limit 不同但前 1 题相同）→ 按共同且 check 一致的题配对
    c = svc.run("ep-cmp", suites="demo", limit=1, seed=0, client=FakeChatClient(), log=_quiet)
    cmp2 = svc.compare(a["id"], c["id"])
    assert cmp2["total"]["n_paired"] == 1
    assert cmp2["unpaired_a"] == 2 and cmp2["unpaired_b"] == 0

    cat = suite_catalog()
    assert [x["name"] for x in cat] == suites_mod.ALL_SUITES
    assert all(x["label"] for x in cat)
    by_name = {x["name"]: x for x in cat}
    assert len(cat) == 4
    # 只有 4 个公开基准，默认共 55 题（catalog 不能触发数据下载）
    assert {k: v["default_cases"] for k, v in by_name.items()} == {
        "multi_if": 16, "longbench_v2": 8, "bfcl": 20, "jsonschema_bench": 11,
    }
    assert sum(x["default_cases"] for x in cat) == 55
    for n in ("multi_if", "longbench_v2", "bfcl", "jsonschema_bench"):
        assert by_name[n]["short"] and by_name[n]["desc"] and "开源" in by_name[n]["label"]
        assert set(by_name[n]) == {"name", "label", "short", "desc", "default_cases"}
        assert "group" not in by_name[n]
    # 自建套件已删除
    assert set(by_name) == {"multi_if", "longbench_v2", "bfcl", "jsonschema_bench"}
    assert suites_mod.SUITE_OPTIONS == {
        "multi_if": ("per_lang", "hard"),
        "longbench_v2": ("length", "max_context_chars"),
        "bfcl": ("cats",),
        "jsonschema_bench": ("cats", "max_schema_chars", "min_schema_chars"),
    }


# =====================================================================
# storage：eval_endpoints / eval_runs / eval_cases 往返
# =====================================================================


def test_storage_endpoint_roundtrip(store):
    ep = normalize_endpoint({"name": "ds-ep", "display_name": "显示名", "provider": "vllm",
                             "base_url": "https://h/api", "api_key": "sk-keepme12345",
                             "model": "M", "context_window": "262144", "max_tokens": "32764",
                             "temperature": "0.3", "price_in": "2", "price_out": "8",
                             "extra": {"note": "n", "nested": {"a": 1}}})
    store.upsert_eval_endpoint(ep)
    got = store.get_eval_endpoint("ds-ep")
    assert got["display_name"] == "显示名" and got["provider"] == "vllm"
    assert got["api_key"] == "sk-keepme12345" and got["base_url"] == "https://h/api"
    assert got["context_window"] == 262144 and got["max_tokens"] == 32764
    assert got["temperature"] == 0.3 and got["price_in"] == 2.0 and got["price_out"] == 8.0
    assert got["extra"] == {"note": "n", "nested": {"a": 1}}
    assert got["created_at"]
    # upsert 更新保留 created_at
    created = got["created_at"]
    store.upsert_eval_endpoint(dict(ep, display_name="新名字", temperature=0.0))
    got2 = store.get_eval_endpoint("ds-ep")
    assert got2["display_name"] == "新名字" and got2["temperature"] == 0.0
    assert got2["created_at"] == created
    # 未填的数值列存 0（context_window/max_tokens），价格保持 NULL
    store.upsert_eval_endpoint(normalize_endpoint(
        {"name": "ds-ep2", "base_url": "https://h/api", "model": "M"}))
    g3 = store.get_eval_endpoint("ds-ep2")
    assert g3["context_window"] == 0 and g3["max_tokens"] == 0
    assert g3["price_in"] is None and g3["price_out"] is None and g3["extra"] == {}
    assert [e["name"] for e in store.list_eval_endpoints()] == ["ds-ep", "ds-ep2"]
    assert store.delete_eval_endpoint("ds-ep2") is True
    assert store.delete_eval_endpoint("ds-ep2") is False
    assert store.get_eval_endpoint("ds-ep2") is None


def test_storage_run_and_cases_roundtrip(store):
    run = {"id": "E20260101000000001", "endpoint": "ep", "model": "m",
           "collected_at": "2026-01-01 00:00:00", "status": "running",
           "suites": ["bfcl", "jsonschema_bench"],
           "config": {"seed": 0, "repeat": 1,
                      "options": {"jsonschema_bench": {"max_schema_chars": 16000}}},
           "summary": {}, "error": None, "started_at": "2026-01-01 00:00:00",
           "finished_at": ""}
    store.save_eval_run(run)
    assert store.has_eval_run(run["id"]) is True
    got = store.get_eval_run(run["id"])
    assert got["suites"] == ["bfcl", "jsonschema_bench"]
    assert got["config"]["options"]["jsonschema_bench"]["max_schema_chars"] == 16000
    assert got["status"] == "running" and "cases" not in got
    # 更新状态与 summary
    store.save_eval_run(dict(run, status="ok", summary={"totals": {"cases": 2}},
                             finished_at="2026-01-01 00:00:05"))
    got = store.get_eval_run(run["id"])
    assert got["status"] == "ok" and got["summary"]["totals"]["cases"] == 2
    assert got["finished_at"] == "2026-01-01 00:00:05"

    # 用例写入（payload/response/score 为 JSON 往返）
    for i, suite in enumerate(["bfcl", "jsonschema_bench", "bfcl"]):
        store.save_eval_case({
            "run_id": run["id"], "case_key": "%s:%d" % (suite, i), "suite": suite,
            "kind": "k", "status": "ok",
            "payload": {"meta": {"i": i}, "check": {"c": i}, "prompt_chars": 10},
            "response": {"ok": True, "content": "x"},
            "score": {"pass": i != 1, "score": 0.0 if i == 1 else 1.0, "checks": []},
            "raw_file": "/tmp/x.jsonl", "duration_s": 0.1})
    cases = store.get_eval_cases(run["id"])
    assert len(cases) == 3
    assert [c["case_key"] for c in cases] == ["bfcl:0", "bfcl:2", "jsonschema_bench:1"]
    by_key = {c["case_key"]: c for c in cases}
    assert by_key["jsonschema_bench:1"]["score"]["pass"] is False
    tc = store.get_eval_cases(run["id"], suite="bfcl")
    assert [c["case_key"] for c in tc] == ["bfcl:0", "bfcl:2"]
    assert tc[0]["payload"]["check"] == {"c": 0} and tc[0]["response"]["content"] == "x"
    assert tc[0]["duration_s"] == 0.1
    with_cases = store.get_eval_run(run["id"], with_cases=True)
    assert len(with_cases["cases"]) == 3
    # 同 case_key 重跑覆盖（不产生重复行）
    store.save_eval_case({"run_id": run["id"], "case_key": "bfcl:0", "suite": "bfcl",
                          "kind": "k", "status": "ok", "payload": {},
                          "response": {"content": "new"}, "score": {"pass": True},
                          "raw_file": "", "duration_s": 0.2})
    assert len(store.get_eval_cases(run["id"])) == 3
    tc = store.get_eval_cases(run["id"], suite="bfcl")
    assert tc[0]["response"]["content"] == "new" and tc[0]["score"]["pass"] is True

    # 列表 / 过滤 / 排序 / 统计
    store.save_eval_run(dict(run, id="E20260101000000002", endpoint="ep2"))
    store.save_eval_run(dict(run, id="E20260101000000003", endpoint="ep"))
    assert [r["id"] for r in store.list_eval_runs()] == [
        "E20260101000000003", "E20260101000000002", "E20260101000000001"]
    assert [r["id"] for r in store.list_eval_runs(endpoint="ep2")] == ["E20260101000000002"]
    assert [r["id"] for r in store.list_eval_runs(limit=1)] == ["E20260101000000003"]
    assert store.stats()["eval_runs"] == 3
    # 删除运行（含 cases）
    assert store.delete_eval_run(run["id"]) is True
    assert store.has_eval_run(run["id"]) is False
    assert store.get_eval_run(run["id"]) is None
    assert store.get_eval_cases(run["id"]) == []
    assert store.delete_eval_run(run["id"]) is False
    assert store.stats()["eval_runs"] == 2


# =====================================================================
# 开源基准套件：multi_if / bfcl / longbench_v2 / jsonschema_bench（离线小 fixture）
# =====================================================================


@pytest.fixture
def bench_cache(tmp_path, monkeypatch):
    """把基准数据缓存指到 tmp 目录并启用离线模式（缺数据直接报错，不联网）。"""
    root = tmp_path / "bench_cache"
    root.mkdir()
    monkeypatch.setenv("INFER_SOTA_BENCH_CACHE", str(root))
    monkeypatch.setenv("INFER_SOTA_OFFLINE", "1")
    return root


def test_bench_data_cache_and_offline(bench_cache):
    rel = "bfcl/BFCL_v4_multiple.json"
    with pytest.raises(RuntimeError):          # 离线 + 缺数据 → 报错，不发起下载
        bench_data.ensure(rel)
    assert bench_data.cache_root() == bench_cache
    p = bench_cache / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text('{"id": "x"}\n', encoding="utf-8")
    assert bench_data.ensure(rel) == p          # 已缓存 → 直接返回
    with pytest.raises(FileNotFoundError):
        bench_data.ensure("no_such/thing.bin")
    lic = {v[1] for v in bench_data.SOURCES.values()}
    assert lic <= {"apache-2.0", "mit", "cc-by-nc-2.0"}
    assert "multi_if/multiIF_20241018.csv" in bench_data.SOURCES


def test_open_bench_suites_missing_data_offline(bench_cache):
    for mod in (mif_suite, lb2_suite, bfcl_suite, jsb_suite):
        assert callable(getattr(mod, "default_cases"))
        with pytest.raises(RuntimeError):
            mod.build_cases(seed=0)


# ---------------- Multi-IF ----------------

MIF_EN_TURNS = [
    ("Write something about a fruit.", ["keywords:existence"], [{"keywords": ["apple"]}]),
    ("Please finish your reply.", ["keywords:existence", "startend:end_checker"],
     [{"keywords": ["apple"]}, {"end_phrase": "thanks"}]),
    ("Now add one more sentence.",
     ["keywords:existence", "startend:end_checker", "length_constraints:number_words"],
     [{"keywords": ["apple"]}, {"end_phrase": "thanks"},
      {"relation": "at least", "num_words": 3}]),
]


def _mif_row(key, language, turns):
    """turns: [(content, instruction_ids, kwargs), ...]（1~3 轮，逐轮累积指令）。"""
    row = {"turns": "", "responses": "", "key": key, "turn_index": "0", "language": language}
    for t in (1, 2, 3):
        if t <= len(turns):
            content, ids, kws = turns[t - 1]
            row["turn_%d_prompt" % t] = json.dumps({"role": "user", "content": content})
            row["turn_%d_instruction_id_list" % t] = json.dumps(ids)
            row["turn_%d_kwargs" % t] = json.dumps([json.dumps(k) for k in kws])
        else:
            row["turn_%d_prompt" % t] = "None"
            row["turn_%d_instruction_id_list" % t] = ""
            row["turn_%d_kwargs" % t] = ""
    return row


def _mif_rows():
    """5 英 + 5 中的难子集行（3 轮、末轮 4 条指令）；另加 3 指令 3 轮与 2 轮行（hard=False 才可见）。"""
    rows = []
    for i, kw in enumerate(["apple", "banana", "cherry", "date", "apple"], start=1):
        turns = []
        for c, ids, kws in MIF_EN_TURNS:
            ids2, kws2 = list(ids), [dict(k) for k in kws]
            if ids2[-1] == "length_constraints:number_words":      # 末轮追加第 4 条指令：禁用词
                ids2.append("keywords:forbidden_words")
                kws2.append({"forbidden_words": ["zebra"]})
            kws2 = [dict(k, keywords=[kw]) if "keywords" in k else k for k in kws2]
            turns.append((c, ids2, kws2))
        rows.append(_mif_row("100%d:1:en" % i, "English", turns))
    rows.append(_mif_row("1006:1:en", "English", MIF_EN_TURNS))      # 3 轮但末轮仅 3 条 → 难子集过滤
    rows.append(_mif_row("1007:1:en", "English", MIF_EN_TURNS[:2]))  # 2 轮 → 过滤

    def zh_turns(forbid=False):
        t = [
            ("请写一句关于水果的话。", ["keywords:existence"], [{"keywords": ["苹果"]}]),
            ("请结束你的回答。", ["keywords:existence", "startend:end_checker"],
             [{"keywords": ["苹果"]}, {"end_phrase": "谢谢"}]),
            ("请再来一句。", ["keywords:existence", "startend:end_checker", "length_constraints:number_words"],
             [{"keywords": ["苹果"]}, {"end_phrase": "谢谢"}, {"relation": "at least", "num_words": 3}]),
        ]
        if forbid:      # 禁用词用 ASCII（上游 ForbiddenWords 用 \b 词边界，对中文无效）
            c, ids, kws = t[2]
            t[2] = (c, ids + ["keywords:forbidden_words"], kws + [{"forbidden_words": ["zebra"]}])
        return t

    for i in range(1, 6):
        rows.append(_mif_row("200%d:1:zh" % i, "Chinese", zh_turns(forbid=True)))
    rows.append(_mif_row("2006:1:zh", "Chinese", zh_turns(False)))
    rows.append(_mif_row("2007:1:zh", "Chinese", zh_turns(False)[:2]))
    return rows


def _write_mif_csv(root, rows):
    import csv
    p = root / "multi_if" / "multiIF_20241018.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    cols = ["turns", "responses",
            "turn_1_prompt", "turn_1_instruction_id_list", "turn_1_kwargs",
            "turn_2_prompt", "turn_2_instruction_id_list", "turn_2_kwargs",
            "turn_3_prompt", "turn_3_instruction_id_list", "turn_3_kwargs",
            "key", "turn_index", "language"]
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_multi_if_build_cases(bench_cache):
    _write_mif_csv(bench_cache, _mif_rows())
    assert mif_suite.default_cases(seed=0) == 16
    cases = mif_suite.build_cases(seed=0)
    assert len(cases) == 4
    assert [c["kind"] for c in cases] == ["en", "zh", "en", "zh"]   # 按语言轮转
    for c in cases:
        assert c["suite"] == "multi_if" and c["case_key"].startswith("mif:")
        assert c["request"] == {"max_tokens": mif_suite.MAX_TOKENS} == {"max_tokens": 8192}
        assert len(c["turns"]) == len(c["check"]["turns"]) == c["meta"]["n_turns"] == 3
        assert c["meta"]["n_instructions_last"] >= mif_suite.HARD_MIN_INSTR == 4
    # 难子集：3 轮且末轮 >=4 条指令（5 英 + 5 中）；3 指令 3 轮 / 2 轮的行默认不抽
    hard_keys = {c["case_key"] for c in mif_suite.build_cases(seed=0, per_lang=10)}
    assert hard_keys == ({"mif:100%d:1:en" % i for i in range(1, 6)}
                         | {"mif:200%d:1:zh" % i for i in range(1, 6)})
    all_cases = {c["case_key"]: c for c in mif_suite.build_cases(seed=0, per_lang=10, hard=False)}
    assert len(all_cases) == 14
    shy = all_cases["mif:1006:1:en"]           # 3 轮、末轮 3 条 → 仅 hard=False 可见
    assert len(shy["turns"]) == 3 and shy["meta"]["n_instructions_last"] == 3
    c2 = all_cases["mif:1007:1:en"]            # 第 3 轮为 "None" → 跳过，只有 2 轮
    assert len(c2["turns"]) == 2 and len(c2["check"]["turns"]) == 2 and c2["meta"]["n_instructions_last"] == 2
    assert "mif:2006:1:zh" in all_cases and "mif:2007:1:zh" in all_cases
    # limit 截断仍覆盖多种语言
    assert [c["kind"] for c in mif_suite.build_cases(seed=0, limit=2)] == ["en", "zh"]

    c3 = all_cases["mif:1001:1:en"]
    assert len(c3["turns"]) == 3 and c3["turns"][0] == "Write something about a fruit."
    assert [len(t["instruction_id_list"]) for t in c3["check"]["turns"]] == [1, 2, 4]
    assert c3["check"]["turns"][2]["kwargs"][2] == {"relation": "at least", "num_words": 3}
    assert c3["check"]["turns"][2]["kwargs"][3] == {"forbidden_words": ["zebra"]}
    # 同 seed 可复现；换 seed 抽样变化
    assert [c["case_key"] for c in mif_suite.build_cases(seed=0)] == [c["case_key"] for c in cases]
    sample_sets = {tuple(c["case_key"] for c in mif_suite.build_cases(seed=s)) for s in range(4)}
    assert len(sample_sets) > 1


def test_multi_if_score(bench_cache):
    _write_mif_csv(bench_cache, _mif_rows())
    cases = {c["case_key"]: c for c in mif_suite.build_cases(seed=0, per_lang=10)}
    assert len(cases) == 10
    c = cases["mif:1001:1:en"]
    good = ["I like apple pie.", "I like apple pie. thanks", "I like apple pie very much thanks"]
    ok = mif_suite.score(c, {"ok": True, "replies": good, "finish_reasons": ["stop"] * 3, "finish_reason": "stop"})
    assert ok["pass"] is True and ok["score"] == 1.0 and ok["status"] == "ok"
    assert len(ok["turns"]) == 3 and all(t["prompt_strict"] and t["inst_strict"] == 1.0 for t in ok["turns"])
    assert all(ch["pass"] for ch in ok["checks"])
    # 出现禁用词 zebra → 末轮 keywords:forbidden_words 失败
    forb = mif_suite.score(c, {"ok": True, "replies": good[:2] + ["I like apple pie, not zebra, very much thanks"],
                               "finish_reason": "stop"})
    assert forb["pass"] is False and _check_map(forb)["t3:keywords:forbidden_words"]["pass"] is False
    # 第 3 轮丢失关键字 apple → 最后一轮 strict 失败（pass=False），但前两轮满分 → 部分分仍高
    bad = mif_suite.score(c, {"ok": True, "replies": ["I like apple pie.", "I like apple pie. thanks",
                                                      "I like pie very much thanks"], "finish_reason": "stop"})
    assert bad["pass"] is False and 0.6 < bad["score"] < 0.85
    cm = _check_map(bad)
    assert cm["t3:keywords:existence"]["pass"] is False
    assert cm["t3:startend:end_checker"]["pass"] is True
    assert cm["t3:length_constraints:number_words"]["pass"] is True
    assert cm["t3:keywords:forbidden_words"]["pass"] is True
    # 最后一轮截断 → 不算通过
    tr = mif_suite.score(c, {"ok": True, "replies": good, "finish_reasons": ["stop", "stop", "length"],
                             "finish_reason": "length"})
    assert tr["pass"] is False and _check_map(tr)["not_truncated"]["pass"] is False
    # 请求失败 → error
    err = mif_suite.score(c, {"ok": False, "error": "HTTP 500"})
    assert err["status"] == "error" and err["pass"] is False and err["score"] == 0.0
    # 中文行：关键字 / 结束短语 / 字数 / 禁用词（不能出现 zebra；回复够长 langdetect 才判为 zh 按中文字数计）
    zh = cases["mif:2001:1:zh"]
    zh_good = ["我喜欢苹果。", "我喜欢苹果。谢谢", "我喜欢苹果和樱桃，非常喜欢。谢谢"]
    zh_ok = mif_suite.score(zh, {"ok": True, "replies": zh_good, "finish_reason": "stop"})
    assert zh_ok["pass"] is True and zh_ok["score"] == 1.0
    zh_bad = mif_suite.score(zh, {"ok": True, "replies": zh_good[:2] + ["我喜欢苹果和 zebra，谢谢"],
                                  "finish_reason": "stop"})
    assert zh_bad["pass"] is False and _check_map(zh_bad)["t3:keywords:forbidden_words"]["pass"] is False
    # strict vs loose：多包一层 * 只过 loose
    strict, loose, errs = mif_suite._check_list("Hello *thanks*", ["startend:end_checker"],
                                                [{"end_phrase": "thanks"}])
    assert strict == [False] and loose == [True] and errs == []
    strict, loose, errs = mif_suite._check_list("Hello thanks", ["startend:end_checker"],
                                                [{"end_phrase": "thanks"}])
    assert strict == [True] and loose == [True] and errs == []
    # 未知指令类型不抛异常，计为失败并记录
    strict, loose, errs = mif_suite._check_list("x", ["no_such:checker"], [{}])
    assert strict == [False] and loose == [False] and "未知指令" in errs[0]


def test_run_eval_multi_if_end_to_end(store, bench_cache):
    _write_mif_csv(bench_cache, _mif_rows())

    def responder(messages, params):
        last = messages[-1]["content"]
        if last.startswith(("请",)):
            if "结束" in last:
                return _chat_ok("我喜欢苹果。谢谢")
            if "再来" in last:
                return _chat_ok("我喜欢苹果和樱桃，非常喜欢。谢谢")
            return _chat_ok("我喜欢苹果。")
        if "finish" in last:
            return _chat_ok("I like apple, banana, cherry and date pie. thanks")
        if "one more" in last:
            return _chat_ok("I like apple, banana, cherry and date pie very much thanks")
        return _chat_ok("I like apple, banana, cherry and date pie.")

    client = FakeChatClient(responder)
    run = runner.run_eval(store, EP, suites="multi_if", limit=2, seed=0, client=client, log=_quiet)
    assert run["status"] == "ok" and run["suites"] == ["multi_if"]
    s = run["summary"]["suites"]["multi_if"]
    assert s["cases"] == 2 and s["passed"] == 2 and s["pass_rate"] == 1.0 and s["score"] == 1.0
    cases = store.get_eval_cases(run["id"])
    assert len(cases) == 2 and {c["suite"] for c in cases} == {"multi_if"}
    assert all(c["score"]["pass"] is True and c["status"] == "ok" for c in cases)
    n_turns = sum(c["payload"]["meta"]["n_turns"] for c in cases)
    assert 4 <= n_turns <= 6
    assert len(client.calls) == n_turns and s["requests"] == n_turns
    for call in client.calls:                       # 每轮 user/assistant 交替，以 user 开头
        roles = [m["role"] for m in call["messages"]]
        assert roles[0] == "user"
        assert all(r == ("user" if i % 2 == 0 else "assistant") for i, r in enumerate(roles))
        assert "tools" not in call["params"] and call["params"]["max_tokens"] == 8192
    assert any(len(c["messages"]) >= 3 and c["messages"][1]["content"] for c in client.calls)


# ---------------- BFCL v4 ----------------

BFCL_MATH = {"name": "math.sqrt", "description": "Return the square root of x. " * 3,
             "parameters": {"type": "dict", "properties": {"x": {"type": "float"}}, "required": ["x"]}}
BFCL_WEATHER = {"name": "weather.get", "description": "Get the weather for a city. " * 3,
                "parameters": {"type": "dict", "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                    "required": ["city", "unit"]}}


def _bfcl_item(iid, q, funcs):
    return {"id": iid, "question": [[{"role": "user", "content": q}]], "function": funcs}


def _write_bfcl(root):
    d = root / "bfcl"
    ad = d / "possible_answer"
    ad.mkdir(parents=True, exist_ok=True)

    def w(p, rows):
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    w(d / "BFCL_v4_multiple.json", [
        _bfcl_item("multiple_1", "What is the square root of 4?", [BFCL_MATH, BFCL_WEATHER]),
        _bfcl_item("multiple_2", "Weather in Paris in celsius?", [BFCL_MATH, BFCL_WEATHER]),
        _bfcl_item("multiple_3", "No answer for me", [BFCL_MATH]),          # 无 possible_answer → 过滤
    ])
    w(ad / "BFCL_v4_multiple.json", [
        {"id": "multiple_1", "ground_truth": [{"math.sqrt": {"x": [4, 4.0]}}]},
        {"id": "multiple_2", "ground_truth": [{"weather.get": {"city": ["Paris", "paris"], "unit": ["celsius"]}}]},
        {"id": "multiple_999", "ground_truth": [{"math.sqrt": {"x": [1]}}]},  # 无题面 → 过滤
    ])
    w(d / "BFCL_v4_parallel.json", [
        _bfcl_item("parallel_1", "sqrt 9 and weather in Paris", [BFCL_MATH, BFCL_WEATHER]),
        _bfcl_item("parallel_2", "sqrt 16 and weather in Paris", [BFCL_MATH, BFCL_WEATHER]),
    ])
    w(ad / "BFCL_v4_parallel.json", [
        {"id": "parallel_1", "ground_truth": [
            {"math.sqrt": {"x": [9]}}, {"weather.get": {"city": ["Paris"], "unit": ["celsius"]}}]},
        {"id": "parallel_2", "ground_truth": [
            {"math.sqrt": {"x": [16]}}, {"weather.get": {"city": ["Paris"], "unit": ["celsius"]}}]},
    ])
    w(d / "BFCL_v4_irrelevance.json", [
        _bfcl_item("irrelevance_1", "What is the meaning of life?", [BFCL_MATH]),
        _bfcl_item("irrelevance_2", "Tell me a joke.", [BFCL_MATH]),
    ])  # irrelevance 没有 possible_answer 文件


def test_bfcl_helpers():
    assert bfcl_suite.default_cases(seed=0) == 20
    used = set()
    assert bfcl_suite._sanitize_name("math.sqrt", used) == "math_sqrt"
    assert bfcl_suite._sanitize_name("math_sqrt", used) == "math_sqrt_2"      # 冲突自动加后缀
    long_name = bfcl_suite._sanitize_name("x" * 80, used)
    assert 1 <= len(long_name) <= 60 and re.fullmatch(r"[A-Za-z0-9_-]+", long_name)
    assert bfcl_suite._clean_schema({
        "type": "dict", "properties": {
            "f": {"type": "float"}, "a": {"type": "any"},
            "t": {"type": "tuple", "items": {"type": "bool"}},
            "n": {"type": "array", "items": {"type": "dict", "properties": {"z": {"type": "float"}}}}},
    }) == {
        "type": "object", "properties": {
            "f": {"type": "number"}, "a": {},
            "t": {"type": "array", "items": {"type": "boolean"}},
            "n": {"type": "array", "items": {"type": "object", "properties": {"z": {"type": "number"}}}}},
    }
    assert bfcl_suite._minimal_doc(BFCL_WEATHER) == {
        "name": "weather.get", "parameters": {"properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                                             "required": ["city", "unit"]}}


def test_bfcl_build_cases(bench_cache):
    _write_bfcl(bench_cache)
    cats = {"multiple": 2, "parallel": 1, "irrelevance": 1}
    cases = bfcl_suite.build_cases(seed=0, cats=cats)
    assert len(cases) == 4
    assert [c["kind"] for c in cases] == ["multiple", "multiple", "parallel", "irrelevance"]
    by_key = {c["case_key"]: c for c in cases}
    assert {"bfcl:multiple_1", "bfcl:multiple_2"} <= set(by_key)
    assert any(k.startswith("bfcl:parallel_") for k in by_key)
    assert any(k.startswith("bfcl:irrelevance_") for k in by_key)
    c = by_key["bfcl:multiple_1"]
    assert c["suite"] == "bfcl" and c["request"]["tool_choice"] == "auto"
    assert c["request"]["max_tokens"] == bfcl_suite.MAX_TOKENS == 1024
    assert c["messages"] == [{"role": "user", "content": "What is the square root of 4?"}]
    tools = c["request"]["tools"]
    assert [t["function"]["name"] for t in tools] == ["math_sqrt", "weather_get"]
    assert all(t["type"] == "function" and t["function"]["description"] for t in tools)
    assert c["check"]["name_map"] == {"math_sqrt": "math.sqrt", "weather_get": "weather.get"}
    assert tools[0]["function"]["parameters"] == {"type": "object", "properties": {"x": {"type": "number"}},
                                                  "required": ["x"]}
    assert tools[1]["function"]["parameters"]["properties"]["unit"] == {"type": "string", "enum": ["celsius", "fahrenheit"]}
    assert set(c["check"]["func_docs"][0]) == {"name", "parameters"}       # 评分器文档不含描述
    assert c["check"]["func_docs"][0]["parameters"]["properties"] == {"x": {"type": "float"}}   # 保留 BFCL 原始类型
    assert c["check"]["ground_truth"] == [{"math.sqrt": {"x": [4, 4.0]}}]
    assert c["check"]["category"] == "multiple" and c["check"]["irrelevance"] is False
    irr = [x for x in cases if x["kind"] == "irrelevance"][0]
    assert irr["check"]["irrelevance"] is True and irr["check"]["ground_truth"] == []
    assert irr["request"]["tools"][0]["function"]["name"] == "math_sqrt"
    # 无答案的题面 / 无题面的答案都过滤掉；要 9 题只拿到池里有的 2 题
    only = bfcl_suite.build_cases(seed=0, cats={"multiple": 9})
    assert [x["case_key"] for x in only] == ["bfcl:multiple_1", "bfcl:multiple_2"]
    # 同 seed 可复现；换 seed 抽样变化
    assert [x["case_key"] for x in bfcl_suite.build_cases(seed=0, cats=cats)] == [x["case_key"] for x in cases]
    sets = {tuple(x["case_key"] for x in bfcl_suite.build_cases(seed=s, cats={"parallel": 1})) for s in range(6)}
    assert len(sets) == 2


def _bfcl_out(calls, finish="tool_calls"):
    return {"ok": True, "finish_reason": finish, "tool_calls": [
        {"id": "c%d" % i, "type": "function",
         "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}}
        for i, (n, a) in enumerate(calls)]}


def test_bfcl_score(bench_cache):
    _write_bfcl(bench_cache)
    cases = {c["case_key"]: c for c in bfcl_suite.build_cases(
        seed=0, cats={"multiple": 2, "parallel": 2, "irrelevance": 2})}
    c1, par = cases["bfcl:multiple_1"], cases["bfcl:parallel_1"]
    ok = bfcl_suite.score(c1, _bfcl_out([("math_sqrt", {"x": 4})]))
    assert ok["pass"] is True and ok["score"] == 1.0 and ok["status"] == "ok"
    assert _check_map(ok)["ast_match"]["pass"] is True
    # 函数名映射还原：weather_get → weather.get
    ok2 = bfcl_suite.score(cases["bfcl:multiple_2"], _bfcl_out([("weather_get", {"city": "Paris", "unit": "celsius"})]))
    assert ok2["pass"] is True
    # 参数值错 / 函数名错 / 参数类型错
    for wrong in ([("math_sqrt", {"x": 5})], [("weather_get", {"city": "Paris", "unit": "celsius"})],
                  [("math_sqrt", {"x": "four"})], [("math_sqrt", {"x": 4, "extra": 1})]):
        r = bfcl_suite.score(c1, _bfcl_out(wrong))
        assert r["pass"] is False and r["score"] == 0.0, wrong
        assert _check_map(r)["ast_match"]["pass"] is False
    # arguments 不是合法 JSON / 不是对象 / 没调用 / 截断
    badjson = {"ok": True, "finish_reason": "tool_calls", "tool_calls": [
        {"id": "c0", "type": "function", "function": {"name": "math_sqrt", "arguments": "{bad"}}]}
    r = bfcl_suite.score(c1, badjson)
    assert r["pass"] is False and _check_map(r)["arguments_json"]["pass"] is False
    no_call = bfcl_suite.score(c1, {"ok": True, "finish_reason": "stop", "tool_calls": []})
    assert no_call["pass"] is False and "没有发起" in no_call["detail"]
    tr = bfcl_suite.score(c1, _bfcl_out([("math_sqrt", {"x": 4})], finish="length"))
    assert tr["pass"] is False and _check_map(tr)["not_truncated"]["pass"] is False
    err = bfcl_suite.score(c1, {"ok": False, "error": "HTTP 500"})
    assert err["status"] == "error" and err["pass"] is False and err["score"] == 0.0
    # parallel：两个调用（任意顺序）通过；只调一个失败
    two = bfcl_suite.score(par, _bfcl_out([("weather_get", {"city": "Paris", "unit": "celsius"}),
                                           ("math_sqrt", {"x": 9})]))
    assert two["pass"] is True
    one = bfcl_suite.score(par, _bfcl_out([("math_sqrt", {"x": 9})]))
    assert one["pass"] is False
    # irrelevance：不调用才通过；发起任何调用都失败
    irr = cases["bfcl:irrelevance_1"]
    assert bfcl_suite.score(irr, {"ok": True, "finish_reason": "stop", "tool_calls": []})["pass"] is True
    r = bfcl_suite.score(irr, _bfcl_out([("math_sqrt", {"x": 4})]))
    assert r["pass"] is False and _check_map(r)["no_tool_call"]["pass"] is False


# ---------------- LongBench v2 ----------------

LB2_DOMAINS = ["Single-Document QA", "Multi-Document QA", "Long In-context Learning",
               "Long-dialogue History Understanding", "Code Repository Understanding",
               "Long Structured Data Understanding"]


def _lb2_record(i, length="short"):
    return {"_id": "a%02d" % (i if length == "short" else 11),
            "domain": LB2_DOMAINS[(i - 1) % len(LB2_DOMAINS)], "sub_domain": "sub",
            "difficulty": "easy" if i % 2 else "hard", "length": length,
            "context": "tiny" if (length == "short" and i == 1) else ("ctx %d " % i) * 10,
            "question": "Question %d?" % i,
            "choice_A": "alpha", "choice_B": "beta", "choice_C": "gamma", "choice_D": "delta",
            "answer": ["A", "B", "C", "D"][i % 4]}


LB2_RECORDS = [_lb2_record(i) for i in range(1, 11)] + [_lb2_record(11, length="medium")]


def _write_lb2(root, records):
    p = root / "longbench_v2" / "data.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


def test_longbench_v2_build_cases(bench_cache):
    _write_lb2(bench_cache, LB2_RECORDS)
    assert lb2_suite.default_cases(seed=0) == 8
    pool, n_total = lb2_suite.load_pool(length="short", max_context_chars=80000)
    assert n_total == 11 and [r["_id"] for r in pool] == ["a%02d" % i for i in range(1, 11)]
    assert [r["_id"] for r in lb2_suite.load_pool(length="short", max_context_chars=30)[0]] == ["a01"]
    assert [r["_id"] for r in lb2_suite.load_pool(length="medium", max_context_chars=80000)[0]] == ["a11"]
    cases = lb2_suite.build_cases(seed=0)
    assert len(cases) == 8
    keys = [c["case_key"] for c in cases]
    assert keys == sorted(keys) and all(k.startswith("lb2:a") for k in keys)   # 按 _id 排序
    assert all(c["suite"] == "longbench_v2" and c["request"] == {"max_tokens": 4096} for c in cases)
    c = cases[0]
    content = c["messages"][0]["content"]
    assert content.startswith("Please read the following text and answer the question below.")
    assert "<text>\n" in content and "\n</text>" in content
    assert "What is the correct answer to this question: Question " in content
    assert "(A) alpha" in content and "(D) delta" in content
    assert 'The correct answer is (insert answer here)' in content
    assert c["check"]["answer"] in ("A", "B", "C", "D")
    assert c["check"]["domain"] in LB2_DOMAINS and c["check"]["length"] == "short"
    assert c["kind"] in {"single_qa", "multi_qa", "icl", "dialogue", "code_repo", "structured"}
    assert c["meta"]["choices"] == {"A": "alpha", "B": "beta", "C": "gamma", "D": "delta"}
    # 单题候选池（短路上下文过滤）
    one = lb2_suite.build_cases(seed=0, max_context_chars=30)
    assert [x["case_key"] for x in one] == ["lb2:a01"] and one[0]["kind"] == "single_qa"
    med = lb2_suite.build_cases(seed=0, length="medium")
    assert [x["case_key"] for x in med] == ["lb2:a11"] and med[0]["kind"] == "code_repo"
    # 同 seed 可复现；换 seed 抽样变化；limit 取前 N
    assert [x["case_key"] for x in lb2_suite.build_cases(seed=0)] == keys
    assert len({tuple(x["case_key"] for x in lb2_suite.build_cases(seed=s)) for s in range(5)}) > 1
    assert [x["case_key"] for x in lb2_suite.build_cases(seed=0, limit=2)] == keys[:2]


@pytest.mark.parametrize("text,expect", [
    ("The correct answer is (C).", "C"),
    ("The correct answer is B", "B"),
    ("Answer: d", "D"),
    ("blah blah\nC\n", "C"),
    ("(A) because it is the only one", "A"),
    ("I think the answer is (C), not (A).", "C"),
    ("**The correct answer is (B)**", "B"),
    ("no idea", None),
    ("", None),
])
def test_longbench_v2_extract_choice(text, expect):
    got, how = lb2_suite.extract_choice(text)
    assert got == expect
    if expect is not None:
        assert how


def test_longbench_v2_score(bench_cache):
    _write_lb2(bench_cache, LB2_RECORDS)
    cases = lb2_suite.build_cases(seed=0, limit=3)
    c = cases[0]
    ans = c["check"]["answer"]
    wrong = "A" if ans != "A" else "B"
    ok = lb2_suite.score(c, {"ok": True, "content": "The correct answer is (%s)." % ans, "finish_reason": "stop"})
    assert ok["pass"] is True and ok["score"] == 1.0 and ok["status"] == "ok"
    assert _check_map(ok)["answer_extract"]["pass"] is True and _check_map(ok)["answer_match"]["pass"] is True
    bad = lb2_suite.score(c, {"ok": True, "content": "The correct answer is (%s)." % wrong, "finish_reason": "stop"})
    assert bad["pass"] is False and bad["score"] == 0.0 and _check_map(bad)["answer_match"]["pass"] is False
    no = lb2_suite.score(c, {"ok": True, "content": "no idea", "finish_reason": "stop"})
    assert no["pass"] is False and _check_map(no)["answer_extract"]["pass"] is False and ans in no["detail"]
    tr = lb2_suite.score(c, {"ok": True, "content": "The correct answer is (%s)." % ans, "finish_reason": "length"})
    assert tr["pass"] is False and _check_map(tr)["not_truncated"]["pass"] is False
    err = lb2_suite.score(c, {"ok": False, "error": "HTTP 500"})
    assert err["status"] == "error" and err["pass"] is False and err["score"] == 0.0


# ---------------- JSONSchemaBench ----------------

JSB_HARD_1 = json.dumps({"type": "object", "required": ["name", "age"],
                         "properties": {"name": {"type": "string"},
                                        "age": {"type": "integer", "minimum": 0}}})
JSB_HARD_2 = json.dumps({"type": "array", "minItems": 2, "items": {"type": "string"}})
JSB_TRIVIAL = json.dumps({"type": "object", "properties": {"x": {"type": "string"}}})
JSB_BAD = json.dumps({"type": "nonsense"})
JSB_BIG = json.dumps({"type": "object", "required": ["a"],
                      "properties": {"a": {"type": "string", "description": "x" * 100}}})
JSB_REF = json.dumps({"type": "object", "properties": {"a": {"$ref": "#/definitions/nope"}}})
JSB_K8S = json.dumps({"$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
                      "required": ["apiVersion"], "properties": {"apiVersion": {"type": "string", "enum": ["v1"]}}})
JSB_SP = json.dumps({"type": "object", "required": ["e"], "properties": {"e": {"type": "string"}}})
JSB_ULTRA = json.dumps({"type": "object", "required": ["k"], "properties": {"k": {"type": "string"}}})


def _write_jsb_parquet(root, cat_dir, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    p = root / "jsonschema_bench" / cat_dir / "test-00000-of-00001.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"json_schema": [r[0] for r in rows], "unique_id": [r[1] for r in rows]}), p)


def _write_jsb(root):
    _write_jsb_parquet(root, "Github_hard", [
        (JSB_HARD_1, "gh_hard_1"), (JSB_HARD_2, "gh_hard_2"), (JSB_TRIVIAL, "gh_trivial"),
        (JSB_BAD, "gh_bad"), (JSB_BIG, "gh_big"), (JSB_REF, "gh_ref")])
    _write_jsb_parquet(root, "Kubernetes", [(JSB_K8S, "k8s_1")])
    _write_jsb_parquet(root, "Snowplow", [(JSB_SP, "sp_1")])
    _write_jsb_parquet(root, "Github_ultra", [(JSB_ULTRA, "ultra_1")])


def test_jsonschema_bench_pool_and_build(bench_cache):
    _write_jsb(bench_cache)
    assert jsb_suite.default_cases(seed=0) == 11
    # 池过滤：{} 可合规 / 非法 schema / 不可解析 $ref 都不入池；字符上限/下限生效
    assert [u for u, _raw, _s in jsb_suite._pool("github_hard", 16000)] == ["gh_big", "gh_hard_1", "gh_hard_2"]
    assert [u for u, _raw, _s in jsb_suite._pool("github_hard", 80)] == ["gh_hard_2"]
    exp_min = sorted(u for u, raw in [("gh_big", JSB_BIG), ("gh_hard_1", JSB_HARD_1), ("gh_hard_2", JSB_HARD_2)]
                     if len(raw) >= 100)
    assert [u for u, _raw, _s in jsb_suite._pool("github_hard", 16000, min_chars=100)] == exp_min
    # 默认难子集：github_ultra 6 + 大号 github_hard 5（>=8000 字符）；小 fixture 的 hard 都不够大 → 只剩 ultra
    assert jsb_suite.DEFAULT_CATS == {"github_ultra": 6, "github_hard": 5}
    assert jsb_suite.DEFAULT_MIN_SCHEMA_CHARS == {"github_hard": 8000}
    cases = jsb_suite.build_cases(seed=0)
    assert [c["case_key"] for c in cases] == ["jsb:github_ultra:ultra_1"]
    assert cases[0]["request"] == {"max_tokens": 4096}         # 不用 response_format / 约束解码
    p = cases[0]["messages"][0]["content"]
    assert p.startswith("Generate a JSON value that conforms to the following JSON Schema.")
    assert "Output only the JSON value" in p and JSB_ULTRA in p
    # 加回小号 hard（min_schema_chars=0）或 kubernetes 才可见
    with_hard = jsb_suite.build_cases(seed=0, cats={"github_hard": 2, "github_ultra": 1},
                                      min_schema_chars={"github_hard": 0})
    assert len(with_hard) == 3
    assert {c["kind"] for c in with_hard} == {"github_hard", "github_ultra"}
    k8s = jsb_suite.build_cases(seed=0, cats={"kubernetes": 1}, min_schema_chars={"github_hard": 0})
    assert len(k8s) == 1 and k8s[0]["case_key"] == "jsb:kubernetes:k8s_1"
    c = k8s[0]
    assert c["suite"] == "jsonschema_bench"
    assert '"enum": ["v1"]' in c["messages"][0]["content"]
    assert c["check"]["subset"] == "kubernetes" and c["check"]["schema"]["required"] == ["apiVersion"]
    assert c["check"]["schema_chars"] == len(JSB_K8S) and c["meta"]["unique_id"] == "k8s_1"
    assert c["meta"]["draft"] == "http://json-schema.org/draft-07/schema#"
    # min/max 字符过滤：max=80 只留 gh_hard_2；min=100 只留够大的
    tiny = jsb_suite.build_cases(seed=0, cats={"github_hard": 9}, min_schema_chars={"github_hard": 0},
                                 max_schema_chars={"github_hard": 80})
    assert [x["case_key"] for x in tiny] == ["jsb:github_hard:gh_hard_2"]
    big = jsb_suite.build_cases(seed=0, cats={"github_hard": 9}, min_schema_chars={"github_hard": 100})
    assert [x["case_key"] for x in big] == ["jsb:github_hard:%s" % u for u in exp_min]
    # 同 seed 可复现；换 seed 抽样变化（3 条 hard 池抽 1 条）
    opts = {"cats": {"github_hard": 1}, "min_schema_chars": {"github_hard": 0}}
    assert [x["case_key"] for x in jsb_suite.build_cases(seed=0, **opts)] == \
        [x["case_key"] for x in jsb_suite.build_cases(seed=0, **opts)]
    picks = {tuple(x["case_key"] for x in jsb_suite.build_cases(seed=s, **opts)) for s in range(8)}
    assert len(picks) == 3


def _jsb_case(schema):
    return {"case_key": "jsb:test:x", "suite": "jsonschema_bench", "kind": "test",
            "messages": [{"role": "user", "content": "x"}], "request": {"max_tokens": 2048},
            "check": {"unique_id": "x", "subset": "test", "schema": schema, "schema_chars": 0},
            "meta": {}}


def test_jsonschema_bench_score(monkeypatch):
    obj_case = _jsb_case({"type": "object", "required": ["a"],
                          "properties": {"a": {"type": "integer", "minimum": 1}}})
    ok = jsb_suite.score(obj_case, {"ok": True, "content": '{"a": 1}', "finish_reason": "stop"})
    assert ok["pass"] is True and ok["score"] == 1.0 and ok["status"] == "ok"
    assert _check_map(ok)["json_parse"]["pass"] and _check_map(ok)["schema_valid"]["pass"]
    # 围栏代码块也能抽出来
    fence = jsb_suite.score(obj_case, {"ok": True, "content": '```json\n{"a": 2}\n```', "finish_reason": "stop"})
    assert fence["pass"] is True and fence["score"] == 1.0
    # 可解析但不合规 → 0.2 部分分
    bad = jsb_suite.score(obj_case, {"ok": True, "content": '{"a": 0}', "finish_reason": "stop"})
    assert bad["pass"] is False and bad["score"] == 0.2
    assert _check_map(bad)["json_parse"]["pass"] is True and _check_map(bad)["schema_valid"]["pass"] is False
    # 不是 JSON → 0 分
    nope = jsb_suite.score(obj_case, {"ok": True, "content": "nope", "finish_reason": "stop"})
    assert nope["pass"] is False and nope["score"] == 0.0 and _check_map(nope)["json_parse"]["pass"] is False
    # 被截断 → 不算通过
    tr = jsb_suite.score(obj_case, {"ok": True, "content": '{"a": 1}', "finish_reason": "length"})
    assert tr["pass"] is False and _check_map(tr)["not_truncated"]["pass"] is False
    # 数组 schema
    arr_case = _jsb_case({"type": "array", "minItems": 2, "items": {"type": "integer"}})
    assert jsb_suite.score(arr_case, {"ok": True, "content": "[1, 2]", "finish_reason": "stop"})["pass"] is True
    assert jsb_suite.score(arr_case, {"ok": True, "content": "[1]", "finish_reason": "stop"})["score"] == 0.2
    # 按 $schema 选 draft-07 validator
    d7 = _jsb_case({"$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
                    "required": ["x"], "properties": {"x": {"type": "number"}}})
    assert jsb_suite.score(d7, {"ok": True, "content": '{"x": 1.5}', "finish_reason": "stop"})["pass"] is True
    assert jsb_suite.score(d7, {"ok": True, "content": '{"x": "s"}', "finish_reason": "stop"})["score"] == 0.2
    # 校验器异常（远程 $ref 等）→ unsupported
    def boom(_schema):
        raise RuntimeError("remote ref not allowed")
    monkeypatch.setattr(jsb_suite, "_validator_for", boom)
    uns = jsb_suite.score(obj_case, {"ok": True, "content": '{"a": 1}', "finish_reason": "stop"})
    assert uns["status"] == "unsupported" and uns["pass"] is False and uns["score"] == 0.0
    monkeypatch.undo()
    err = jsb_suite.score(obj_case, {"ok": False, "error": "HTTP 500"})
    assert err["status"] == "error" and err["pass"] is False and err["score"] == 0.0


def test_open_bench_suites_dry_run_plan(bench_cache):
    """runner.build_plan 走统一入口（options 过滤 + 指纹），4 个开源套件都能出计划。"""
    _write_mif_csv(bench_cache, _mif_rows())
    _write_bfcl(bench_cache)
    _write_lb2(bench_cache, LB2_RECORDS)
    _write_jsb(bench_cache)
    _BENCH_OPT = {"longbench_v2": {"length": "short", "unknown": 1},
                  "bfcl": {"cats": {"multiple": 2}},
                  "multi_if": {"per_lang": 1},
                  "jsonschema_bench": {"cats": {"github_hard": 2}, "min_schema_chars": {"github_hard": 0}}}
    plan = runner.build_plan(["multi_if", "longbench_v2", "bfcl", "jsonschema_bench"], seed=0,
                             limit=2, options=_BENCH_OPT)
    assert list(plan) == ["multi_if", "longbench_v2", "bfcl", "jsonschema_bench"]
    assert [len(v) for v in plan.values()] == [2, 2, 2, 2]
    assert {c["kind"] for c in plan["multi_if"]} == {"en", "zh"}
    ps = runner.plan_summary(plan)
    assert ps["longbench_v2"]["approx_prompt_chars"] > 0 and ps["jsonschema_bench"]["cases"] == 2
    fp = runner.dataset_fingerprint(plan, 0, 1)
    assert re.fullmatch(r"[0-9a-f]{16}", fp)
    assert runner.dataset_fingerprint(runner.build_plan(
        ["multi_if", "longbench_v2", "bfcl", "jsonschema_bench"], seed=0, limit=2,
        options=_BENCH_OPT), 0, 1) == fp
    # 改选项 → 换指纹
    plan2 = runner.build_plan(["multi_if", "longbench_v2", "bfcl", "jsonschema_bench"], seed=0,
                              limit=2, options=dict(_BENCH_OPT, longbench_v2={"length": "medium"}))
    assert runner.dataset_fingerprint(plan2, 0, 1) != fp



