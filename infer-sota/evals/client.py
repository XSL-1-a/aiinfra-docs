# -*- coding: utf-8 -*-
"""OpenAI 兼容 chat/completions 同步客户端（评测专用：记录 usage / 延迟 / finish_reason）。

- 兼容 base_url 是否已带 /v1；
- 解析 vLLM / DeepSeek 风格的 reasoning 字段（reasoning / reasoning_content），
  仅用于诊断与 token 统计，打分只看 content 与 tool_calls；
- 429 / 5xx / 网络错误按退避重试（尊重 Retry-After）；4xx 不重试，返回结构化错误；
- 线程隔离的 requests.Session（ThreadPoolExecutor 并发安全）。
"""
import threading
import time

import requests


class ChatResult:
    """一次 chat 调用的结果（失败时 ok=False + error/error_type）。"""

    __slots__ = ("ok", "status_code", "content", "reasoning", "tool_calls",
                 "finish_reason", "usage", "latency_s", "error", "error_type",
                 "model", "response_id", "attempts")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__slots__}

    def __repr__(self):
        return "ChatResult(ok=%r, status=%r, finish=%r, prompt=%r, completion=%r, err=%r)" % (
            self.ok, self.status_code, self.finish_reason,
            (self.usage or {}).get("prompt_tokens"),
            (self.usage or {}).get("completion_tokens"), self.error and self.error[:60])


def normalize_usage(usage) -> dict:
    """归一化 usage：prompt/completion/total/reasoning tokens（缺省 0）。"""
    u = usage or {}
    details = u.get("completion_tokens_details") or {}
    rt = details.get("reasoning_tokens")
    if rt is None:
        rt = u.get("reasoning_tokens")
    return {
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "completion_tokens": int(u.get("completion_tokens") or 0),
        "total_tokens": int(u.get("total_tokens") or 0),
        "reasoning_tokens": int(rt or 0),
    }


def _error_text(r) -> str:
    try:
        j = r.json()
        err = j.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)
        if err:
            return str(err)
        return str(j)[:400]
    except Exception:
        return (r.text or "")[:400]


class ChatClient:
    def __init__(self, base_url, api_key="", model="", timeout=600, max_retries=3,
                 backoff_base=1.5, sleep=None, session_factory=None):
        self.base_url = (base_url or "").strip().rstrip("/")
        self.api_key = api_key or ""
        self.model = model or ""
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.backoff_base = float(backoff_base)
        self._sleep = sleep or time.sleep
        self._session_factory = session_factory or requests.Session
        self._local = threading.local()

    # ---------------- 内部 ----------------
    def _session(self):
        s = getattr(self._local, "sess", None)
        if s is None:
            s = self._session_factory()
            self._local.sess = s
        return s

    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = "Bearer " + self.api_key
        return h

    def url(self, path: str) -> str:
        p = path if path.startswith("/") else "/" + path
        if self.base_url.endswith("/v1"):
            return self.base_url + p
        return self.base_url + "/v1" + p

    def _retry_delay(self, attempt: int, resp=None) -> float:
        if resp is not None:
            ra = resp.headers.get("Retry-After")
            if ra:
                try:
                    return min(30.0, max(0.0, float(ra)))
                except (TypeError, ValueError):
                    pass
        return min(20.0, self.backoff_base * (2 ** (attempt - 1)))

    # ---------------- 对外 ----------------
    def list_models(self):
        """GET /v1/models，返回模型 id 列表（失败抛 RuntimeError）。"""
        r = self._session().get(self.url("/models"), headers=self._headers(),
                                timeout=min(self.timeout, 60))
        if r.status_code != 200:
            raise RuntimeError("GET /v1/models HTTP %s: %s" % (r.status_code, _error_text(r)))
        try:
            data = r.json()
        except Exception as e:
            raise RuntimeError("models 响应不是 JSON: %r" % e)
        return [m.get("id") for m in (data.get("data") or []) if m.get("id")]

    def chat(self, messages, **params) -> ChatResult:
        """发起一次 chat/completions。

        可传 params：temperature / top_p / max_tokens / seed / tools / tool_choice /
        response_format / extra（dict，原样并入 body，用于厂商扩展字段）。
        """
        body = {"model": self.model, "messages": messages}
        for k in ("temperature", "top_p", "max_tokens", "seed", "tools", "tool_choice",
                  "response_format"):
            if params.get(k) is not None:
                body[k] = params[k]
        if isinstance(params.get("extra"), dict):
            for k, v in params["extra"].items():
                body.setdefault(k, v)
        url = self.url("/chat/completions")
        attempts = 0
        last_err = None
        while attempts <= self.max_retries:
            attempts += 1
            t0 = time.perf_counter()
            try:
                r = self._session().post(url, headers=self._headers(), json=body,
                                         timeout=self.timeout)
            except requests.RequestException as e:
                last_err = "network error: %s" % e
                if attempts <= self.max_retries:
                    self._sleep(self._retry_delay(attempts))
                    continue
                return ChatResult(ok=False, error=last_err, error_type="network",
                                  latency_s=time.perf_counter() - t0, attempts=attempts,
                                  status_code=None)
            latency = time.perf_counter() - t0
            if r.status_code == 200:
                try:
                    data = r.json()
                except Exception as e:
                    last_err = "invalid JSON response: %r" % e
                    if attempts <= self.max_retries:
                        self._sleep(self._retry_delay(attempts))
                        continue
                    return ChatResult(ok=False, status_code=200, error=last_err,
                                      error_type="bad_json", latency_s=latency,
                                      attempts=attempts)
                if not isinstance(data, dict) or not data.get("choices"):
                    err = data.get("error") if isinstance(data, dict) else None
                    msg = str(err)[:400] if err else "response has no choices: %s" % str(data)[:240]
                    return ChatResult(ok=False, status_code=200, error=msg,
                                      error_type="bad_response", latency_s=latency,
                                      attempts=attempts)
                return self._parse_ok(data, latency, attempts, r)
            if r.status_code in (429, 500, 502, 503, 504) and attempts <= self.max_retries:
                last_err = "HTTP %s: %s" % (r.status_code, _error_text(r))
                self._sleep(self._retry_delay(attempts, r))
                continue
            return ChatResult(ok=False, status_code=r.status_code,
                              error="HTTP %s: %s" % (r.status_code, _error_text(r)),
                              error_type=("rate_limit" if r.status_code == 429 else
                                          "bad_request" if r.status_code in (400, 422) else
                                          "auth" if r.status_code in (401, 403) else
                                          "http_error" if r.status_code >= 500 else
                                          "not_found" if r.status_code == 404 else
                                          "http_error"),
                              latency_s=latency, attempts=attempts)
        return ChatResult(ok=False, error=last_err or "unknown", error_type="network",
                          attempts=attempts)

    def _parse_ok(self, data, latency, attempts, resp) -> ChatResult:
        choice = (data.get("choices") or [{}])[0] or {}
        msg = choice.get("message") or {}
        reasoning = msg.get("reasoning")
        if reasoning is None:
            reasoning = msg.get("reasoning_content")
        content = msg.get("content")
        tool_calls = msg.get("tool_calls") or []
        if isinstance(content, list):   # 多段 content 数组兜底
            parts = []
            for p in content:
                if isinstance(p, dict):
                    parts.append(str(p.get("text") or ""))
                else:
                    parts.append(str(p))
            content = "".join(parts)
        if content is None:
            content = ""
        if not isinstance(content, str):
            content = str(content)
        if reasoning is not None and not isinstance(reasoning, str):
            reasoning = str(reasoning)
        return ChatResult(
            ok=True, status_code=200, content=content, reasoning=reasoning or "",
            tool_calls=tool_calls, finish_reason=choice.get("finish_reason"),
            usage=normalize_usage(data.get("usage")), latency_s=latency,
            error=None, error_type=None, model=data.get("model") or self.model,
            response_id=data.get("id") or "", attempts=attempts)

    def ping(self) -> ChatResult:
        """轻量连通性 / 推理字段探测。"""
        return self.chat([{"role": "user", "content": "只回复两个字：收到"}],
                         max_tokens=64, temperature=0)
