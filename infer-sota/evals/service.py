# -*- coding: utf-8 -*-
"""评测服务层：端点配置（config/endpoints.json ↔ SQLite）+ 运行编排 + 报告/对比。

CLI 与 Web 共用；不直接发 HTTP，实际请求由 evals.runner / evals.client 完成。
"""
import json
import os
import re
import shutil

from . import SUITE_LABELS, SUITE_NAMES, suites as suites_mod
from . import report as eval_report
from . import runner as eval_runner

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "config", "endpoints.json")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-\.]{1,47}$")
_ENDPOINT_FIELDS = ("name", "display_name", "provider", "base_url", "api_key", "model",
                    "context_window", "max_tokens", "temperature", "price_in",
                    "price_out", "extra")


def mask_secret(s):
    s = str(s or "")
    if not s:
        return ""
    if len(s) <= 8:
        return s[:2] + "***"
    return s[:6] + "…" + s[-4:]


def _as_int(v, default=None):
    if v is None or v == "":
        return default
    try:
        return int(v)
    except Exception:
        return default


def _as_float(v, default=None):
    if v is None or v == "":
        return default
    try:
        return float(v)
    except Exception:
        return default


def normalize_endpoint(data: dict) -> dict:
    """校验并规整单个端点配置；非法时抛 ValueError。"""
    d = dict(data or {})
    name = str(d.get("name") or "").strip()
    if not _NAME_RE.match(name):
        raise ValueError("端点名不合法（2~48 位字母/数字/_-./，字母数字开头）: %r" % name)
    base_url = str(d.get("base_url") or "").strip().rstrip("/")
    if not re.match(r"^https?://", base_url):
        raise ValueError("base_url 必须以 http:// 或 https:// 开头: %r" % base_url)
    model = str(d.get("model") or "").strip()
    if not model:
        raise ValueError("缺少 model（请求体里的 model 字段）")
    api_key = d.get("api_key")
    if not api_key and d.get("api_key_env"):
        api_key = os.environ.get(str(d["api_key_env"]).strip(), "")
    ep = {
        "name": name,
        "display_name": str(d.get("display_name") or name).strip(),
        "provider": str(d.get("provider") or "").strip(),
        "base_url": base_url,
        "api_key": str(api_key or "").strip(),
        "model": model,
        "context_window": _as_int(d.get("context_window")),
        "max_tokens": _as_int(d.get("max_tokens")),
        "temperature": _as_float(d.get("temperature"), 0.0),
        "price_in": _as_float(d.get("price_in")),
        "price_out": _as_float(d.get("price_out")),
        "extra": d.get("extra") if isinstance(d.get("extra"), dict) else {},
    }
    if ep["temperature"] is None:
        ep["temperature"] = 0.0
    return ep


def public_endpoint(ep: dict) -> dict:
    """给前端/CLI 列表展示用：脱敏 api_key。"""
    if ep is None:
        return None
    out = dict(ep)
    out["has_key"] = bool(ep.get("api_key"))
    out["api_key_masked"] = mask_secret(ep.get("api_key"))
    out.pop("api_key", None)
    return out


class EvalService:
    def __init__(self, store, config_path=None):
        self.store = store
        self.config_path = config_path or DEFAULT_CONFIG_PATH

    # ---------------- 端点配置 ----------------
    def sync_from_config(self, log=None) -> list:
        """从 config/endpoints.json 同步端点（按 name upsert；文件不存在则跳过）。"""
        path = self.config_path
        if not path or not os.path.isfile(path):
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as e:
            if log:
                log("读取 %s 失败: %r" % (path, e))
            return []
        items = raw.get("endpoints") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return []
        synced = []
        for it in items:
            try:
                ep = normalize_endpoint(it)
            except Exception as e:
                if log:
                    log("跳过非法端点 %r: %s" % ((it or {}).get("name"), e))
                continue
            self.store.upsert_eval_endpoint(ep)
            synced.append(ep["name"])
        return synced

    def list_endpoints(self) -> list:
        return self.store.list_eval_endpoints()

    def get_endpoint(self, name):
        return self.store.get_eval_endpoint(name)

    def save_endpoint(self, data: dict) -> dict:
        ep = normalize_endpoint(data)
        old = self.store.get_eval_endpoint(ep["name"])
        if ep["api_key"] == "" and old and old.get("api_key"):
            ep["api_key"] = old["api_key"]   # 更新时不回传 key 则保留原值
        self.store.upsert_eval_endpoint(ep)
        return ep

    def delete_endpoint(self, name) -> bool:
        return self.store.delete_eval_endpoint(name)

    def test_endpoint(self, name, timeout=30) -> dict:
        """连通性测试：GET /v1/models（不消耗 token）。"""
        ep = self.store.get_eval_endpoint(name)
        if ep is None:
            raise ValueError("端点不存在: %s" % name)
        c = eval_runner.client_from_endpoint(ep, timeout=timeout)
        r = c.list_models()
        return {"ok": bool(r.get("ok")), "status_code": r.get("status_code"),
                "models": r.get("models") or [], "error": r.get("error"),
                "latency_s": r.get("latency_s")}

    # ---------------- 运行 ----------------
    def dry_run(self, endpoint, suites=None, limit=None, repeat=1, seed=0, options=None) -> dict:
        return eval_runner.run_eval(self.store, endpoint, suites=suites, limit=limit,
                                    repeat=repeat, seed=seed, options=options,
                                    log=lambda *a: None, dry=True)

    def run(self, endpoint, suites=None, limit=None, repeat=1, seed=0, conc=4,
            log=print, options=None, client=None, timeout=600, dry=False) -> dict:
        return eval_runner.run_eval(self.store, endpoint, suites=suites, limit=limit,
                                    repeat=repeat, seed=seed, conc=conc, log=log,
                                    options=options, client=client, timeout=timeout,
                                    dry=dry)

    def list_runs(self, endpoint=None, limit=30) -> list:
        return self.store.list_eval_runs(endpoint=endpoint, limit=limit)

    def get_run(self, run_id, with_cases=False):
        return self.store.get_eval_run(run_id, with_cases=with_cases)

    def render_run(self, run_id, failures_only=False, max_failures=30) -> str:
        run = self.store.get_eval_run(run_id, with_cases=bool(failures_only))
        if run is None:
            raise ValueError("评测运行不存在: %s" % run_id)
        return eval_report.render_run(run, failures_only=failures_only,
                                      max_failures=max_failures)

    def delete_run(self, run_id) -> bool:
        ok = self.store.delete_eval_run(run_id)
        raw_dir = os.path.join(os.path.dirname(os.path.abspath(self.store.db_path)),
                               "evals", run_id)
        if ok:
            shutil.rmtree(raw_dir, ignore_errors=True)
        return ok

    def compare(self, run_a, run_b) -> dict:
        return eval_report.compare_runs(self.store, run_a, run_b)

    def render_compare(self, run_a, run_b) -> str:
        return eval_report.render_compare(self.compare(run_a, run_b))

    def raw_path(self, run_id, suite):
        return os.path.join(os.path.dirname(os.path.abspath(self.store.db_path)),
                            "evals", run_id, suite + ".jsonl")


def suite_catalog() -> list:
    """套件元信息（供 CLI/Web 展示）：短名、说明、默认全量题量。"""
    from . import SUITE_DESCS, SUITE_SHORT
    out = []
    for name in SUITE_NAMES:
        d = {"name": name, "label": SUITE_LABELS.get(name, name),
             "short": SUITE_SHORT.get(name, SUITE_LABELS.get(name, name)),
             "desc": SUITE_DESCS.get(name, "")}
        try:
            mod = suites_mod.MODULES[name]
            dc = getattr(mod, "default_cases", None)
            if callable(dc):
                # 固定题量套件：直接问模块要默认题量，不触发数据加载
                d["default_cases"] = int(dc(seed=0))
            else:
                d["default_cases"] = len(suites_mod.build_cases(name, seed=0))
        except Exception:
            d["default_cases"] = None
        out.append(d)
    return out


__all__ = ["EvalService", "normalize_endpoint", "public_endpoint", "mask_secret",
           "suite_catalog", "suites_mod", "DEFAULT_CONFIG_PATH"]
