# -*- coding: utf-8 -*-
"""vLLM 版本库与引擎默认值（任意版本输入 → 最近已知档；支持 GitHub 版本地址）。

版本影响模拟的三个途径（真实行为差异，公开 changelog 可查）：
  1. scheduler 代次：v0（0.5.x~0.7.x，无 chunked prefill 默认、prefix cache 可选）
                     vs v1（≥0.8.x 多数路径，chunked prefill + prefix cache 默认开）
  2. 引擎默认值：max_num_seqs / max_num_batched_tokens 随版本演进
  3. 效率提示：各版本内核/调度效率的相对因子（校准时按目标拟合，版本提供先验）

目录只保留最新 3 个版本（2026-12：v0.35.0 / v0.34.1 / v0.34.0，V1 引擎时代）。
更老/更新版本两条路：
  - GitHub 版本地址（releases/tag/vX.Y.Z、tree/vX.Y.Z）：解析 tag → 时代规则档案
    （scheduler 代次 + 引擎默认值 + 效率先验），输入原文保留供报告展示
  - 自由版本串：语义化解析 → 目录精确命中 / 邻近（≤2 minor）→ 时代规则
"""
import re

# 最新 3 个版本档：scheduler 代次 + 引擎默认值 + 效率先验（相对因子，1.0 = 基准）
KNOWN_VERSIONS = {
    "0.35.0": {"scheduler": "v1", "max_num_seqs": 128, "max_num_batched_tokens": 8192,
               "chunked_prefill": True, "prefix_caching": True, "eff": 1.03},
    "0.34.1": {"scheduler": "v1", "max_num_seqs": 128, "max_num_batched_tokens": 8192,
               "chunked_prefill": True, "prefix_caching": True, "eff": 1.02},
    "0.34.0": {"scheduler": "v1", "max_num_seqs": 128, "max_num_batched_tokens": 8192,
               "chunked_prefill": True, "prefix_caching": True, "eff": 1.01},
}
GENERIC = {"scheduler": "v1", "max_num_seqs": 128, "max_num_batched_tokens": 8192,
           "chunked_prefill": True, "prefix_caching": True, "eff": 1.00}

_VER_RE = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")
_TAG_RE = re.compile(r"(?:releases/tag|tree)/v?(\d+\.\d+(?:\.\d+)?(?:rc\d+)?)", re.I)


def parse_version_key(version_str):
    """版本串 → (major, minor, patch)；dev/fork 串（0.1.dev...）返回前导数字。

    "0.1.dev26393+gf247de72b" → (0, 1, None)（fork 前缀，标注 dev）。
    """
    s = str(version_str or "").strip()
    m = _VER_RE.search(s)
    if not m:
        return None
    major, minor = int(m.group(1)), int(m.group(2))
    patch = int(m.group(3)) if m.group(3) else None
    return (major, minor, patch)


def is_dev(version_str):
    s = str(version_str or "").lower()
    return "dev" in s or "+" in s or "rc" in s or "git" in s


def parse_github_version(version_str):
    """GitHub 版本地址 → (tag 版本串, dev)；commit/裸仓库地址 → (None, dev)。

    支持 releases/tag/vX.Y.Z、tree/vX.Y.Z、releases/tag/X.Y.Z；tag 含 rc/dev
    标注 dev（is_dev 对 rc 返回 True）。注意 dev 判定只用 tag 本身——URL 含
    "github" 会被 is_dev 的 "git" 子串误命中。commit 地址版本未知 → (None, True)。
    """
    s = str(version_str or "").strip()
    if "github.com" not in s.lower():
        return None
    m = _TAG_RE.search(s)
    if m:
        tag = m.group(1)
        return tag, is_dev(tag)
    if re.search(r"/(commit|blob)/[0-9a-f]{7,40}", s, re.I):
        return None, True
    return None, False


def era_profile(version_key):
    """未入目录版本 → 时代规则档案（changelog 可查的行为差异）。

    v0（0.5.x~0.7.x，无 chunked prefill 默认）vs v1（≥0.8.x，chunked + prefix
    默认开）；max_num_seqs 0.30 起文档默认 128（更老 256）；效率先验随版本
    线性插值（0.5.x=0.92 → 每个 minor +0.0143，封顶最新档 1.03）。
    """
    if version_key is None:
        return dict(GENERIC)
    major, minor = version_key[0], version_key[1]
    v1 = (major, minor) >= (0, 8)
    eff = min(1.03, 0.92 + max(0, major * 100 + minor - 4) * 0.0143)
    return {
        "scheduler": "v1" if v1 else "v0",
        "max_num_seqs": 128 if (major, minor) >= (0, 12) else 256,
        "max_num_batched_tokens": 8192 if v1 else None,
        "chunked_prefill": v1 or (major, minor) >= (0, 7),
        "prefix_caching": True,
        "eff": round(eff, 4),
    }


def nearest_known(version_key):
    """最近的已知版本 key（按 (major, minor) 距离）。"""
    if version_key is None:
        return None
    best, best_d = None, None
    for k in KNOWN_VERSIONS:
        kk = parse_version_key(k)
        d = abs(kk[0] - version_key[0]) * 100 + abs(kk[1] - version_key[1])
        if best_d is None or d < best_d:
            best, best_d = k, d
    return best


def resolve_version(version_str, overrides=None, log=print):
    """任意版本串 / GitHub 版本地址 → 引擎档案 dict。

    overrides: 显式启动参数（tp/max-num-seqs/max-num-batched-tokens/kv-cache-dtype/
               enable-prefix-caching 等），覆盖版本默认值。
    GitHub 地址（releases/tag/vX.Y.Z、tree/vX.Y.Z）→ 解析 tag → 目录/时代规则。
    返回 dict: version 输入原文、matched 已知档、scheduler、默认值（含覆盖）、eff。
    """
    s = str(version_str or "").strip()
    gh = parse_github_version(s)
    src_ver = gh[0] if (gh and gh[0]) else ("" if gh else s)
    key = parse_version_key(src_ver)
    dev = bool(gh[1] if gh else is_dev(s))
    matched = None
    if key is not None:
        exact = "%d.%d" % (key[0], key[1]) + (".%d" % key[2] if key[2] is not None else "")
        if exact in KNOWN_VERSIONS:
            matched = exact
        else:
            near = nearest_known(key)
            if near is not None:
                kk = parse_version_key(near)
                if abs(kk[0] - key[0]) * 100 + abs(kk[1] - key[1]) <= 2:
                    matched = near
    if matched is not None:
        base = dict(KNOWN_VERSIONS[matched])
        era = False
    elif key is not None:
        base = era_profile(key)
        matched = "%s（时代规则）" % (src_ver or "generic")
        era = True
    else:
        base = dict(GENERIC)
        matched = "generic"
        era = False
    out = {
        "input": s or "(未指定 → 最新已知档)",
        "matched": matched or "generic",
        "dev": dev,
        "scheduler": base["scheduler"],
        "max_num_seqs": base["max_num_seqs"],
        "max_num_batched_tokens": base["max_num_batched_tokens"],
        "chunked_prefill": base["chunked_prefill"],
        "prefix_caching": base["prefix_caching"],
        "eff": base["eff"],
        "overrides": dict(overrides or {}),
    }
    # 显式参数覆盖版本默认值
    ov = out["overrides"]
    if ov.get("max-num-seqs") not in (None, True, ""):
        try:
            out["max_num_seqs"] = int(float(ov["max-num-seqs"]))
        except (TypeError, ValueError):
            pass
    if ov.get("max-num-batched-tokens") not in (None, True, ""):
        try:
            out["max_num_batched_tokens"] = int(float(ov["max-num-batched-tokens"]))
        except (TypeError, ValueError):
            pass
    if ov.get("enable-prefix-caching") is False or ov.get("no-enable-prefix-caching") is True:
        out["prefix_caching"] = False
    if ov.get("no-enable-chunked-prefill") is True:
        out["chunked_prefill"] = False
    if out["max_num_batched_tokens"] is None:
        # v0 无 chunked prefill：batched tokens = max_model_len（大 chunk）
        out["max_num_batched_tokens"] = 32768
    if log and (era or dev):
        log("vLLM 版本 [%s] → %s 档（%s）" % (
            s or "(未指定)", out["matched"],
            "dev/fork 构建" if dev else ("GitHub tag → 时代规则" if gh else "时代规则")))
    return out


def known_version_list():
    """版本下拉列表：已知版本 + 自由输入提示。"""
    return sorted(KNOWN_VERSIONS.keys(), key=lambda k: parse_version_key(k) or (0, 0, 0))
