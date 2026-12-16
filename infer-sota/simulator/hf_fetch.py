# -*- coding: utf-8 -*-
"""HF / ModelScope 拉取模型 config.json（urllib 标准库，零新依赖）。

输入形态：
  - HF repo id:    "Qwen/Qwen3-32B" 或 "https://huggingface.co/Qwen/Qwen3-32B"
  - ModelScope:    "modelscope:Qwen/Qwen3-32B" 或 "ms:Qwen/Qwen3-32B"
  - 本地路径:      "D:/models/xxx/config.json"（存在即本地读取，不经网络）
返回 (config dict, 来源描述)；失败抛 ValueError 带原因。
"""
import json
import os
import urllib.request

HF_URL = "https://huggingface.co/{repo}/resolve/main/config.json"
MS_URL = "https://modelscope.cn/models/{repo}/resolve/master/config.json"
MS_API_URL = "https://modelscope.cn/api/v1/models/{repo}/repo?Revision=master&FilePath=config.json"
TIMEOUT = 30


def _http_get(url, timeout=TIMEOUT):
    req = urllib.request.Request(url, headers={
        "User-Agent": "infer-sota-simulator/1.0",
        "Accept": "application/json,text/plain,*/*",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return raw


def parse_source(spec):
    """解析模型来源描述 → (kind, repo_or_path)。kind ∈ local / hf / ms。"""
    s = str(spec or "").strip().strip('"').strip("'")
    if not s:
        raise ValueError("模型来源为空")
    low = s.lower()
    if os.path.isfile(s):
        return "local", s
    if low.startswith("modelscope:") or low.startswith("ms:"):
        repo = s.split(":", 1)[1].strip().strip("/")
        if not repo:
            raise ValueError("ModelScope repo id 为空")
        return "ms", repo
    if low.startswith("hf:"):
        repo = s.split(":", 1)[1].strip().strip("/")
        if not repo:
            raise ValueError("HF repo id 为空")
        return "hf", repo
    if "huggingface.co/" in low:
        repo = s.split("huggingface.co/", 1)[1].strip().strip("/")
        return "hf", repo
    if "modelscope.cn/models/" in low:
        repo = s.split("modelscope.cn/models/", 1)[1].strip().strip("/")
        return "ms", repo
    if low.startswith("http"):
        raise ValueError("不支持的 URL（支持 HF / ModelScope repo 或本地 config.json 路径）")
    if "/" in s and not s.startswith("/"):
        return "hf", s.strip("/")            # 默认按 HF repo id
    if os.path.isdir(s):
        cfg = os.path.join(s, "config.json")
        if os.path.isfile(cfg):
            return "local", cfg
        raise ValueError("目录中无 config.json: %s" % s)
    raise ValueError("无法识别的模型来源: %s（示例: Qwen/Qwen3-32B、modelscope:Qwen/Qwen3-32B、"
                     "或本地 config.json 路径）" % s)


def fetch_config(spec, log=print):
    """按来源拉取 config.json → (config dict, source_desc)。本地路径直接读。"""
    kind, target = parse_source(spec)
    if kind == "local":
        with open(target, encoding="utf-8") as f:
            cfg = json.load(f)
        return cfg, "local:%s" % target
    urls = []
    if kind == "hf":
        urls.append(HF_URL.format(repo=target))
    else:
        urls.append(MS_URL.format(repo=target))
        urls.append(MS_API_URL.format(repo=target))
    last_err = None
    for url in urls:
        try:
            log("拉取 config: %s" % url)
            raw = _http_get(url)
            cfg = json.loads(raw.decode("utf-8", "replace"))
            if isinstance(cfg, dict) and cfg:
                return cfg, "%s:%s" % (kind, target)
        except Exception as e:
            last_err = e
            log("  失败: %r" % e)
    raise ValueError("拉取 config 失败（%s）: %r —— 可检查 repo id 或改用本地 config.json"
                     % (kind, last_err))
