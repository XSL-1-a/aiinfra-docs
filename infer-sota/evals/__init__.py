# -*- coding: utf-8 -*-
"""evals —— 模型 API 评测（4 个公开基准：指令遵循 / 长上下文 / 工具调用 / JSON Schema）

不依赖 agent loop：批量 OpenAI 兼容 chat/completions 调用 + 纯程序化打分。
与 collector（采集）/ benchmark（压测）/ simulator（模拟）并列，结果落 SQLite
（eval_endpoints / eval_runs / eval_cases），逐用例轨迹写 data/evals/<run_id>/。

4 个开源公开基准套件（数据与评分规则对齐官方实现，默认共 55 题）：
  multi_if          ← Multi-IF（Meta，3 轮 × 8 语言，官方 IFEval 规则）
  longbench_v2      ← LongBench v2（THUDM，真实长文四选一）
  bfcl              ← BFCL v4（Berkeley，函数调用 AST）
  jsonschema_bench  ← JSONSchemaBench（EPFL，真实 schema 原生合规）
基准数据缓存到 data/bench_cache/（gitignore；首次使用自动下载，或
`python -m evals.bench_data prefetch` 一次性预下载）。
"""

SUITE_NAMES = ["multi_if", "longbench_v2", "bfcl", "jsonschema_bench"]

SUITE_LABELS = {
    "multi_if": "Multi-IF 多轮多语言指令遵循（Meta 开源基准）",
    "longbench_v2": "LongBench v2 长文理解四选一（THUDM 开源基准）",
    "bfcl": "BFCL v4 函数调用 AST（Berkeley 开源基准）",
    "jsonschema_bench": "JSONSchemaBench 真实 schema 原生合规（EPFL 开源基准）",
}

# Web 页面「测试类型」卡片用：短名 + 一句话说明（全部走默认参数）
SUITE_SHORT = {
    "multi_if": "Multi-IF 多轮指令",
    "longbench_v2": "LongBench v2 长文",
    "bfcl": "BFCL 工具调用",
    "jsonschema_bench": "JSONSchemaBench",
}

SUITE_DESCS = {
    "multi_if": "Meta Multi-IF：3 轮累积指令 × 8 种语言（含中文），回复逐轮沿用模型自己的真实回答；"
                "官方 IFEval 规则逐条校验 strict/loose。3 轮且末轮累积 ≥4 条指令的难子集，按语种各抽 2 段共 16 题。",
    "longbench_v2": "THUDM LongBench v2：真实长文四选一（single/multi-doc QA 等 6 类任务），答案字母精确匹配。"
                    "short 档 ≤8 万字符候选中按 seed 抽 8 题。",
    "bfcl": "Berkeley BFCL v4：multiple 4 / parallel 2 / parallel_multiple 12 / irrelevance 2，"
            "OpenAI tools 协议调用，官方 AST 规则判函数名与参数值。共 20 题。",
    "jsonschema_bench": "EPFL JSONSchemaBench：Github_ultra 6 + 大号 Github_hard 5（真实 schema，ultra 达 5 万字符级），"
                        "不启用约束解码，按 $schema 对应 draft 用 jsonschema 严格校验。共 11 题。",
}

DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = {
    "multi_if": 8192,
    "longbench_v2": 4096,
    "bfcl": 1024,
    "jsonschema_bench": 4096,
}

__all__ = ["SUITE_NAMES", "SUITE_LABELS", "SUITE_SHORT", "SUITE_DESCS",
           "DEFAULT_TEMPERATURE", "DEFAULT_MAX_TOKENS"]
