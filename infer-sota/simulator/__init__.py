# -*- coding: utf-8 -*-
"""infer-sota vLLM 模拟测试包（simulator）。

用采集器采集的真实硬件档案（GPU/CPU/拓扑/带宽探针）+ 任意 vLLM 版本 +
任意 HF/魔搭模型 config，解析法推演该模型在该机器上的 benchmark 模拟成绩
（TTFT / prefill 速度 / decode 速度 / out tok/s，各并发档），
并用实测 bench 数据做按目标校准（各并发误差 ≤ ±10%）。

模块：
    gpu_specs.py   内置 GPU 规格库（FLOPS/显存带宽，探针缺失时兜底）
    modelcfg.py    模型 config.json 解析 → 参数量/权重字节/KV/FLOPs 档案
    hf_fetch.py    HF / ModelScope 拉取 config.json（urllib，零新依赖）
    versions.py    vLLM 版本库与引擎默认值（任意版本输入 → 最近已知档）
    hardware.py    硬件档案：采集器数据 → 模拟硬件输入
    predict.py     性能模型（解析法推演，纯函数可单测）
    calibrate.py   校准：实测 bench 场景 → 按目标拟合修正因子 + 跨机迁移
    service.py     编排：一键模拟运行 → sim_runs 落库
    report.py      文本渲染 + SVG 曲线（模拟 vs 实测叠加）
"""

from . import gpu_specs, modelcfg, hf_fetch, versions, hardware, predict, calibrate, service, report  # noqa: F401
