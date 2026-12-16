# -*- coding: utf-8 -*-
"""内置 GPU 规格库：FLOPS / 显存带宽 / 显存（探针缺失或字段缺失时兜底）。

数值口径：
  flops_fp16_p32acc  FP16/BF16 GEMM、FP32 累加的稠密峰值（TFLOPS，每卡）
  flops_fp16_p16acc  FP16/BF16 累加（vLLM 常用，≈2×p32acc）
  flops_fp8          FP8 稠密峰值（≈2×fp16_p16acc）
  mem_bw_gbps        显存带宽（GB/s，HBM 流量口径）
匹配规则：GPU 名称包含 key（大小写不敏感）即命中；未命中返回 None（调用方兜底）。

来源：NVIDIA 官方 datasheet 值（dense / 非 sparsity）。
"""

GPU_SPECS = {
    # key: (flops_fp16_p32acc TFLOPS, flops_fp16_p16acc, flops_fp8, mem_bw GB/s, mem_gb, cc)
    "rtx 5090": (104.8, 209.5, 419.0, 1792, 32, "12.0"),
    "rtx 5080": (56.3, 112.6, 225.2, 960, 16, "12.0"),
    "rtx 4090": (82.6, 165.2, 330.4, 1008, 24, "8.9"),
    "rtx 4090d": (74.8, 149.7, 299.4, 1008, 24, "8.9"),
    "rtx 4080": (48.7, 97.4, 194.6, 717, 16, "8.9"),
    "rtx 3090": (35.6, 71.0, 0, 936, 24, "8.6"),
    "rtx 3080": (29.8, 58.8, 0, 760, 10, "8.6"),
    "l20": (119.0, 119.0, 238.0, 864, 48, "8.9"),
    "l40": (181.7, 362.6, 725.2, 864, 48, "8.9"),
    "l40s": (181.7, 362.6, 725.2, 864, 48, "8.9"),
    "a100": (312.0, 312.0, 624.0, 2039, 80, "8.0"),
    "a800": (312.0, 312.0, 624.0, 2039, 80, "8.0"),
    "h100": (989.5, 989.5, 1979.0, 3350, 80, "9.0"),
    "h800": (989.5, 989.5, 1979.0, 3350, 80, "9.0"),
    "h200": (989.5, 989.5, 1979.0, 4800, 141, "9.0"),
    "h20": (148.0, 148.0, 296.0, 4000, 96, "9.0"),
    "gb200": (2500.0, 2500.0, 5000.0, 8000, 192, "10.0"),
    "910b": (376.0, 376.0, 752.0, 1600, 64, "8.0"),
    "910c": (780.0, 780.0, 1560.0, 3200, 128, "8.5"),
}


def match_gpu(name):
    """按名称匹配内置规格：返回 dict 或 None。名称含 key 即命中（优先长 key）。"""
    if not name:
        return None
    low = str(name).lower()
    best = None
    for key, spec in GPU_SPECS.items():
        if key in low and (best is None or len(key) > len(best[0])):
            best = (key, spec)
    if best is None:
        return None
    key, (f32, f16, f8, bw, mem, cc) = best
    return {"key": key, "flops_fp16_p32acc_tf": f32, "flops_fp16_p16acc_tf": f16,
            "flops_fp8_tf": f8, "mem_bw_gbps": bw, "mem_gb": mem, "compute_cap": cc}


def flops_for_dtype(spec, dtype="fp16"):
    """按激活/计算精度取稠密峰值 TFLOPS。vLLM W4A16/W8A8 走 fp16/fp8 GEMM。"""
    if spec is None:
        return None
    dtype = (dtype or "fp16").lower()
    if "fp8" in dtype or "e4m3" in dtype:
        return spec.get("flops_fp8_tf") or None
    return spec.get("flops_fp16_p16acc_tf") or spec.get("flops_fp16_p32acc_tf")
