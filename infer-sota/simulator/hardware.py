# -*- coding: utf-8 -*-
"""硬件档案：采集器采集数据 → 模拟硬件输入。

来源（三选一，均可）：
  1. 采集库：某主机最近一次采集 payload（GPU/CPU/拓扑/带宽探针，模拟硬件首选）
  2. 自定义 JSON：手工给出 GPU 数量/规格/带宽/拓扑（无采集数据时）
  3. 内置规格库兜底：仅 GPU 名称（无探针时 FLOPS/带宽用 datasheet 值）

decode 带宽口径：探针 d2d（CE/SM 大块 256MB 口径）× 2 —— 复制读+写双倍计，
流式读带宽 = 2N/T；已在标准 RTX 4090 上验证（2×506 ≈ 1008 GB/s = datasheet 峰值）。
探针缺失时回退内置规格库 mem_bw_gbps。
"""
import json

from . import gpu_specs


def _probe_big(pr, key, gpu_idx):
    """探针某卡大块（256MB）带宽（GB/s，项目口径）。"""
    d = (pr.get(key) or {}).get(str(gpu_idx)) or (pr.get(key) or {}).get(gpu_idx) or {}
    v = d.get("256MB")
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def from_collection_payload(payload, alias=None):
    """采集器 payload → 硬件档案 dict。payload 为 collections 表完整 JSON。"""
    if not isinstance(payload, dict):
        raise ValueError("采集 payload 不是 JSON 对象")
    gpus = payload.get("gpus") or []
    if not gpus:
        raise ValueError("采集 payload 中无 GPU 数据（gpus 为空）")
    g0 = gpus[0]
    name = g0.get("name") or "unknown"
    spec = gpu_specs.match_gpu(name) or {}
    pr = payload.get("probe") or {}
    n_gpu = len(gpus)

    # 每卡 decode 带宽：探针大块 ×2；无探针用内置规格
    bw_per_gpu = []
    n_probe = 0
    for i in range(n_gpu):
        ce = _probe_big(pr, "d2d_ce", i)
        sm = _probe_big(pr, "d2d_sm", i)
        big = max([v for v in (ce, sm) if v is not None] or [None])
        if big is not None:
            bw_per_gpu.append(2.0 * big)
            n_probe += 1
        else:
            bw_per_gpu.append(spec.get("mem_bw_gbps"))
    if n_probe == n_gpu:
        bw_source = "probe"
    elif n_probe > 0:
        bw_source = "probe+spec"
    else:
        bw_source = "spec"
    if all(v is None for v in bw_per_gpu):
        bw_per_gpu = [spec.get("mem_bw_gbps")] * n_gpu
        bw_source = "spec"

    topo = payload.get("topo") or {}
    pair_links = topo.get("pair_links") or {}
    topo_types = sorted({(v or {}).get("type") for v in pair_links.values() if v})
    nvlink = bool((payload.get("nvlink") or {}).get("present"))
    drv = payload.get("driver") or {}
    mi = payload.get("machine_info") or {}

    # 同构性：全部卡同型号 → 单卡规格即整机规格
    same_model = len({(g or {}).get("name") for g in gpus}) <= 1
    mem_gb = g0.get("memory_total_gb")
    sm_max = g0.get("clocks_max_sm")
    return {
        "alias": alias or payload.get("alias") or "unknown",
        "source": "collection:%s" % payload.get("id"),
        "gpu_count": n_gpu,
        "gpu_name": name,
        "gpu_same_model": same_model,
        "gpu_mem_gb": mem_gb,
        "gpu_sm_clock_max_mhz": sm_max,
        "gpu_compute_cap": g0.get("compute_cap") or spec.get("compute_cap"),
        "gpu_power_limit": g0.get("power_limit"),
        "bw_decode_gbps_per_gpu": bw_per_gpu,
        "bw_decode_gbps": bw_per_gpu[0] if bw_per_gpu else None,
        "bw_source": bw_source,
        "bw_p2p_gbps": _p2p_peak(pr),
        "nvlink": nvlink,
        "topo_types": topo_types,
        "driver_version": drv.get("driver_version"),
        "cuda_version": drv.get("cuda_version"),
        "cpu_model": mi.get("cpu_model"),
        "cpu_cores": mi.get("cpu_cores"),
        "mem_total_gb": mi.get("mem_total_gb"),
        "spec": spec,
    }


def _p2p_peak(pr):
    """探针 P2P 峰值带宽（GB/s，大块口径，任意卡对）。"""
    p2p = pr.get("p2p") or {}
    best = None
    for k, v in p2p.items():
        if isinstance(v, dict):
            val = v.get("256MB")
            if val is None:
                vals = [x for x in v.values() if isinstance(x, (int, float))]
                val = max(vals) if vals else None
        else:
            val = v
        try:
            val = float(val)
        except (TypeError, ValueError):
            continue
        if best is None or val > best:
            best = val
    return best


def from_custom(hw_json):
    """自定义硬件 JSON → 硬件档案。字段可缺省（缺省用内置规格库兜底）。

    示例: {"gpu_count": 8, "gpu_name": "NVIDIA GeForce RTX 4090",
           "gpu_mem_gb": 24, "bw_decode_gbps": 1012, "nvlink": false,
           "cpu_model": "...", "cpu_cores": 112, "mem_total_gb": 1007}
    """
    if isinstance(hw_json, str):
        try:
            hw_json = json.loads(hw_json)
        except Exception as e:
            raise ValueError("自定义硬件 JSON 解析失败: %r" % e)
    if not isinstance(hw_json, dict):
        raise ValueError("自定义硬件不是 JSON 对象")
    name = hw_json.get("gpu_name") or "unknown"
    spec = gpu_specs.match_gpu(name) or {}
    n_gpu = int(hw_json.get("gpu_count") or 0)
    if not n_gpu:
        raise ValueError("自定义硬件缺少 gpu_count")
    bw = hw_json.get("bw_decode_gbps")
    if bw is None:
        bw = spec.get("mem_bw_gbps")
    try:
        bw = float(bw)
    except (TypeError, ValueError):
        raise ValueError("bw_decode_gbps 不是数字")
    return {
        "alias": hw_json.get("alias") or "hw:custom",
        "source": "custom",
        "gpu_count": n_gpu,
        "gpu_name": name,
        "gpu_same_model": True,
        "gpu_mem_gb": hw_json.get("gpu_mem_gb") or spec.get("mem_gb"),
        "gpu_sm_clock_max_mhz": hw_json.get("gpu_sm_clock_max_mhz"),
        "gpu_compute_cap": hw_json.get("gpu_compute_cap") or spec.get("compute_cap"),
        "gpu_power_limit": hw_json.get("gpu_power_limit"),
        "bw_decode_gbps_per_gpu": [bw] * n_gpu,
        "bw_decode_gbps": bw,
        "bw_source": "custom" if hw_json.get("bw_decode_gbps") is not None else "spec",
        "bw_p2p_gbps": hw_json.get("bw_p2p_gbps"),
        "nvlink": bool(hw_json.get("nvlink")),
        "topo_types": hw_json.get("topo_types") or [],
        "driver_version": hw_json.get("driver_version"),
        "cuda_version": hw_json.get("cuda_version"),
        "cpu_model": hw_json.get("cpu_model"),
        "cpu_cores": hw_json.get("cpu_cores"),
        "mem_total_gb": hw_json.get("mem_total_gb"),
        "spec": spec,
    }


def hardware_signature(hw):
    """硬件签名（校准匹配用）：GPU 型号 × 卡数档 × 互联类。"""
    name = str(hw.get("gpu_name") or "").lower()
    fam = None
    for key in gpu_specs.GPU_SPECS:
        if key in name:
            fam = key
            break
    fam = fam or "unknown"
    n = int(hw.get("gpu_count") or 0)
    n_band = "1" if n <= 1 else ("2" if n <= 2 else ("4" if n <= 4 else "8+"))
    inter = "nvlink" if hw.get("nvlink") else "pcie"
    return "%s|%s|%s" % (fam, n_band, inter)
