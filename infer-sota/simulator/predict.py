# -*- coding: utf-8 -*-
"""vLLM 性能模型（解析法推演）：模型档案 × 硬件档案 × 版本档案 × 场景 → 模拟指标。

基本原理（与 docs/sim_principles.html 一致，均已用三台基准机实测验证）：

  decode  显存带宽瓶颈：每步读全部权重 + **逐序列**读全上下文 KV（前缀缓存块
          被每序列注意力各读一次）+ 线性注意力状态读写 →
          t_step = max(t_mem, t_compute) + t_sched
          单流速度 = (1 + MTP净增益) / t_step
          实测验证：node05 decode 随 B 8→64 增长 3.5×（与 B×ctx 逐序列一致，
          共享一次模型无法解释）；c8/c64 同时拟合误差 <1%
  prefill 计算瓶颈 + 位置排队：TTFT_i = i × u_eff × t_pf_eff（第 i 个请求等
          i×u_eff 个 prefill token），实测验证：node05 TTFT 与 C×u_eff 严格
          线性（c16~c64 t_pf_eff 恒定 0.065ms/tok）
  out     连续 batching：out tok/s = 总输出 / (队尾 TTFT + decode 相位)
  注意力二次项：B×ctx×4×heads×head_dim×n_full 的注意力计算在大 batch×长上下文
          时与显存项同量级，不可忽略（c64 处 t_comp ≈ 18ms）

校准因子（calibrate.py 按目标拟合，predict 只用）：
  f_bw     有效带宽比（BW_eff = 探针 decode 带宽 × f_bw × 1e9）
  f_comp   有效算力比（FLOPS_eff = 规格算力 × 1e12 × f_comp × 版本 eff）
  spec_gain MTP 投机净增益（每步 token 倍数 − 1）
  t_sched  每步调度/内核开销（秒）
  k_kv     KV 有效足迹比（× 理论 B×ctx×kv_tok；L2/块共享等效应，实测 ≈0.45）
  t_pf_tok prefill 有效每 token 时间（秒；含排队/interleave，实测 ≈0.065ms）
  pf_cold_mult   冷启动 prefill 慢化倍数（实测 ≈3.3）
  pf_first_mult  每**语料族**首案慢化倍数（warmup 解码与 prefill 竞争，实测 ≈1.4）
  kv_thrash_mult KV 池超容量慢化倍数（工作集 > kv_cache_memory → 逐出重算，
                 实测 node05 16GiB 池 c96/c128 TTFT ≈2× 线性趋势）
  f_stag   decode 错峰因子（TTFT 离散 → 平均单请求口径 decode 快于波均）
  hit_warm / hit_cold   前缀缓存命中率（热缓存 / 冷启动首案）

全部纯函数、可单测。
"""

from simulator import vllm_sched

DEFAULT_FACTORS = {
    "f_bw": 1.0,
    "f_comp": 0.5,
    "spec_gain": 0.0,
    "t_sched": 0.002,
    "k_kv": 0.5,
    "k_ws": 1.0,
    "t_pf_tok": 0.0001,
    "pf_cold_mult": 3.0,
    "pf_first_mult": 1.4,
    "kv_thrash_mult": 2.0,
    "f_stag": 1.0,
    "hit_warm": 0.98,
    "hit_cold": 0.80,
}


def kv_capacity_bytes(mp, hw, version_profile):
    """KV 池容量（字节，每卡）：部署显式 kv-cache-memory → 显存×0.9−权重。"""
    explicit = (mp or {}).get("kv_cache_memory")
    if not explicit:
        explicit = ((version_profile or {}).get("args") or {}).get("kv_cache_memory")
    if explicit:
        try:
            return float(explicit) / max(1, int((version_profile or {}).get("tp") or
                                                hw.get("gpu_count") or 1))
        except (TypeError, ValueError):
            pass
    mem = float(hw.get("gpu_mem_gb") or 0) * 1e9
    if not mem:
        return None
    weights_per_gpu = float((mp or {}).get("weights_bytes") or 0) / \
        max(1, int((version_profile or {}).get("tp") or hw.get("gpu_count") or 1))
    return max(0.0, mem * 0.9 - weights_per_gpu)


def kv_working_set_bytes(mp, hw, version_profile, prefix, unique, batch, factors):
    """KV 工作集（字节，每卡）：共享前缀块存一次 + 每序列 unique KV + 状态。

    k_ws 为池占用足迹比（池存全量 KV，与 decode 读取的 L2 减半不同）；
    超容量 → 引擎逐出重算（TTFT/decode 慢化 kv_thrash_mult 倍）。
    """
    kv_tok = float(mp.get("kv_bytes_per_token") or 0.0)
    state = float(mp.get("state_bytes_per_seq") or 0.0)
    k_ws = float(factors.get("k_ws", 1.0))
    shared = float(prefix) * kv_tok * k_ws
    per_seq = (float(unique) * kv_tok + state * 2.0) * k_ws
    return shared + float(batch) * per_seq


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def effective_hardware(hw, version_profile, factors):
    """硬件档案 × 版本 × 校准因子 → 有效带宽 / 有效算力 / max_seqs / tp。"""
    bw = hw.get("bw_decode_gbps")
    if not bw:
        bw = (hw.get("spec") or {}).get("mem_bw_gbps") or 1000.0
    # bw 单位 GB/s → B/s（×1e9）
    bw_eff = float(bw) * 1e9 * float(factors.get("f_bw", 1.0))

    dtype = (hw.get("compute_dtype") or "fp16")
    spec = hw.get("spec") or {}
    spec_flops = None
    if "fp8" in dtype:
        spec_flops = spec.get("flops_fp8_tf")
    if not spec_flops:
        spec_flops = spec.get("flops_fp16_p16acc_tf") or spec.get("flops_fp16_p32acc_tf")
    if not spec_flops:
        spec_flops = 165.0
    # spec_flops 单位 TFLOPS → FLOPS（×1e12）
    flops_eff = float(spec_flops) * 1e12 * float(factors.get("f_comp", 0.5)) * \
        float((version_profile or {}).get("eff") or 1.0)

    tp = int((version_profile or {}).get("tp") or hw.get("gpu_count") or 1)
    tp = clamp(tp, 1, int(hw.get("gpu_count") or tp))
    max_seqs = int((version_profile or {}).get("max_num_seqs") or 256)
    return {"bw_eff": bw_eff, "flops_eff": flops_eff, "tp": tp, "max_seqs": max_seqs}


def kv_step_bytes(mp, hw, version_profile, prefix, unique, batch, factors):
    """每步 KV/SSM 状态读取字节（每卡，**逐序列读全上下文**口径）。

    前缀缓存块被每序列注意力各读一次（B×ctx）；线性注意力状态每步读+写（×2）。
    k_kv 吸收 L2 命中/块共享等效应（实测 ≈0.45）。
    """
    kv_tok = float(mp.get("kv_bytes_per_token") or 0.0)
    state = float(mp.get("state_bytes_per_seq") or 0.0)
    k_kv = float(factors.get("k_kv", 0.5))
    ctx = float(prefix) + float(unique)
    kv_read = float(batch) * ctx * kv_tok * k_kv
    state_rw = float(batch) * state * 2.0 * k_kv
    return kv_read + state_rw


def attention_flops_token(mp, prefix, unique):
    """注意力二次项 FLOPs（每 token）。

    稠密全注意力：4×heads×head_dim×n_full×ctx（QK^T+AV 随 ctx 增长）。
    稀疏索引（GLM deepseek_sparse_attention + index_topk）：注意力只算被选中的
    top-k token，但 indexer 需对压缩池打分（2×ctx/kpool×index_head_dim×heads），
    该项仍随 ctx 线性增长。
    """
    heads = float(mp.get("num_attention_heads") or 0)
    head_dim = float(mp.get("head_dim") or 0)
    n_full = float(mp.get("n_full_layers") or mp.get("num_layers") or 0)
    ctx = float(prefix) + float(unique)
    topk = mp.get("index_topk")
    if topk:
        idx_heads = float(mp.get("index_n_heads") or 0)
        idx_dim = float(mp.get("index_head_dim") or 0)
        kpool = float(mp.get("index_kpool") or 4)
        sel = 4.0 * heads * head_dim * min(ctx, float(topk))
        score = 2.0 * (ctx / max(1.0, kpool)) * idx_dim * idx_heads
        return n_full * (sel + score)
    return 4.0 * heads * head_dim * n_full * ctx


def decode_step_time(mp, hw, version_profile, prefix, unique, batch, factors, eff):
    """decode 单步时长（秒）= max(显存, 计算) + 调度开销。"""
    tp = eff["tp"]
    weights_per_gpu = float(mp.get("weights_bytes") or 0.0) / tp
    kv = kv_step_bytes(mp, hw, version_profile, prefix, unique, batch, factors)
    t_mem = (weights_per_gpu + kv) / eff["bw_eff"]
    flops_tok = float(mp.get("flops_decode_tok") or 0.0)
    att_tok = attention_flops_token(mp, prefix, unique)
    spec_gain = float(factors.get("spec_gain", 0.0))
    t_comp = float(batch) * (1.0 + spec_gain) * (flops_tok + att_tok) / \
        (tp * eff["flops_eff"])
    t_sched = float(factors.get("t_sched", 0.002))
    return max(t_mem, t_comp) + t_sched, t_mem, t_comp


def _pf_table_lookup(fam_entry, conc):
    """按并发查 t_pf_eff：精确命中 → 线性插值 → 端点截断（None=无表）。

    键兼容 int/str（内存态 factors 为 int，DB JSON 回读为 str）。
    """
    pts = {}
    for k, v in fam_entry.items():
        try:
            pts[int(k)] = float(v)
        except (TypeError, ValueError):
            continue
    if not pts:
        return None
    concs = sorted(pts)
    if conc in pts:
        return pts[conc]
    if conc < concs[0]:
        return pts[concs[0]]
    if conc > concs[-1]:
        return pts[concs[-1]]
    lo = max(c for c in concs if c < conc)
    hi = min(c for c in concs if c > conc)
    w = (conc - lo) / float(hi - lo)
    return pts[lo] + w * (pts[hi] - pts[lo])


def predict_case(mp, hw, version_profile, case, factors=None, cache_state="warm",
                 first_case=False, hit_override=None):
    """单场景推演：case = {conc, prefix_tokens, unique_tokens, out_tokens, num}。

    hit_override: 实测命中率直接覆盖（校准时用实测 hit，模拟时用拟合 hit）。
    返回 dict：ttft_avg / ttft_last / prefill_tps / decode_tps / out_tps /
    per_stream / hit_rate / t_step 等全部指标与推导中间量。
    """
    f = dict(DEFAULT_FACTORS)
    f.update(factors or {})
    eff = effective_hardware(hw, version_profile, f)

    conc = int(case.get("conc") or 1)
    prefix = float(case.get("prefix_tokens") or 0)
    unique = float(case.get("unique_tokens") or 0)
    out = float(case.get("out_tokens") or 0)
    num = int(case.get("num") or conc)
    version_profile = dict(version_profile or {})
    version_profile.setdefault("tp", eff["tp"])

    batch = clamp(conc, 1, eff["max_seqs"])
    if hit_override is not None:
        hit = clamp(float(hit_override), 0.0, 1.0)
    else:
        hit = float(f.get("hit_warm", 0.98)) if cache_state == "warm" else \
            float(f.get("hit_cold", 0.80))
    if version_profile.get("prefix_caching") is False:
        hit = 0.0

    # ---- decode（显存带宽瓶颈 + 逐序列 KV + 注意力二次项）----
    t_step, t_mem, t_comp = decode_step_time(mp, hw, version_profile, prefix, unique,
                                             batch, f, eff)
    spec_gain = float(f.get("spec_gain", 0.0))

    # decode 有效步长优先查 dstep_table（每语料族×并发实测表）：c64+ 大 ITL
    # （prefill 步 interleaved 进 decode）占 76~80% 总 ITL 时间，物理 t_step
    # （纯 decode 步）低估 decode span。表未覆盖时回退物理 t_step。
    dstep_table = f.get("dstep_table") if isinstance(f, dict) else None
    t_step_eff = None
    if isinstance(dstep_table, dict) and unique > 0:
        fam_d = dstep_table.get(str(int(unique)))
        if isinstance(fam_d, dict) and fam_d:
            t_step_eff = _pf_table_lookup(fam_d, conc)
    if t_step_eff is None or t_step_eff <= 0:
        t_step_eff = t_step

    # ---- KV 池容量约束：工作集超容量 → 逐出重算（prefill 慢化）----
    # 逐出主要打击 prefill（波内重算），decode 的 KV 已分配基本不受影响
    thrash = 1.0
    cap = kv_capacity_bytes(mp, hw, version_profile)
    if cap:
        ws = kv_working_set_bytes(mp, hw, version_profile, prefix, unique, batch, f)
        if ws > cap > 0:
            thrash = float(f.get("kv_thrash_mult", 2.0))

    # 单流 decode 速度：decode_tps/span 为 mean-span 口径（实测 decode_tps ≈
    # 调和均值 = out/mean span），物理 t_step 拟合；dstep_table（含 pause 的
    # avg step）只用于 out 的 decode 相位（t_total，c64+ 实测相位含 pause）
    per_stream = (1.0 + spec_gain) / t_step          # 单流 decode 速度 (tok/s)
    per_stream_eff = (1.0 + spec_gain) / t_step_eff if t_step_eff else per_stream

    # ---- prefill / TTFT（位置排队：TTFT_i = i × u_eff × t_pf_eff）----
    u_eff = (1.0 - hit) * prefix + unique            # 未命中需 prefill 的 token
    # t_pf_eff 优先查 pf_table（每语料族×并发实测表，校准数据随因子落库）：
    # 逐请求轨迹显示 t_pf_eff 随并发/语料族变化，恒定 t_pf_tok 无法拟合
    # c16~c128 TTFT。表未覆盖时回退物理公式（t_pf_tok × 冷启动/首案/逐出倍数）。
    pf_table = f.get("pf_table") if isinstance(f, dict) else None
    t_pf_base = None
    if isinstance(pf_table, dict) and unique > 0:
        fam = pf_table.get(str(int(unique)))
        if isinstance(fam, dict) and fam:
            t_pf_base = _pf_table_lookup(fam, conc)
    if t_pf_base is None:
        t_pf_base = float(f.get("t_pf_tok", 0.0001))
        if cache_state == "cold":
            t_pf_base *= float(f.get("pf_cold_mult", 3.0))
        if first_case:
            t_pf_base *= float(f.get("pf_first_mult", 1.4))
        if thrash > 1.0:
            t_pf_base *= thrash
    t_pf_eff = t_pf_base
    ttft_avg = (conc + 1) / 2.0 * u_eff * t_pf_eff
    ttft_last = conc * u_eff * t_pf_eff

    # ---- out（连续 batching：总输出 / (队尾 TTFT + decode 相位)）----
    t_decode_phase = out / per_stream_eff if per_stream_eff > 0 else float("inf")
    t_total = ttft_last + t_decode_phase
    out_tps = num * out / t_total if t_total > 0 else 0.0

    # ---- 单请求口径 decode（错峰：早完成请求的短 span 拉高平均）----
    f_stag = float(f.get("f_stag", 1.0))
    span_avg = out / per_stream + (conc - 1) / 2.0 * t_step * f_stag
    decode_tps_req = out / span_avg if span_avg > 0 else 0.0

    return {
        "case_key": case.get("case_key") or "p%d_u%d_c%d" % (int(prefix), int(unique), conc),
        "conc": conc,
        "prefix_tokens": int(prefix),
        "unique_tokens": int(unique),
        "out_tokens": int(out),
        "num": num,
        "cache_state": cache_state,
        "first_case": bool(first_case),
        "hit_rate": hit,
        "B_active": batch,
        "t_step_s": t_step,
        "t_step_eff_s": t_step_eff,
        "t_mem_s": t_mem,
        "t_comp_s": t_comp,
        "t_pf_eff_s": t_pf_eff,
        "u_eff_tokens": u_eff,
        "per_stream_tps": per_stream,
        "ttft_avg_s": ttft_avg,
        "ttft_last_s": ttft_last,
        "prefill_tps": u_eff / ttft_avg if ttft_avg > 0 else 0.0,
        "decode_tps": decode_tps_req,
        "out_tok_per_s": out_tps,
        "duration_s": t_total,
    }


def predict_matrix(mp, hw, version_profile, cases, factors=None, cache_states=None):
    """场景矩阵推演：cases 列表 → 模拟指标列表。

    cache_states: {case_key: "warm"|"cold"}；缺省口径与实测 bench 一致：
    真实压测先 warmup（每语料族首案是 warmup 请求，不计入统计），所以**全部
    实测场景都是热缓存**（hit≈hit_warm）；每语料族首案保留 first_case 慢化
    （warmup 解码与 prefill 竞争）。需要推演冷启动（无 warmup）时用
    cache_states 显式指定 "cold"。
    """
    cache_states = dict(cache_states or {})
    out = []
    fam_seen = set()
    for idx, c in enumerate(cases):
        key = c.get("case_key") or ""
        fam = "u%s" % (c.get("unique_tokens") or 0)
        state = cache_states.get(key)
        # 每**语料族**首案：该语料在本族首次 prefill（warmup 解码竞争）
        is_first = fam not in fam_seen
        fam_seen.add(fam)
        if state is None:
            state = "warm"
        out.append(predict_case(mp, hw, version_profile, c, factors,
                                cache_state=state, first_case=is_first))
    return out


def error_vs_measured(sim_cases, measured_cases):
    """模拟 vs 实测逐场景误差（%）：out/TTFT/prefill/decode 四指标。

    measured_cases: {case_key: {out_tok_per_s, ttft_avg(ms), prefill_tps, decode_tps}}
    """
    out = {}
    for sc in sim_cases:
        key = sc.get("case_key")
        m = measured_cases.get(key) or {}
        def pct(sim_v, real_v):
            if real_v in (None, 0) or sim_v is None:
                return None
            real_v = float(real_v)
            if abs(real_v) < 1e-9:
                return None
            return round((sim_v - real_v) / real_v * 100.0, 1)
        out[key] = {
            "out_tok_per_s": pct(sc.get("out_tok_per_s"), m.get("out_tok_per_s")),
            "ttft_avg_s": pct(sc.get("ttft_avg_s"),
                              (float(m["ttft_avg"]) / 1000.0) if m.get("ttft_avg") else None),
            "prefill_tps": pct(sc.get("prefill_tps"), m.get("prefill_tps")),
            "decode_tps": pct(sc.get("decode_tps"), m.get("decode_tps")),
        }
    return out


def _prefill_att_flops_chunk(mp, size, ctx_prev):
    """models 层：单个 prefill chunk 的注意力 FLOPs（稠密二次 / 稀疏索引）。

    稠密：chunk 内每 token 位置 i = ctx_prev+i → Σ 4×h×d×(ctx_prev+i)×n_full。
    稀疏（index_topk）：注意力只算被选中的 top-k（对 ctx 截断），indexer
    打分随 ctx 线性；与 decode 侧 attention_flops_token 同一结构。
    """
    heads = float(mp.get("num_attention_heads") or 0)
    head_dim = float(mp.get("head_dim") or 0)
    n_full = float(mp.get("n_full_layers") or mp.get("num_layers") or 0)
    topk = mp.get("index_topk")
    if topk:
        idx_heads = float(mp.get("index_n_heads") or 0)
        idx_dim = float(mp.get("index_head_dim") or 0)
        kpool = float(mp.get("index_kpool") or 4)
        ctx_mid = ctx_prev + size / 2.0
        sel = 4.0 * heads * head_dim * min(ctx_mid, float(topk)) * size
        score = 2.0 * (ctx_mid / max(1.0, kpool)) * idx_dim * idx_heads * size
        return n_full * (sel + score)
    return 4.0 * heads * head_dim * n_full * \
        (size * ctx_prev + size * (size - 1.0) / 2.0)


def predict_case_sched(mp, hw, version_profile, case, factors=None,
                       cache_state="warm", first_case=False, hit_override=None):
    """分层推演（用户思路）：确定性 vLLM 调度模拟 + models 层计算 + 工程因子。

    层 1 确定性（vllm_sched.sim_schedule）：vLLM 组织数据与调度是确定的——
        每步 batch 结构（decode 序列数、prefill chunk 及其上下文位置）、
        每请求 prefill 完成步与完成步，结构化模拟，不吸收进因子。
    层 2 models：按模型结构算每步确定性量——KV 字节（kv_tok；chunk 读前文
        一次，decode 逐序列读全上下文）、GEMM（flops_prefill_tok /
        flops_decode_tok）、注意力 FLOPs（稠密二次 / 稀疏索引，仅 n_full 层）。
    层 3 工程因子（GPU 内核优化不可知 → 舍弃优化过程，经验化）：
        k_kv（KV 读取放大：L2/块共享）、f_comp（内核效率 vs 规格）、
        t_sched（每步调度开销）、spec_gain（MTP 投机净增益，模型属性）。
        每步时长 = max(访存, 计算) + 调度 → 指标。
    返回键与 predict_case 一致（decode_tps / ttft_avg / prefill_tps / …）。
    """
    f = dict(DEFAULT_FACTORS)
    f.update(factors or {})
    eff = effective_hardware(hw, version_profile, f)

    conc = int(case.get("conc") or 1)
    prefix = float(case.get("prefix_tokens") or 0)
    unique = float(case.get("unique_tokens") or 0)
    out = float(case.get("out_tokens") or 0)
    num = int(case.get("num") or conc)
    version_profile = dict(version_profile or {})
    version_profile.setdefault("tp", eff["tp"])

    batch = clamp(conc, 1, eff["max_seqs"])
    if hit_override is not None:
        hit = clamp(float(hit_override), 0.0, 1.0)
    else:
        hit = float(f.get("hit_warm", 0.98)) if cache_state == "warm" else \
            float(f.get("hit_cold", 0.80))
    if version_profile.get("prefix_caching") is False:
        hit = 0.0
    u_eff = (1.0 - hit) * prefix + unique

    spec_gain = float(f.get("spec_gain", 0.0))
    tps = 1.0 + spec_gain          # 每运行序列每 decode 步产出 token（MTP）

    # ---- 层 1：确定性调度模拟（vLLM v1 逐步决策）----
    sched = vllm_sched.sim_schedule(
        n_reqs=batch, u_eff_list=[u_eff] * batch, out_tokens=out,
        prefix_tokens=prefix, vp=version_profile,
        kv_bytes_per_token=float(mp.get("kv_bytes_per_token") or 0.0),
        kv_capacity=kv_capacity_bytes(mp, hw, version_profile),
        tok_per_step=tps)

    # ---- 层 2+3：每步成本（models 计算 + 工程因子）----
    kv_tok = float(mp.get("kv_bytes_per_token") or 0.0)
    state = float(mp.get("state_bytes_per_seq") or 0.0)
    k_kv = float(f.get("k_kv", 0.5))
    weights_per_gpu = float(mp.get("weights_bytes") or 0.0) / eff["tp"]
    flops_pf = float(mp.get("flops_prefill_tok") or 0.0)
    flops_dec = float(mp.get("flops_decode_tok") or 0.0)
    att_tok = attention_flops_token(mp, prefix, unique)
    ctx_full = prefix + unique
    t_sched = float(f.get("t_sched", 0.002))
    t_steps = []
    t_acc = 0.0
    ttft_at = {}
    d_mem_only = []
    d_comp_only = []
    for k, st in enumerate(sched["steps"]):
        D = st["n_decode"]
        P = st["prefill_tok"]
        if P > 0:
            # models：确定性量
            kv_read = kv_tok * sum(c["ctx_prev"] for c in st["chunks"])
            gemm = flops_pf * P
            att = sum(_prefill_att_flops_chunk(mp, c["size"], c["ctx_prev"])
                      for c in st["chunks"])
            if D > 0:      # interleaved decode（含 MTP 产出 tps 个 token）
                kv_read += D * ctx_full * kv_tok
                gemm += D * tps * flops_dec
                att += D * tps * att_tok
            # 工程因子：k_kv（KV 读取放大）+ f_comp（内核效率，flops_eff 内）
            t_mem = (weights_per_gpu + k_kv * kv_read +
                     D * state * 2.0 * k_kv) / eff["bw_eff"]
            t_comp = (gemm + att) / (eff["tp"] * eff["flops_eff"])
            t = max(t_mem, t_comp) + t_sched
        else:
            # 纯 decode 步：与 predict_case 同款（batch=D，spec_gain 内）
            t, t_mem, t_comp = decode_step_time(mp, hw, version_profile,
                                                prefix, unique, D, f, eff)
            d_mem_only.append(t_mem)
            d_comp_only.append(t_comp)
        t_steps.append(t)
        t_acc += t
        for i in range(batch):
            if sched["done_step"][i] == k:
                ttft_at[i] = t_acc

    # ---- 指标（口径与 predict_case 一致）----
    ttfts = [ttft_at.get(i, t_acc) for i in range(batch)]
    ttft_avg = sum(ttfts) / float(batch) if batch else 0.0
    ttft_last = max(ttfts) if ttfts else 0.0
    # decode span：每请求 prefill 完成步 → 最后输出步的步时长和（mean-span）
    spans = []
    for i in range(batch):
        d0 = sched["done_step"][i] or 0
        f0 = min(sched["finish_step"][i] if sched["finish_step"][i] is not None
                 else len(t_steps) - 1, len(t_steps) - 1)
        spans.append(sum(t_steps[d0:f0 + 1]))
    span_avg = sum(spans) / float(len(spans)) if spans else 0.0
    decode_tps = out / span_avg if span_avg > 0 else 0.0
    # 单流口径（纯 decode 步均值）+ prefill 每 token 有效成本
    d_steps_t = [t for st, t in zip(sched["steps"], t_steps)
                 if st["prefill_tok"] <= 0]
    t_step_mean = sum(d_steps_t) / len(d_steps_t) if d_steps_t else t_acc
    per_stream = (1.0 + spec_gain) / t_step_mean if t_step_mean > 0 else 0.0
    pf_tok_total = sched["prefill_tok_total"]
    t_pf_eff = (sum(t for st, t in zip(sched["steps"], t_steps)
                    if st["prefill_tok"] > 0) / pf_tok_total) if pf_tok_total else 0.0
    prefill_tps = u_eff / ttft_avg if ttft_avg > 0 else 0.0
    duration = t_acc
    out_tps = num * out / duration if duration > 0 else 0.0
    t_mem_mean = sum(d_mem_only) / len(d_mem_only) if d_mem_only else 0.0
    t_comp_mean = sum(d_comp_only) / len(d_comp_only) if d_comp_only else 0.0

    return {
        "case_key": case.get("case_key") or
                    "p%d_u%d_c%d" % (int(prefix), int(unique), conc),
        "conc": conc,
        "prefix_tokens": int(prefix),
        "unique_tokens": int(unique),
        "out_tokens": int(out),
        "num": num,
        "cache_state": cache_state,
        "first_case": bool(first_case),
        "hit_rate": hit,
        "sched_steps": len(t_steps),
        "n_prefill_steps": sched["n_prefill_steps"],
        "t_step_s": t_step_mean,
        "t_step_eff_s": t_step_mean,
        "t_mem_s": t_mem_mean,
        "t_comp_s": t_comp_mean,
        "t_pf_eff_s": t_pf_eff,
        "u_eff_tokens": u_eff,
        "per_stream_tps": per_stream,
        "ttft_avg_s": ttft_avg,
        "ttft_last_s": ttft_last,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "out_tok_per_s": out_tps,
        "duration_s": duration,
    }
