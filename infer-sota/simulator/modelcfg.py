# -*- coding: utf-8 -*-
"""模型 config.json 解析 → 结构化模型档案（参数量 / 权重字节 / KV / FLOPs）。

支持：
  - HF / ModelScope repo id（经 hf_fetch 拉取 config.json）
  - 本地 config.json 文件路径
  - 目标机模型目录（service 层经 ssh 读取后传入）
  - 嵌套 text_config（多模态结构，如 Glm5NextForConditionalGeneration / Qwen4Moe…）

推导口径（vLLM 视角）：
  params_total          总参数量（含 embedding 双份、MoE 全部专家、MTP 层）
  params_active         每 token 激活参数量（MoE: top-k 专家 + shared；注意力全激活）
  weights_bytes         权重总字节（量化感知：按 quantization_config 分模块定 dtype）
  weights_bytes_per_gpu 权重每卡字节（= weights_bytes / TP）
  kv_bytes_per_token    KV cache 每 token 总字节（MHA/GQA/MLA/混合线性注意力感知，
                        按 kv-cache-dtype 定宽）
  state_bytes_per_seq   线性注意力（linear_attention 层）每序列 SSM 状态字节（fp32）
  flops_decode_tok      decode 每 token FLOPs（≈ 2 × params_active）
  flops_prefill_tok     prefill 每 token FLOPs（≈ 2 × params_active；indexer 二次项等
                        非理想性由校准因子吸收）
全部纯函数、可单测；解析失败抛 ValueError 带原因。
"""
import json
import os

# 量化字节/权重（含 scale 开销）
QUANT_BYTES_PER_WEIGHT = {
    "bf16": 2.0, "f16": 2.0, "fp16": 2.0, "float16": 2.0, "bfloat16": 2.0,
    "fp8": 1.0, "e4m3": 1.0, "e5m2": 1.0, "float8": 1.0,
    "int8": 1.0, "w8a8": 1.0, "w8a16": 1.0,
    "int4": 0.5, "w4a16": 0.5, "w4a8": 0.5, "awq": 0.5, "gptq": 0.5,
    "int3": 0.375, "w3a16": 0.375,
}
# group scale 开销：GPTQ/AWQ group_size=128 → 每 128 权重一个 32bit scale(+zero)
GROUP_SCALE_BYTES_PER_WEIGHT = 4.0 / 128.0 * 2   # scale + zero，保守 0.0625


def _g(cfg, *names, default=None):
    """从 config 里按序取第一个存在的键。"""
    for n in names:
        if isinstance(cfg, dict) and n in cfg and cfg[n] is not None:
            return cfg[n]
    return default


def text_config_of(cfg):
    """多模态 config 取 text_config；纯语言模型返回原 dict。"""
    if isinstance(cfg, dict):
        for key in ("text_config", "language_config", "model_config"):
            sub = cfg.get(key)
            if isinstance(sub, dict) and sub:
                return sub
    return cfg if isinstance(cfg, dict) else {}


def load_config_from_file(path):
    """读本地 config.json 文件（utf-8-sig 兼容 BOM）。"""
    if not os.path.isfile(path):
        raise ValueError("config 文件不存在: %s" % path)
    try:
        with open(path, encoding="utf-8-sig") as f:
            return json.load(f)
    except Exception as e:
        raise ValueError("config 文件解析失败: %r" % e)


def _quant_bytes(cfg, module_hint=""):
    """按 quantization_config 判断某类模块的权重字节/权重。

    module_hint: 模块名片段（"expert"/"self_attn"/"linear_attn"/"embed"/"lm_head"/""）。
    规则（覆盖 GPTQ/AutoRound dynamic 负规则与 FP8 modules_to_not_convert 两种形态）：
      - 无 quantization_config → 模型 dtype（bf16/fp16 → 2B）
      - fp8 → 1B/权重（block scale 开销可忽略）
      - gptq/awq/w4a16 → bits/8 + group scale 开销
      - modules_to_not_convert / dynamic 负规则命中该模块 → 保持 BF16（2B）
    """
    t = text_config_of(cfg)
    q = _g(cfg, "quantization_config") or _g(t, "quantization_config") or {}
    dtype = (_g(t, "dtype") or _g(t, "torch_dtype") or "bfloat16").lower()
    if not q:
        return QUANT_BYTES_PER_WEIGHT.get(dtype, 2.0)

    method = str(_g(q, "quant_method") or _g(q, "method") or "").lower()
    bits = _g(q, "bits")
    # 命中不转换名单（子串匹配；dynamic 负规则键 "-:pattern" 去掉前缀取 pattern）
    not_convert = []
    for pat in (_g(q, "modules_to_not_convert") or []):
        not_convert.append(str(pat).lower())
    dyn = _g(q, "dynamic") or {}
    if isinstance(dyn, dict):
        for k in dyn:
            kk = str(k).lower()
            if kk.startswith("-:"):
                not_convert.append(kk[2:])
            elif kk.startswith("+:"):
                continue
    if module_hint:
        hint = module_hint.lower()
        for pat in not_convert:
            # 形如 "mlp\.gate_proj" 的正则片段按普通子串宽松匹配（转义符剥离）
            plain = pat.replace("\\", "").replace(".*", "")
            if plain and plain in hint:
                return QUANT_BYTES_PER_WEIGHT.get(dtype, 2.0)

    if "fp8" in method or "float8" in method:
        return QUANT_BYTES_PER_WEIGHT["fp8"]
    if bits is not None:
        try:
            bits = float(bits)
            base = bits / 8.0
            group = _g(q, "group_size") or 128
            if group and method in ("gptq", "awq", "") :
                base += GROUP_SCALE_BYTES_PER_WEIGHT * (128.0 / float(group))
            return base
        except (TypeError, ValueError):
            pass
    if "gptq" in method or "awq" in method or "autoround" in method:
        return QUANT_BYTES_PER_WEIGHT["int4"] + GROUP_SCALE_BYTES_PER_WEIGHT
    return QUANT_BYTES_PER_WEIGHT.get(dtype, 2.0)


def _attn_params_per_layer(t):
    """每层注意力参数量（MHA/GQA/MLA 通吃）。head_dim=0 → hidden/heads。"""
    hidden = int(_g(t, "hidden_size", default=0) or 0)
    heads = int(_g(t, "num_attention_heads", "n_heads", default=0) or 0)
    kv_heads = int(_g(t, "num_key_value_heads", "n_kv_heads", default=heads) or heads)
    head_dim = int(_g(t, "head_dim", default=0) or 0) or (hidden // heads if heads else 0)
    q_lora = _g(t, "q_lora_rank")
    kv_lora = _g(t, "kv_lora_rank")
    if kv_lora:                                   # MLA（DeepSeek/GLM 式）
        q_lora = int(q_lora or hidden // 2)
        rope = 64                                 # 常见 qk_rope_head_dim=64
        q_a = hidden * q_lora
        q_b = q_lora * (heads * head_dim)         # q_b 输出 = heads × head_dim
        kv_a = hidden * (kv_lora + rope)
        kv_b = kv_lora * (heads * head_dim)
        o = (heads * head_dim) * hidden
        return q_a + q_b + kv_a + kv_b + o
    q = hidden * heads * head_dim
    k = hidden * kv_heads * head_dim
    v = hidden * kv_heads * head_dim
    o = (heads * head_dim) * hidden
    return q + k + v + o


def _ffn_params_per_layer(t, moe=False):
    """每层 FFN 参数量：dense = 3×hidden×intermediate（gate/up/down）；MoE = 专家数×同式。"""
    hidden = int(_g(t, "hidden_size", default=0) or 0)
    if moe:
        inter = int(_g(t, "moe_intermediate_size", default=0) or 0) or \
            int(_g(t, "intermediate_size", default=0) or 0)
        experts = int(_g(t, "n_routed_experts", "num_experts", default=0) or 0)
        shared_inter = int(_g(t, "shared_expert_intermediate_size",
                              "n_shared_experts", default=0) or 0)
        per_expert = 3 * hidden * inter
        # shared_expert_intermediate_size 是中间维（≥100 才是维度而非专家个数）
        shared = 3 * hidden * shared_inter if shared_inter and shared_inter >= 100 else 0
        return experts * per_expert + shared
    inter = int(_g(t, "intermediate_size", default=0) or 0)
    return 3 * hidden * inter


def parse_model_profile(cfg, model_name=None, source=None, kv_dtype=None):
    """config dict → 模型档案 dict。解析失败抛 ValueError。

    kv_dtype: KV cache 精度（"fp8"/"bf16"/"auto"）——vLLM 启动参数 kv-cache-dtype；
              fp8 → 1B/token，bf16/auto → 2B/token。缺省 auto（按模型 dtype 宽）。
    """
    if not isinstance(cfg, dict):
        raise ValueError("config 不是 JSON 对象")
    t = text_config_of(cfg)
    hidden = int(_g(t, "hidden_size", default=0) or 0)
    layers = int(_g(t, "num_hidden_layers", "n_layers", default=0) or 0)
    heads = int(_g(t, "num_attention_heads", "n_heads", default=0) or 0)
    if not hidden or not layers or not heads:
        raise ValueError("config 缺少 hidden_size/num_hidden_layers/num_attention_heads")
    vocab = int(_g(t, "vocab_size", default=0) or 0)
    head_dim = int(_g(t, "head_dim", default=0) or 0) or (hidden // heads)
    kv_heads = int(_g(t, "num_key_value_heads", "n_kv_heads", default=heads) or heads)
    kv_lora = _g(t, "kv_lora_rank")
    moe = bool(_g(t, "n_routed_experts", "num_experts", default=0))
    experts = int(_g(t, "n_routed_experts", "num_experts", default=0) or 0)
    experts_per_tok = int(_g(t, "num_experts_per_tok", default=0) or 0)
    first_dense = int(_g(t, "first_k_dense_replace", default=0) or 0)
    layer_types = _g(t, "layer_types") or []
    n_linear = sum(1 for x in layer_types if "linear" in str(x))
    # 全注意力层 = 非 linear 层（GLM 的全注意力层名为 deepseek_sparse_attention，
    # 不含 "full" 字样，不能用 "full" in type 匹配）
    n_full = (len(layer_types) - n_linear) if layer_types else layers
    index_topk = _g(t, "index_topk", "indexer_budget")
    tie_emb = bool(_g(t, "tie_word_embeddings", default=False) or
                   _g(cfg, "tie_word_embeddings", default=False))
    dtype = (_g(t, "dtype") or _g(t, "torch_dtype") or "bfloat16").lower()

    # ---- 参数量（分模块，便于按模块定量化 dtype）----
    emb_params = vocab * hidden * (1 if tie_emb else 2)
    n_moe_layers = (layers - first_dense) if (moe and first_dense) else (layers if moe else 0)
    n_dense_layers = layers - n_moe_layers
    attn_per_layer = _attn_params_per_layer(t)
    attn_params = attn_per_layer * layers
    dense_params = _ffn_params_per_layer(t, moe=False) * n_dense_layers
    moe_params = _ffn_params_per_layer(t, moe=True) * n_moe_layers
    # MTP 层（speculative draft）：1 层注意力 + 1 层 FFN/专家（近似，量化同主体）
    mtp_cfg = _g(t, "mtp") or {}
    mtp_layers = int(_g(t, "mtp_num_hidden_layers",
                        _g(mtp_cfg, "num_hidden_layers", default=0) or 0, default=0) or 0)
    mtp_params = (attn_per_layer + (_ffn_params_per_layer(t, moe=moe) if moe else
                                    _ffn_params_per_layer(t, moe=False))) * mtp_layers
    other_params = int(0.02 * (attn_params + dense_params + moe_params))   # norm/misc 余量

    params_total = emb_params + attn_params + dense_params + moe_params + mtp_params + other_params

    # ---- 每模块权重字节（量化感知）----
    b_attn = _quant_bytes(cfg, "self_attn")
    b_dense = _quant_bytes(cfg, "mlp.gate_proj")     # dense MLP（命中 not_convert → BF16）
    b_expert = _quant_bytes(cfg, "experts.0.gate_proj")
    b_emb = _quant_bytes(cfg, "embed_tokens")
    b_mtp = b_attn
    weights_bytes = (attn_params * b_attn + dense_params * b_dense +
                     moe_params * b_expert + emb_params * b_emb +
                     mtp_params * b_mtp + other_params * 2.0)

    # ---- 激活参数（每 token）----
    if moe and experts_per_tok:
        per_expert = 3 * hidden * (int(_g(t, "moe_intermediate_size", default=0) or 0) or
                                   int(_g(t, "intermediate_size", default=0) or 0))
        shared_inter = int(_g(t, "shared_expert_intermediate_size",
                              "n_shared_experts", default=0) or 0)
        active_moe = experts_per_tok * per_expert + \
            (3 * hidden * shared_inter if shared_inter and shared_inter >= 100 else 0)
    elif moe:
        active_moe = _ffn_params_per_layer(t, moe=True)
    else:
        active_moe = _ffn_params_per_layer(t, moe=False)
    params_active_per_layer = attn_per_layer + active_moe
    params_active = params_active_per_layer * layers

    # ---- KV cache 每 token 字节 ----
    kv_dtype_bytes = 2.0        # 默认按模型 dtype 宽（vLLM auto）
    if kv_dtype and "fp8" in str(kv_dtype).lower():
        kv_dtype_bytes = 1.0    # kv-cache-dtype=fp8_e4m3/e5m2 → 1B
    if moe and n_linear:
        # 混合线性注意力：full 层 KV（MLA: kv_lora+rope；MHA/GQA: 2×kv_heads×head_dim）
        # + linear 层 SSM 状态（每序列）
        n_full_eff = n_full or layers
        if kv_lora:
            kv_bytes_per_token = n_full_eff * (int(kv_lora) + 64) * kv_dtype_bytes
        else:
            kv_bytes_per_token = n_full_eff * 2 * kv_heads * head_dim * kv_dtype_bytes
        state_bytes_per_seq = n_linear * 32 * 128 * 128 * 4.0   # 近似 Qwen3-Next 式 SSM 状态
        if _g(t, "linear_num_value_heads"):
            vh = int(_g(t, "linear_num_value_heads", default=32))
            vd = int(_g(t, "linear_value_head_dim", default=128))
            kd = int(_g(t, "linear_key_head_dim", default=128))
            ssm_dtype = 4.0 if "float32" in str(_g(t, "mamba_ssm_dtype") or "").lower() else 2.0
            state_bytes_per_seq = n_linear * vh * vd * kd * ssm_dtype
        elif _g(t, "linear_attn_config"):
            lac = _g(t, "linear_attn_config") or {}
            vh = int(_g(lac, "num_heads", default=64))
            vd = int(_g(lac, "head_dim", default=128))
            state_bytes_per_seq = n_linear * vh * vd * vd * kv_dtype_bytes
    elif kv_lora:
        rope = 64
        kv_bytes_per_token = layers * (int(kv_lora) + rope) * kv_dtype_bytes
        state_bytes_per_seq = 0.0
    else:
        # DeepSeek-V4.1 式 compress_ratios（0=全注意力不压缩，>0=KV 压缩比，
        # KV 条目数 = token/r）+ compress_rope_theta（压缩后位置重标定）：
        # 每 token KV = Σ_layer 2×kv_heads×head_dim/max(1,r) × kv_dtype
        cr_raw = _g(t, "compress_ratios") or []
        cr_l = []
        for x in cr_raw[:layers]:
            try:
                cr_l.append(max(0, int(x)))
            except (TypeError, ValueError):
                pass
        if len(cr_l) == layers and layers:
            kv_bytes_per_token = sum(2.0 * kv_heads * head_dim / max(1, r)
                                     for r in cr_l) * kv_dtype_bytes
        else:
            kv_bytes_per_token = layers * 2 * kv_heads * head_dim * kv_dtype_bytes
        state_bytes_per_seq = 0.0

    # ---- FLOPs（每 token）----
    # params_active = 每层激活 × 层数（每 token 全模型激活参数）
    flops_decode_tok = 2.0 * params_active
    flops_prefill_tok = 2.0 * params_active

    arch = _g(cfg, "architectures", default=[])
    arch = arch[0] if isinstance(arch, list) and arch else str(arch)
    q = _g(cfg, "quantization_config") or _g(t, "quantization_config") or {}
    quant_desc = str(_g(q, "quant_method") or _g(q, "method") or "") or None
    if _g(q, "bits"):
        quant_desc = "%s-w%d" % (quant_desc or "quant", int(_g(q, "bits")))

    return {
        "name": model_name or "unknown",
        "source": source or "unknown",
        "arch": arch,
        "dtype": dtype,
        "hidden_size": hidden,
        "num_layers": layers,
        "num_attention_heads": heads,
        "num_kv_heads": kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab,
        "moe": moe,
        "num_experts": experts,
        "experts_per_tok": experts_per_tok,
        "n_moe_layers": n_moe_layers,
        "n_dense_layers": n_dense_layers,
        "n_linear_layers": n_linear,
        "n_full_layers": n_full or layers,
        "index_topk": (int(_g(t, "index_topk")) if _g(t, "index_topk") else None),
        "index_n_heads": (int(_g(t, "index_n_heads")) if _g(t, "index_n_heads") else None),
        "index_head_dim": (int(_g(t, "index_head_dim")) if _g(t, "index_head_dim") else None),
        "index_kpool": (int(_g(t, "index_kpool")) if _g(t, "index_kpool") else None),
        "kv_lora_rank": int(kv_lora) if kv_lora else None,
        "index_topk": int(index_topk) if index_topk else None,
        "tie_word_embeddings": tie_emb,
        "mtp_layers": mtp_layers,
        "quant": quant_desc,
        "params_total": params_total,
        "params_active_per_layer": params_active,
        "params_active": params_active * layers,
        "weights_bytes": weights_bytes,
        "weights_gb": weights_bytes / 1e9,
        "kv_bytes_per_token": kv_bytes_per_token,
        "state_bytes_per_seq": state_bytes_per_seq,
        "flops_decode_tok": flops_decode_tok,
        "flops_prefill_tok": flops_prefill_tok,
        "attention_kind": ("hybrid_linear" if (moe and n_linear)
                           else ("mla" if kv_lora else ("moe" if moe else "mha_gqa"))),
    }


def model_signature(mp):
    """模型签名（校准匹配用）：arch 家族 × 参数规模档 × 量化类 × 注意力类。"""
    params = (mp.get("params_total") or 0) / 1e9
    if params >= 200:
        scale = "xxl"
    elif params >= 60:
        scale = "xl"
    elif params >= 25:
        scale = "l"
    elif params >= 8:
        scale = "m"
    else:
        scale = "s"
    arch = str(mp.get("arch") or "")
    arch_fam = "glm" if "glm" in arch.lower() else ("qwen" if "qwen" in arch.lower() else
                ("deepseek" if "deepseek" in arch.lower() else "other"))
    return "%s|%s|%s|%s" % (arch_fam, scale, mp.get("quant") or "none",
                            mp.get("attention_kind") or "mha_gqa")
