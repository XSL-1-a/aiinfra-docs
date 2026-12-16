# -*- coding: utf-8 -*-
"""确定性 vLLM v1 调度模拟（组织数据层，无内核成本）。

思路（用户提出）：vLLM 层到 models 的组织与调度是确定的——v1
scheduler 逐步决策：FCFS 等待队列、prefill chunk 受
max_num_batched_tokens 预算（decode token 优先占预算）、chunked
prefill、每运行序列每步产出 tok_per_step 个 token、max_num_seqs
并发上限、paged KV 前缀块共享 + 容量不足不接新序列。

本模块只产出**组织好的数据**——每步 batch 结构（decode 序列数、
prefill chunk 及其上下文位置）与每请求 prefill 完成步，不含任何
模型/内核成本：GPU 内核的优化与复杂不可知，由 predict 层按模型
结构（models 层）+ 工程因子经验化（舍弃对该优化过程的建模）。
"""

from collections import deque


def sim_schedule(n_reqs, u_eff_list, out_tokens, prefix_tokens, vp,
                 kv_bytes_per_token=0.0, kv_capacity=None, tok_per_step=1.0,
                 max_steps=200000):
    """逐步模拟 v1 调度 → 事件轨迹（纯调度量，无内核参数）。

    n_reqs: 请求数（一波同时到达，FCFS）
    u_eff_list: 每请求需 prefill 的 token（前缀命中后）
    out_tokens: 每请求输出 token 数
    prefix_tokens: 共享前缀 token（上下文位置基准，前缀块池内存一次）
    vp: {max_num_seqs, max_num_batched_tokens, chunked_prefill}
    kv_bytes_per_token: 每 token KV 字节（models 层注入，容量判断用；
                        k_kv 等内核因子不在此层）
    kv_capacity: KV 池容量字节（None=不约束）；不足 → 新序列等待（确定性）
    tok_per_step: 每运行序列每 decode 步产出 token（models/factor 层注入：
                  1+spec_gain，MTP 投机净增益）

    返回 {steps: [{n_decode, dec_tok, prefill_tok, chunks:[{size, ctx_prev}]}],
          done_step: [每请求 prefill 完成步索引],
          finish_step: [每请求最后一个输出 token 的步索引],
          n_prefill_steps, prefill_tok_total}
    """
    max_seqs = int((vp or {}).get("max_num_seqs") or 128)
    budget_max = int((vp or {}).get("max_num_batched_tokens") or 8192)
    chunked = bool((vp or {}).get("chunked_prefill", True))
    kv_tok = float(kv_bytes_per_token or 0.0)
    tps = float(tok_per_step or 1.0)

    waiting = deque({"i": i, "u_left": float(u)}
                    for i, u in enumerate(u_eff_list))
    running = []                          # 请求索引（decode 中）
    out_left = [float(out_tokens)] * n_reqs
    done_step = [None] * n_reqs
    finish_step = [None] * n_reqs
    steps = []
    step_idx = 0
    while (waiting or running) and step_idx < max_steps:
        n_decode = len(running)
        budget = budget_max - n_decode    # decode token 优先占预算
        chunks = []
        newly = []
        # ---- prefill chunk（FCFS；max_seqs 与 KV 容量约束）----
        while waiting and budget > 0 and len(running) + len(newly) < max_seqs:
            r = waiting[0]
            if kv_capacity and kv_tok:
                # 确定性 KV 足迹：共享前缀块存一次 + 每在途序列全长 KV
                ws = prefix_tokens * kv_tok + sum(
                    (u_eff_list[j] + out_tokens) * kv_tok
                    for j in running + newly + [r["i"]])
                if ws > kv_capacity:
                    break                 # 容量不足 → 新序列等待（不逐出在途）
            take = min(r["u_left"], budget) if chunked else (
                r["u_left"] if r["u_left"] <= budget else 0.0)
            if take <= 0:
                break
            chunks.append({"size": take,
                           "ctx_prev": prefix_tokens +
                                       (u_eff_list[r["i"]] - r["u_left"])})
            r["u_left"] -= take
            budget -= take
            if r["u_left"] <= 0:
                newly.append(r["i"])
                waiting.popleft()
        # ---- decode：每运行序列产出 tok_per_step 个 token ----
        dec_tok = 0.0
        still = []
        for i in running:
            prod = min(tps, out_left[i])
            dec_tok += prod
            out_left[i] -= prod
            if out_left[i] > 1e-9:
                still.append(i)
            else:
                finish_step[i] = step_idx
        # ---- prefill 完成：最后一个 chunk 的前向产出首 token ----
        for i in newly:
            done_step[i] = step_idx
            out_left[i] -= 1.0
            if out_left[i] > 1e-9:
                still.append(i)
            else:
                finish_step[i] = step_idx
        running = still
        steps.append({"n_decode": n_decode, "dec_tok": dec_tok,
                      "prefill_tok": sum(c["size"] for c in chunks),
                      "chunks": chunks})
        step_idx += 1
    return {"steps": steps, "done_step": done_step, "finish_step": finish_step,
            "n_prefill_steps": sum(1 for s in steps if s["prefill_tok"] > 0),
            "prefill_tok_total": sum(s["prefill_tok"] for s in steps)}
