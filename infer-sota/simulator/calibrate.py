# -*- coding: utf-8 -*-
"""校准：实测 bench 场景 → 按目标拟合修正因子（最小二乘，Nelder-Mead 多重启）。

思路：性能模型（predict.py）给出物理结构（decode 显存带宽瓶颈 + 逐序列 KV /
prefill 计算瓶颈 + 位置排队 / 连续 batching / 注意力二次项），各目标的内核效率、
MTP 接受率、KV 足迹、调度开销等非理想性由一组**可解释因子**吸收。因子按目标
（硬件签名|模型签名|版本簇）拟合，拟合目标是实测 bench 场景的相对误差
（out/TTFT/decode；prefill 为调和均值口径不进损失）。

  - 校准样本：DB bench_runs/bench_cases 中该主机(+模型) status=ok 的场景；
    前缀用实测值（used_server_mean − unique，历史 run 语料未校准 ≈159k）；
    缓存状态按实测命中率分类（hit<0.9 → cold，else warm），校准时实测 hit
    直接覆盖（hit_override）；案例按 started_at 排序，first_case = 时序首个。
  - 拟合：Nelder-Mead 多重启（纯 Python，无 scipy 依赖），损失 = 各指标
    min(|误差%|, 40) 的均值（截断防离群点主导）。
  - 因子边界：物理合理范围（f_bw 0.2~2、k_kv 0.1~3、spec_gain -0.2~2 …）。
  - 迁移：新目标无校准时，找硬件签名最近/模型签名最近的已校准目标，
    用其因子 + 新目标自身探针/规格数据（带宽/算力直接缩放）——同 GPU 家族内
    内核效率因子可迁移，迁移在报告中如实标注。
"""
import json
import time

from . import predict

# 拟合因子与边界（物理合理范围；k_kv 实测 ≈0.45，t_pf_tok 实测 ≈0.065ms）
FIT_SPEC = [
    ("f_bw",     0.2, 2.0),
    ("f_comp",   0.1, 1.5),
    ("spec_gain", -0.2, 2.0),
    ("t_sched",  0.0002, 0.02),
    ("k_kv",     0.1, 3.0),
    ("k_ws",     0.5, 2.0),
    ("t_pf_tok", 0.00001, 0.002),
    ("pf_cold_mult", 1.0, 6.0),
    ("pf_first_mult", 1.0, 3.0),
    ("kv_thrash_mult", 1.0, 4.0),
    ("f_stag",   0.3, 1.5),
]
LOSS_CAP = 40.0      # 单指标误差贡献截断（%），防离群点主导


# ---------------- 迁移因子分类 ----------------
# 跨模型簇迁移的口径：因子按"绑定的东西"分拣。
#   硬件因子（f_bw/t_sched）：只与 GPU 型号/引擎绑定，同硬件可跨模型搬。
#   模型/内核因子：与模型 KV 结构、内核实现、调度行为绑定——GLM 稀疏索引
#   把 k_kv 拟合到上界 3.0，而 qwen 标准 paged KV 实测 ≈0.45，跨模型搬
#   会把 decode 高估 ~6 倍（实测 gpu8 案例 12.8 vs 64.4 tok/s）。
HW_TRANSFER_FACTORS = ("f_bw", "t_sched")
MODEL_TRANSFER_FACTORS = ("f_comp", "k_kv", "k_ws", "t_pf_tok", "spec_gain",
                          "pf_cold_mult", "pf_first_mult", "kv_thrash_mult",
                          "f_stag", "hit_warm", "hit_cold")


# ---------------- 校准样本 ----------------
def load_measured_scenes(store, alias, model_name=None, limit=24, log=print,
                         steady_state=True):
    """DB 读某主机(+模型)实测 bench 场景 → 校准样本列表。

    每个样本: {case_key, conc, prefix, unique, out, num, hit, cache_state,
               measured: {out_tok_per_s, ttft_avg(ms), prefill_tps, decode_tps}}
    """
    try:
        runs = store.list_bench_runs(alias=alias, limit=limit)
    except Exception:
        runs = []
    if steady_state and runs:
        # 每目标首个 run（id 最小）为引擎冷启动/预热态，非稳态，排除
        #（首 run c8 out 371 vs 稳态 500-600，行为系统性不同）
        first_id = min(r["id"] for r in runs)
        runs = [r for r in runs if r["id"] != first_id]
    samples = []
    for run in runs:
        if (run.get("status") or "") not in ("ok", "partial"):
            continue
        eng = {}
        try:
            eng = json.loads(run.get("engine") or "{}")
        except Exception:
            pass
        served = eng.get("model_served")
        if model_name and served and model_name not in str(served):
            continue
        cases = store.get_bench_run(run["id"], with_cases=True).get("cases") or []
        # 按时序排序（started_at 升序；DB 内为 case_key 字母序，c8 排最后）
        if any(c.get("started_at") for c in cases):
            cases = sorted(cases, key=lambda c: c.get("started_at") or "")
        first_run_case = True
        for c in cases:
            sc = c.get("scenario") or {}
            m = c.get("metrics") or {}
            if not sc.get("conc"):
                continue
            conc = int(sc["conc"])
            uniq = float(sc.get("unique_tokens") or 0)
            prefix_nominal = float(sc.get("prefix_tokens") or 0)
            # 实测前缀：本案例 used_server_mean − unique（used_mean 为完整
            # prompt；历史 run 语料未校准，实际前缀 ≈157k ≠ 名义 131072）
            prefix = prefix_nominal
            used_mean = (m.get("corpus") or {}).get("used_server_mean")
            if used_mean:
                actual = float(used_mean) - uniq
                if actual > 0:
                    prefix = actual
            hit = m.get("cache_hit_rate")
            try:
                hit = float(hit) if hit is not None else None
            except (TypeError, ValueError):
                hit = None
            ttft = (m.get("ttft_ms") or {}).get("avg")
            prefill = (m.get("prefill_tps") or {}).get("avg")
            decode = (m.get("decode_tps") or {}).get("avg")
            out_tps = m.get("output_tok_per_s")
            # prefill 为调和均值口径（TTFT 离散时失真，如 c32=391），不进损失
            prefill_ok = prefill is not None and prefill >= 10
            samples.append({
                "run_id": run["id"],
                "case_key": c.get("case_key"),
                "conc": conc,
                "prefix": prefix,
                "prefix_nominal": prefix_nominal,
                "unique": uniq,
                "out": float(sc.get("out_tokens") or 0),
                "num": int(sc.get("num") or conc),
                "hit": hit,
                "cache_state": "cold" if (hit is not None and hit < 0.9) else "warm",
                "first_case": first_run_case,
                "measured": {
                    "out_tok_per_s": out_tps,
                    "ttft_avg": ttft,
                    "prefill_tps": prefill if prefill_ok else None,
                    "decode_tps": decode,
                },
            })
            first_run_case = False
    if log:
        log("校准样本: %d 个场景（%d 个 run）" % (len(samples), len({s['run_id'] for s in samples})))
    return samples


# ---------------- 损失与拟合 ----------------
def _loss(mp, hw, version_profile, samples, factors):
    """损失 = 各指标 min(|误差%|, CAP) 的均值（越低越好）。"""
    total, n = 0.0, 0
    for s in samples:
        case = {"conc": s["conc"], "prefix_tokens": s["prefix"],
                "unique_tokens": s["unique"], "out_tokens": s["out"],
                "num": s["num"], "case_key": s["case_key"]}
        sim = predict.predict_case(mp, hw, version_profile, case, factors,
                                   cache_state=s["cache_state"],
                                   hit_override=s.get("hit"),
                                   first_case=bool(s.get("first_case")))
        m = s["measured"]
        pairs = [
            (sim.get("out_tok_per_s"), m.get("out_tok_per_s")),
            (sim.get("ttft_avg_s"), (float(m["ttft_avg"]) / 1000.0) if m.get("ttft_avg") else None),
            (sim.get("decode_tps"), m.get("decode_tps")),
        ]
        # prefill 指标不进损失：调和均值口径（TTFT 离散时 avg(U/ttft_i) ≪
        # U/ttft_avg），与模型算术口径不可比，且信息上由 TTFT 覆盖
        for sim_v, real_v in pairs:
            if sim_v is None or real_v in (None, 0):
                continue
            real_v = float(real_v)
            if abs(real_v) < 1e-9:
                continue
            pct = abs((sim_v - real_v) / real_v * 100.0)
            total += min(pct, LOSS_CAP)
            n += 1
    return total / n if n else 1e9


def _nelder_mead(fn, x0, bounds, max_iter=400, step=0.25):
    """Nelder-Mead（纯 Python）：带边界投影，返回 (x_best, f_best)。"""
    n = len(x0)

    def project(x):
        return [min(max(xi, lo), hi) for xi, (lo, hi) in zip(x, bounds)]

    pts = [project(list(x0))]
    for i in range(n):
        x = list(x0)
        lo, hi = bounds[i]
        span = (hi - lo) * step
        x[i] = min(max(x[i] + (span if x[i] + span <= hi else -span), lo), hi)
        pts.append(project(x))
    vals = [fn(p) for p in pts]
    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < 1e-6:
            break
        # 质心（不含最差点）
        cen = [sum(p[i] for p in pts[:-1]) / n for i in range(n)]
        xr = project([cen[i] + 1.0 * (cen[i] - pts[-1][i]) for i in range(n)])
        fr = fn(xr)
        if fr < vals[0]:
            xe = project([cen[i] + 2.0 * (cen[i] - pts[-1][i]) for i in range(n)])
            fe = fn(xe)
            if fe < fr:
                pts[-1], vals[-1] = xe, fe
            else:
                pts[-1], vals[-1] = xr, fr
            continue
        if fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
            continue
        xc = project([cen[i] + 0.5 * (cen[i] - pts[-1][i]) for i in range(n)])
        fc = fn(xc)
        if fc < vals[-1]:
            pts[-1], vals[-1] = xc, fc
            continue
        # 收缩
        for i in range(1, n + 1):
            xs = project([pts[0][j] + 0.5 * (pts[i][j] - pts[0][j]) for j in range(n)])
            pts[i], vals[i] = xs, fn(xs)
    order = sorted(range(n + 1), key=lambda i: vals[i])
    return pts[order[0]], vals[order[0]]


def fit_factors(mp, hw, version_profile, samples, restarts=5, log=print,
                fixed_factors=None):
    """最小二乘拟合校准因子（Nelder-Mead 多重启）。返回 (factors, fit_error)。

    fixed_factors：随因子落库但不参与拟合的实测表（pf_table/dstep_table），
    在损失中保持常量，使 spec_gain/f_stag 等因子在查表生效下拟合。
    """
    if not samples:
        return dict(predict.DEFAULT_FACTORS), None
    bounds = [(lo, hi) for _, lo, hi in FIT_SPEC]
    names = [n for n, _, _ in FIT_SPEC]
    base = [predict.DEFAULT_FACTORS[n] for n in names]

    def fn(x):
        f = dict(predict.DEFAULT_FACTORS)
        if fixed_factors:
            f.update(fixed_factors)
        f.update(dict(zip(names, x)))
        return _loss(mp, hw, version_profile, samples, f)

    best_x, best_f = None, None
    for r in range(restarts):
        if r == 0:
            x0 = list(base)
        else:
            # 扰动重启：在边界内随机偏移（确定性伪随机，避免依赖 random 全局态）
            x0 = []
            for i, (n, lo, hi) in enumerate(FIT_SPEC):
                span = (hi - lo)
                x0.append(min(max(base[i] + span * (((r * 37 + i * 11) % 100) / 100.0 - 0.4),
                                    lo), hi))
        x, fval = _nelder_mead(fn, x0, bounds)
        if log:
            log("  拟合 restart %d: loss=%.2f%%" % (r, fval))
        if best_f is None or fval < best_f:
            best_x, best_f = x, fval
    factors = dict(predict.DEFAULT_FACTORS)
    if fixed_factors:
        factors.update(fixed_factors)
    factors.update(dict(zip(names, best_x)))
    if log:
        log("校准完成: loss=%.2f%%（各指标平均相对误差）" % best_f)
        log("  因子: %s" % {n: round(factors[n], 4) for n in names})
    return factors, round(best_f, 2)


# ---------------- 每语料族×并发 t_pf_eff 查表 ----------------
def build_pf_table(samples, log=print):
    """校准样本 → 每语料族×并发 t_pf_eff 查表（校准数据，随因子落库）。

    t_pf_eff_case = ttft_avg_s / ((C+1)/2 × u_eff)，u_eff 与模型公式一致
    （(1-hit)×prefix_calib + unique_nominal）。单波场景（num==conc），
    按语料族（unique_nominal）分组取中位数 → {"<unique>": {conc: t_pf_eff}}。

    依据：逐请求轨迹分析显示每请求 prefill 时间（t_pf_eff×ueff）跨 run/语料
    稳定，而 t_pf_eff 随并发（batching 效率 c8→c32 降、decode 竞争 c64+ 升）
    和语料族变化（u2048 ≈89µs vs u4608 ≈52µs @c16），恒定 t_pf_tok 无法
    拟合 c16~c128 TTFT（+26~73%）。查表为低成本版 LLMServingSim 思路：
    用 bench 逐案实测代替 kernel 级采集，一次压测出全表。
    """
    by_fam = {}
    for s in samples:
        m = s.get("measured") or {}
        ttft = m.get("ttft_avg")
        if not ttft or not s.get("hit"):
            continue
        conc = s["conc"]
        if s.get("num") and int(s["num"]) != conc:
            continue  # 多波场景（num=2×conc）排队结构不同，排除
        ueff = (1.0 - float(s["hit"])) * s["prefix"] + s["unique"]
        if ueff <= 0:
            continue
        t_pf = (float(ttft) / 1000.0) / ((conc + 1) / 2.0 * ueff)
        fam = str(int(s["unique"]))
        by_fam.setdefault(fam, {}).setdefault(conc, []).append(t_pf)
    table = {}
    for fam, per_conc in by_fam.items():
        entry = {}
        for conc, vals in sorted(per_conc.items()):
            vals.sort()
            entry[conc] = round(vals[len(vals) // 2], 8)
        table[fam] = entry
        if log:
            log("  pf_table[u%s]: %s" % (fam, {c: "%.1fus" % (v * 1e6)
                                               for c, v in sorted(entry.items())}))
    return table


def build_dstep_table(store, samples, log=print):
    """逐请求轨迹 → 每语料族×并发 decode 有效步长查表（校准数据随因子落库）。

    每请求 avg step time = sum(itls_ms)/len(itls_ms)（ITL 数组=每步输出批），
    取案内中位数 → 按语料族×并发取中位数 → {"<unique>": {conc: t_step_eff}}。

    依据：c64~c128 decode 大 ITL（pause >3× 中位）占 76~80% 总 ITL 时间，
    每请求 ~29-37 次 ~1.05s 暂停 = prefill 步 interleaved 进 decode
    （chunked prefill 16384 tok × ~75µs ≈ 1.05s）。decode 有效步长 =
    decode/prefill 步加权平均，物理 t_step（纯 decode 步）在 c64+ 低估
    decode span、高估 decode_tps。
    """
    import os as _os
    bench_dir = _os.path.join(_os.path.dirname(store.db_path), "bench")
    by_fam = {}
    seen = set()
    for s in samples:
        ck = s.get("case_key")
        rid = s.get("run_id")
        if not ck or not rid or (rid, ck) in seen:
            continue
        path = _os.path.join(bench_dir, rid, ck + ".jsonl")
        if not _os.path.exists(path):
            continue
        seen.add((rid, ck))
        conc = s["conc"]
        if s.get("num") and int(s["num"]) != conc:
            continue
        step_times = []
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    it = r.get("itls_ms") or []
                    it = [x for x in it if x > 1.0]
                    if len(it) >= 8:
                        step_times.append(sum(it) / len(it))
        except OSError:
            continue
        if len(step_times) < 2:
            continue
        step_times.sort()
        t_eff = step_times[len(step_times) // 2] / 1000.0   # ms → s
        fam = str(int(s["unique"]))
        by_fam.setdefault(fam, {}).setdefault(conc, []).append(t_eff)
    table = {}
    for fam, per_conc in by_fam.items():
        entry = {}
        for conc, vals in sorted(per_conc.items()):
            vals.sort()
            entry[conc] = round(vals[len(vals) // 2], 6)
        table[fam] = entry
        if log:
            log("  dstep_table[u%s]: %s" % (fam, {c: "%.1fms" % (v * 1000)
                                                  for c, v in sorted(entry.items())}))
    return table


# ---------------- 校准存取与迁移 ----------------
def calibration_key(hw_sig, model_sig, version_cluster):
    return "%s|%s|%s" % (hw_sig, model_sig, version_cluster)


def version_cluster_of(version_profile):
    """版本档案 → 校准版本簇（v0 / v1 / dev）。"""
    vp = version_profile or {}
    if vp.get("dev"):
        return "dev"
    return "v1" if vp.get("scheduler") == "v1" else "v0"


def save_calibration(store, key, factors, fit_error, samples, alias, model_name, log=print):
    """校准因子落库（sim_calibrations 表，同 key 覆盖更新）。"""
    store.save_sim_calibration({
        "id": "SC%s" % time.strftime("%Y%m%d%H%M%S"),
        "target_key": key,
        "alias": alias,
        "model_name": model_name,
        "factors": factors,
        "fit_error": fit_error,
        "n_scenes": len(samples),
        "source_runs": sorted({s["run_id"] for s in samples}),
        "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    if log:
        log("校准已落库: %s" % key)


def get_calibration(store, key):
    """取已校准因子（无则 None）。"""
    row = store.get_sim_calibration(key)
    if not row:
        return None
    try:
        factors = row.get("factors")
        if isinstance(factors, str):
            factors = json.loads(factors)
        return {"factors": factors, "fit_error": row.get("fit_error"),
                "n_scenes": row.get("n_scenes"), "source_runs": row.get("source_runs"),
                "alias": row.get("alias"), "model_name": row.get("model_name"),
                "calibrated_at": row.get("calibrated_at")}
    except Exception:
        return None


def list_calibrations(store, limit=50):
    return store.list_sim_calibrations(limit=limit)


def find_transfer_source(store, hw_sig, model_sig, version_cluster, log=print):
    """找迁移源：同硬件签名优先 → 同模型签名 → 最近任一已校准目标。

    返回 (key, calibration, transfer_note, match) 或 (None, None, None, None)。
    match: "hw"=同硬件（模型不同）/"model"=同模型（硬件不同）/"any"=都不同，
    决定迁移时保留哪类因子（HW/MODEL_TRANSFER_FACTORS）。
    """
    cals = list_calibrations(store, limit=200)
    if not cals:
        return None, None, None, None
    # 1. 同硬件签名（GPU 家族内因子可迁移；模型相关因子不可跨模型簇）
    same_hw = [c for c in cals if str(c.get("target_key") or "").startswith(hw_sig + "|")]
    if same_hw:
        c = same_hw[0]
        return c.get("target_key"), _cal_from_row(c), \
            "迁移自同硬件签名目标 %s（仅同 GPU 家族硬件因子可迁移，模型相关因子回退默认）" % c.get("target_key"), "hw"
    # 2. 同模型签名
    same_model = [c for c in cals if ("|%s|" % model_sig) in str(c.get("target_key") or "")]
    if same_model:
        c = same_model[0]
        return c.get("target_key"), _cal_from_row(c), \
            "迁移自同模型签名目标 %s（同模型家族调度/缓存因子可迁移，硬件因子回退默认）" % c.get("target_key"), "model"
    # 3. 最近任一
    c = cals[0]
    return c.get("target_key"), _cal_from_row(c), \
        "迁移自最近校准目标 %s（无同硬件/同模型目标，全部因子回退默认，误差可能放大）" % c.get("target_key"), "any"


def _cal_from_row(row):
    try:
        factors = row.get("factors")
        if isinstance(factors, str):
            factors = json.loads(factors)
        return {"factors": factors, "fit_error": row.get("fit_error"),
                "n_scenes": row.get("n_scenes")}
    except Exception:
        return None
