# -*- coding: utf-8 -*-
"""模拟测试报告：文本渲染 + SVG 曲线（纯 Python，零依赖）。

文本：一键模拟运行的表格式摘要（各场景模拟指标 + 误差对比）。
SVG：TTFT / prefill / decode 速度 vs 并发曲线（模拟 vs 实测叠加，横轴=并发，
每个新增前缀档一对曲线；模拟=实线，实测=虚线圆点）。
"""
import os

METRICS = {
    "ttft": {"field": "ttft_avg_s", "label": "TTFT", "unit": "s", "fmt": 2},
    "prefill": {"field": "prefill_tps", "label": "prefill 速度", "unit": "tok/s", "fmt": 0},
    "decode": {"field": "decode_tps", "label": "decode 速度", "unit": "tok/s", "fmt": 1},
    "out": {"field": "out_tok_per_s", "label": "out 速度", "unit": "tok/s", "fmt": 1},
}
GROUP_COLORS = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#e11d48", "#0e7490"]
W, H = 780, 380
ML, MR, MT, MB = 78, 26, 52, 52


def _esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _fmt(v, nd=1):
    if v is None:
        return "-"
    v = float(v)
    if nd == 0:
        return "%.0f" % v
    if v >= 100:
        return "%.0f" % v
    if v >= 10:
        return "%.1f" % v
    return ("%.2f" % v) if nd >= 2 else ("%.1f" % v)


# ---------------- 文本报告 ----------------
def render_text(run_row):
    """模拟运行 row → 人读文本（表格 + 误差）。"""
    if run_row.get("status") == "error":
        return "模拟失败: %s" % run_row.get("error")
    mp = run_row.get("model") or {}
    hw = run_row.get("hardware") or {}
    vp = run_row.get("engine") or {}
    wl = run_row.get("workload") or {}
    fac = run_row.get("factors") or {}
    lines = []
    lines.append("=" * 78)
    lines.append("vLLM 模拟测试 %s（%s，状态 %s）" % (
        run_row.get("id"), run_row.get("collected_at"), run_row.get("status")))
    lines.append("=" * 78)
    lines.append("模型   : %s（%s）%s" % (mp.get("name"), mp.get("arch"),
                                          mp.get("quant") or "bf16"))
    lines.append("         参数≈%.1fB | 激活/token≈%.2fB | 权重≈%.1fGB | KV=%sB/tok" % (
        (mp.get("params_total") or 0) / 1e9,
        (mp.get("params_active_per_layer") or 0) / 1e9,
        mp.get("weights_gb") or 0, mp.get("kv_bytes_per_token")))
    lines.append("         来源: %s" % mp.get("source"))
    lines.append("硬件   : %d×%s（mem=%sGB）decode带宽≈%sGB/s（%s）" % (
        hw.get("gpu_count"), hw.get("gpu_name"), hw.get("gpu_mem_gb"),
        _fmt(hw.get("bw_decode_gbps")), hw.get("bw_source")))
    lines.append("         CPU: %s ×%s | 内存 %sGB | 来源: %s" % (
        hw.get("cpu_model"), hw.get("cpu_cores"), hw.get("mem_total_gb"),
        hw.get("source")))
    lines.append("版本   : vllm [%s] → %s（%s）scheduler=%s max_num_seqs=%s" % (
        vp.get("input"), vp.get("matched"),
        "dev/fork 构建" if vp.get("dev") else "已知版本",
        vp.get("scheduler"), vp.get("max_num_seqs")))
    lines.append("场景   : 共享前缀 %s × 新增前缀 %s × 并发 %s，输出=新增÷%s" % (
        wl.get("prefix"), wl.get("unique"), wl.get("conc"), wl.get("out_div")))
    lines.append("校准   : %s" % (fac.get("info") or "-"))
    lines.append("-" * 78)
    lines.append("%-22s %-5s %-7s %-9s %-9s %-9s %-8s" % (
        "场景", "并发", "out", "TTFT(s)", "prefill", "decode", "缓存态"))
    lines.append("%-22s %-5s %-7s %-9s %-9s %-9s %-8s" % (
        "-" * 22, "-" * 5, "-" * 7, "-" * 9, "-" * 9, "-" * 9, "-" * 8))
    for sc in run_row.get("summary") or []:
        lines.append("%-22s %-5s %-7s %-9s %-9s %-9s %-8s" % (
            sc.get("case_key"), sc.get("conc"),
            _fmt(sc.get("out_tok_per_s")), _fmt(sc.get("ttft_avg_s"), 2),
            _fmt(sc.get("prefill_tps"), 0), _fmt(sc.get("decode_tps")),
            sc.get("cache_state") or "-"))
    errs = [sc.get("errors") for sc in (run_row.get("summary") or []) if sc.get("errors")]
    if errs:
        lines.append("-" * 78)
        lines.append("模拟 vs 实测误差（%%，同场景实测数据）：")
        lines.append("%-22s %-9s %-9s %-9s %-9s" % (
            "场景", "out", "TTFT", "prefill", "decode"))
        for sc in (run_row.get("summary") or []):
            e = sc.get("errors")
            if not e:
                continue
            lines.append("%-22s %-9s %-9s %-9s %-9s" % (
                sc.get("case_key"), _pct(e.get("out_tok_per_s")),
                _pct(e.get("ttft_avg_s")), _pct(e.get("prefill_tps")),
                _pct(e.get("decode_tps"))))
    lines.append("=" * 78)
    return "\n".join(lines)


def _pct(v):
    if v is None:
        return "-"
    return "%+.1f%%" % float(v)


# ---------------- SVG 曲线 ----------------
def _nice_max(v):
    if v <= 0:
        return 1.0
    mag = 10 ** (len(str(int(v))) - 1) if v >= 1 else 0.1
    for m in (1, 2, 2.5, 5, 10):
        if v <= m * mag:
            return m * mag
    return 10 * mag


def chart_svg(sim_summary, measured_cases=None, metric="decode", width=W, height=H):
    """模拟 vs 实测曲线（SVG）。metric ∈ ttft/prefill/decode/out。

    sim_summary: 模拟场景列表（含 conc/unique_tokens/指标字段）
    measured_cases: {case_key: {metrics}}（实测叠加，虚线）
    """
    m = METRICS.get(metric) or METRICS["decode"]
    field = m["field"]
    groups = {}
    for sc in sim_summary or []:
        u = sc.get("unique_tokens")
        if u is None or sc.get("conc") is None:
            continue
        groups.setdefault(int(u), []).append(sc)
    if not groups:
        return "<svg xmlns='http://www.w3.org/2000/svg'></svg>"
    measured_cases = measured_cases or {}

    # 值域（含实测）
    vals = []
    for sc in sim_summary or []:
        v = sc.get(field)
        if v is not None:
            vals.append(float(v))
    for u, scs in groups.items():
        for sc in scs:
            key = sc.get("case_key") or "p%d_u%d_c%d" % (sc.get("prefix_tokens"),
                                                         u, sc.get("conc"))
            mm = measured_cases.get(key) or {}
            for f in (field, _measured_field(metric)):
                v = mm.get(f)
                if v is not None:
                    vals.append(float(v) * (0.001 if metric == "ttft" and f == "ttft_avg" else 1.0))
    vmax = _nice_max(max(vals) if vals else 1.0)
    concs = sorted({int(sc.get("conc")) for sc in sim_summary or []})
    cmin, cmax = min(concs or [1]), max(concs or [1])
    if cmax == cmin:
        cmax = cmin + 1

    def X(c):
        return ML + (c - cmin) / float(cmax - cmin) * (width - ML - MR)

    def Y(v):
        return height - MB - (float(v) / vmax) * (height - MT - MB)

    out = ["<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 %d %d' "
           "font-family='system-ui,sans-serif'>" % (width, height)]
    out.append("<rect width='%d' height='%d' fill='white'/>" % (width, height))
    # 网格 + 轴
    for i in range(5):
        v = vmax * i / 4.0
        y = Y(v)
        out.append("<line x1='%d' y1='%.1f' x2='%d' y2='%.1f' stroke='#e5e7eb'/>" % (
            ML, y, width - MR, y))
        out.append("<text x='%d' y='%.1f' font-size='11' fill='#6b7280' "
                   "text-anchor='end'>%s</text>" % (ML - 6, y + 4, _fmt(v, 0 if v >= 10 else 1)))
    for c in concs:
        x = X(c)
        out.append("<line x1='%.1f' y1='%d' x2='%.1f' y2='%d' stroke='#f3f4f6'/>" % (
            x, MT, x, height - MB))
        out.append("<text x='%.1f' y='%d' font-size='11' fill='#6b7280' "
                   "text-anchor='middle'>%d</text>" % (x, height - MB + 16, c))
    out.append("<text x='%d' y='%d' font-size='12' fill='#374151' text-anchor='middle'>%s</text>" % (
        (ML + width - MR) // 2, height - 8, "并发"))
    out.append("<text transform='translate(20 %d) rotate(-90)' text-anchor='middle' "
               "font-size='12' fill='#374151'>%s (%s)</text>" % (
        (MT + height - MB) // 2, _esc(m["label"]), m["unit"]))
    # 曲线（按新增前缀分组）
    for gi, (u, scs) in enumerate(sorted(groups.items())):
        color = GROUP_COLORS[gi % len(GROUP_COLORS)]
        scs = sorted(scs, key=lambda s: int(s.get("conc") or 0))
        # 模拟（实线）
        pts = []
        for sc in scs:
            v = sc.get(field)
            if v is not None:
                pts.append((X(int(sc["conc"])), Y(v), int(sc["conc"]), float(v)))
        if pts:
            path = " ".join("%s%.1f,%.1f" % ("M" if i == 0 else "L", x, y)
                            for i, (x, y, _c, _v) in enumerate(pts))
            out.append("<path d='%s' fill='none' stroke='%s' stroke-width='2.2'/>" % (
                path, color))
            for x, y, c, v in pts:
                out.append(_pt_svg(x, y, color, c, u, "模拟", v, m["unit"],
                                   m["fmt"], filled=True))
        # 实测（虚线圆点）
        mpts = []
        for sc in scs:
            key = sc.get("case_key") or "p%d_u%d_c%d" % (sc.get("prefix_tokens"),
                                                         u, sc.get("conc"))
            mm = measured_cases.get(key) or {}
            v = mm.get(_measured_field(metric))
            if v is not None:
                vv = float(v) * (0.001 if metric == "ttft" else 1.0)
                mpts.append((X(int(sc["conc"])), Y(vv), int(sc["conc"]), vv))
        if mpts:
            path = " ".join("%s%.1f,%.1f" % ("M" if i == 0 else "L", x, y)
                            for i, (x, y, _c, _v) in enumerate(mpts))
            out.append("<path d='%s' fill='none' stroke='%s' stroke-width='1.6' "
                       "stroke-dasharray='5,4' opacity='0.75'/>" % (path, color))
            for x, y, c, vv in mpts:
                out.append(_pt_svg(x, y, color, c, u, "实测", vv, m["unit"],
                                   m["fmt"], filled=False))
        # 图例
        ly = MT - 8
        lx = ML + gi * 210
        out.append("<line x1='%d' y1='%d' x2='%d' y2='%d' stroke='%s' stroke-width='2.2'/>" % (
            lx, ly, lx + 26, ly, color))
        out.append("<text x='%d' y='%d' font-size='11' fill='#374151'>%s（实线=模拟，虚线=实测）</text>" % (
            lx + 32, ly + 4, _esc("新增 %d tok" % u)))
    out.append("</svg>")
    return "".join(out)


def _measured_field(metric):
    """实测字段名（metrics 口径）：ttft→ttft_avg(ms)，其余同名。"""
    return {"ttft": "ttft_avg", "prefill": "prefill_tps",
            "decode": "decode_tps", "out": "out_tok_per_s"}.get(metric, metric)


def _pt_svg(x, y, color, conc, uniq, stat, value, unit, fmt_nd, filled=True):
    """数据点：g.pt 透明大热区 + 可见圆点 + <title>；data-* 供前端悬停详情
    定位场景（与 benchmark/charts.py 的 g.pt 结构一致）。"""
    dot_fill = color if filled else "white"
    dot_stroke = "" if filled else " stroke='%s' stroke-width='1.6'" % color
    return ("<g class='pt' data-conc='%d' data-unique='%d' data-stat='%s' "
            "data-value='%.4g' data-unit='%s'>"
            "<circle class='pt-hit' cx='%.1f' cy='%.1f' r='11' fill='rgba(0,0,0,0)'/>"
            "<circle class='pt-dot' cx='%.1f' cy='%.1f' r='3.4' fill='%s'%s>"
            "<title>并发=%d 新增=%d %s=%s %s</title></circle></g>"
            % (conc, uniq, _esc(stat), value, _esc(unit), x, y, x, y,
               dot_fill, dot_stroke, conc, uniq, _esc(stat),
               _fmt(value, fmt_nd), _esc(unit)))


def save_charts(run_row, out_dir, measured_cases=None):
    """三类曲线 SVG 落盘（data/sim/<run_id>/）。返回 {metric: path}。"""
    os.makedirs(out_dir, exist_ok=True)
    out = {}
    for metric in ("ttft", "prefill", "decode"):
        svg = chart_svg(run_row.get("summary") or [], measured_cases, metric=metric)
        path = os.path.join(out_dir, "%s.svg" % metric)
        with open(path, "w", encoding="utf-8") as f:
            f.write(svg)
        out[metric] = path
    return out
