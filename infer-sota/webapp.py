# -*- coding: utf-8 -*-
"""infer-sota GPU 采集器 —— 本地 Web 控制台

启动: python webapp.py [--port 5000]  或在 cli 交互里输入 web
访问: http://127.0.0.1:5000 （仅监听本机回环地址）
"""
import argparse
import os
import re
import shutil
import sys
import threading
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

try:
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not sys.stderr.isatty():
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from flask import Flask, jsonify, render_template, request, Response  # noqa: E402

from collector.service import CollectorService  # noqa: E402
from simulator.service import SimulatorService  # noqa: E402

app = Flask("infer_sota_web",
            template_folder=os.path.join(BASE_DIR, "templates"),
            static_folder=None)
svc = CollectorService()
svc.sync_from_config()   # 启动即从 config/ssh_config 自动补齐注册
sim_svc = SimulatorService(collector_service=svc)
SIM_JOBS = {}            # sid/任务名 → {alias, status, log, error, started_at}


@app.context_processor
def inject_meta():
    return {"db_path": svc.db_path}


@app.route("/")
def index():
    return render_template("index.html")


# ---------------- servers ----------------
@app.get("/api/config/aliases")
def api_aliases():
    return jsonify({"ok": True, "aliases": svc.config_aliases()})


@app.get("/api/servers")
def api_servers():
    return jsonify({"ok": True, "servers": svc.store.list_servers()})


@app.post("/api/register")
def api_register():
    data = request.get_json(silent=True) or {}
    alias = (data.get("alias") or "").strip()
    password = data.get("password") or None
    if not alias:
        return jsonify({"ok": False, "error": "缺少 alias"})
    try:
        server = svc.register(alias, password=password)
        return jsonify({"ok": True, "server": server})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


@app.post("/api/register-local")
def api_register_local():
    try:
        server = svc.register_local()
        return jsonify({"ok": True, "server": server})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


@app.post("/api/servers/delete")
def api_server_delete():
    data = request.get_json(silent=True) or {}
    alias = (data.get("alias") or "").strip()
    ok = svc.delete_server(alias)
    return jsonify({"ok": ok, "error": None if ok else "未注册: %s" % alias})


# ---------------- collect ----------------
@app.post("/api/collect")
def api_collect():
    data = request.get_json(silent=True) or {}
    alias = (data.get("alias") or "").strip()
    with_probe = bool(data.get("probe", True))   # 探针默认开启
    password = data.get("password") or None
    if not alias:
        return jsonify({"ok": False, "error": "缺少 alias"})
    try:
        coll = svc.collect(alias, with_probe=with_probe, password=password)
        return jsonify({"ok": True, "collection_id": coll["id"], "status": coll["status"],
                        "summary": coll["summary"], "text": svc.render_text(coll)})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


# ---------------- stats ----------------
@app.get("/api/stats")
def api_stats():
    return jsonify({"ok": True, **svc.store.stats()})


# ---------------- collections ----------------
@app.get("/api/collections")
def api_collections():
    alias = request.args.get("alias") or None
    limit = request.args.get("limit", default=50, type=int)
    return jsonify({"ok": True, "collections": svc.store.list_collections(alias=alias, limit=limit)})


@app.get("/api/collections/<cid>")
def api_collection(cid):
    coll = svc.store.get_collection(cid)
    if coll is None:
        return jsonify({"ok": False, "error": "采集记录不存在: %s" % cid}), 404
    return jsonify({"ok": True, "collection": coll, "text": svc.render_text(coll)})


@app.post("/api/collections/<cid>/delete")
def api_collection_delete(cid):
    ok = svc.store.delete_collection(cid)
    return jsonify({"ok": ok, "error": None if ok else "记录不存在: %s" % cid})


# ---------------- bench ----------------
BENCH_JOBS = {}          # rid -> {"alias","status","log":[],"error","started_at"}
_SAFE_ID = re.compile(r"^[A-Za-z0-9_\-]+$")


def _job_view(j):
    return {"rid": None, "alias": j["alias"], "status": j["status"],
            "error": j.get("error"), "started_at": j.get("started_at"),
            "log_tail": j["log"][-14:], "n_lines": len(j["log"])}


def _int_list(s):
    return [int(x) for x in str(s or "").split(",") if x.strip()]


@app.get("/api/bench")
def api_bench_list():
    alias = request.args.get("alias") or None
    limit = request.args.get("limit", default=30, type=int)
    runs = svc.store.list_bench_runs(alias=alias, limit=limit)
    return jsonify({"ok": True, "runs": runs,
                    "jobs": {rid: _job_view(j) for rid, j in BENCH_JOBS.items()}})


@app.get("/api/bench/<rid>")
def api_bench_detail(rid):
    run = svc.store.get_bench_run(rid, with_cases=True)
    if run is None:
        return jsonify({"ok": False, "error": "压测记录不存在: %s" % rid}), 404
    return jsonify({"ok": True, "run": run})


@app.get("/api/bench/<rid>/chart/<metric>")
def api_bench_chart(rid, metric):
    """曲线图 SVG：metric ∈ ttft / prefill / decode（横轴=并发，平均+p95）。"""
    from benchmark import charts
    if metric not in charts.METRICS:
        return jsonify({"ok": False, "error": "未知指标（ttft/prefill/decode）"}), 400
    run = svc.store.get_bench_run(rid, with_cases=True)
    if run is None:
        return jsonify({"ok": False, "error": "压测记录不存在: %s" % rid}), 404
    meta = charts.METRICS[metric]
    title = "%s · %s（%s）— 横轴：并发 N" % (run.get("alias"), meta["label"], meta["unit"])
    svg = charts.render_svg(charts.chart_records(run.get("cases") or []),
                            metric, title=title)
    return Response(svg, mimetype="image/svg+xml")


@app.get("/api/bench/<rid>/trace/<case_key>")
def api_bench_trace(rid, case_key):
    if not (_SAFE_ID.match(rid or "") and _SAFE_ID.match(case_key or "")):
        return jsonify({"ok": False, "error": "非法 ID"}), 400
    path = os.path.join(os.path.dirname(svc.db_path), "bench", rid,
                        case_key + ".jsonl")
    if not os.path.isfile(path):
        return jsonify({"ok": False, "error": "轨迹文件不存在（该场景未留轨迹）"}), 404
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    head = [l.rstrip("\n") for l in lines[:300]]
    return jsonify({"ok": True, "case_key": case_key, "total": len(lines),
                    "truncated": len(lines) > len(head), "lines": head})


@app.post("/api/bench/<rid>/delete")
def api_bench_delete(rid):
    ok = svc.store.delete_bench_run(rid)
    shutil.rmtree(os.path.join(os.path.dirname(svc.db_path), "bench", rid),
                  ignore_errors=True)
    BENCH_JOBS.pop(rid, None)
    return jsonify({"ok": ok, "error": None if ok else "记录不存在: %s" % rid})


@app.post("/api/bench/run")
def api_bench_run():
    from benchmark import runner as bench_runner

    data = request.get_json(silent=True) or {}
    alias = (data.get("alias") or "").strip()
    if not alias:
        return jsonify({"ok": False, "error": "缺少 alias"})
    for rid, j in BENCH_JOBS.items():
        if j["status"] == "running":
            return jsonify({"ok": False,
                            "error": "已有压测在运行（%s @ %s），等它结束或删除后再启动" % (rid, j["alias"])})
    rid = bench_runner.gen_run_id(svc.store)
    opts = {"conc": _int_list(data.get("conc")) or None,
            "prefix_tokens": int(data["prefix"]) if data.get("prefix") else None,
            "unique_tokens": _int_list(data.get("unique")) or None,
            "out_div": int(data["out_div"]) if data.get("out_div") else None,
            "num_override": int(data["num"]) if data.get("num") else None,
            "case_timeout_cap": int(data["case_timeout"]) if data.get("case_timeout") else None,
            "dry": bool(data.get("dry"))}

    job = {"alias": alias, "status": "running", "log": [], "error": None,
           "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    BENCH_JOBS[rid] = job

    def log(msg):
        job["log"].append(time.strftime("[%H:%M:%S] ") + str(msg))
        if len(job["log"]) > 500:
            del job["log"][:250]

    def worker():
        try:
            bench_runner.run_benchmark(svc, alias, rid=rid, log=log, **opts)
            job["status"] = "ok"
            log("✓ 压测结束，记录 %s" % rid)
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)
            log("✗ 失败: %s" % e)

    threading.Thread(target=worker, name="bench-%s" % rid, daemon=True).start()
    return jsonify({"ok": True, "rid": rid})


def run_web(port=5000):
    print("Web 控制台地址: http://127.0.0.1:%d （Ctrl+C 退出）" % port)
    app.run(host="127.0.0.1", port=port, debug=False)


# ---------------- 模拟测试（simulator） ----------------
@app.get("/api/sim")
def api_sim_list():
    alias = request.args.get("alias") or None
    limit = request.args.get("limit", default=30, type=int)
    runs = svc.store.list_sim_runs(alias=alias, limit=limit)
    cals = svc.store.list_sim_calibrations()
    return jsonify({"ok": True, "runs": runs,
                    "calibrations": [{"target_key": c.get("target_key"),
                                      "alias": c.get("alias"),
                                      "model_name": c.get("model_name"),
                                      "fit_error": c.get("fit_error"),
                                      "n_scenes": c.get("n_scenes"),
                                      "calibrated_at": c.get("calibrated_at")}
                                     for c in cals],
                    "jobs": {k: _sim_job_view(j) for k, j in SIM_JOBS.items()}})


def _sim_job_view(j):
    return {"alias": j["alias"], "status": j["status"], "error": j.get("error"),
            "started_at": j.get("started_at"), "log_tail": j["log"][-14:],
            "n_lines": len(j["log"])}


@app.get("/api/sim/<sid>")
def api_sim_detail(sid):
    run = svc.store.get_sim_run(sid)
    if run is None:
        return jsonify({"ok": False, "error": "模拟记录不存在: %s" % sid}), 404
    job = SIM_JOBS.get(sid)
    if job:
        run["job"] = _sim_job_view(job)
    return jsonify({"ok": True, "run": run})


@app.get("/api/sim/<sid>/chart/<metric>")
def api_sim_chart(sid, metric):
    """模拟 vs 实测曲线 SVG：metric ∈ ttft/prefill/decode。"""
    from simulator import report as sim_report
    if metric not in sim_report.METRICS:
        return jsonify({"ok": False, "error": "未知指标（ttft/prefill/decode）"}), 400
    run = svc.store.get_sim_run(sid)
    if run is None:
        return jsonify({"ok": False, "error": "模拟记录不存在: %s" % sid}), 404
    measured = None
    alias = run.get("alias")
    if alias:
        samples = None
        try:
            from simulator import calibrate as sim_calib
            model_name = (run.get("model") or {}).get("name")
            samples = sim_calib.load_measured_scenes(svc.store, alias,
                                                     model_name=model_name, log=None,
                                                     steady_state=False)
        except Exception:
            samples = None
        if samples:
            measured = {s["case_key"]: s["measured"] for s in samples}
    meta = sim_report.METRICS[metric]
    title = "%s 模拟 · %s（%s）— 横轴：并发 N（实线=模拟，虚线=实测）" % (
        run.get("id"), meta["label"], meta["unit"])
    svg = sim_report.chart_svg(run.get("summary") or [], measured, metric=metric)
    return Response(svg, mimetype="image/svg+xml")


@app.post("/api/sim/<sid>/delete")
def api_sim_delete(sid):
    ok = svc.store.delete_sim_run(sid)
    return jsonify({"ok": ok, "error": None if ok else "记录不存在: %s" % sid})


@app.get("/api/sim/targets")
def api_sim_targets():
    """可校准/可模拟目标列表：注册主机 + 采集状态 + 已部署模型 + 校准状态。"""
    servers = svc.store.list_servers()
    cals = svc.store.list_sim_calibrations()
    cal_by_alias = {}
    for c in cals:
        cal_by_alias.setdefault(c.get("alias") or "", []).append(c)
    out = []
    for s in servers:
        alias = s.get("alias")
        if not alias or alias == "localhost":
            continue
        has_coll = bool(svc.store.latest_collection_payload(alias))
        dep = None
        try:
            dep = sim_svc.deployed_model_source(alias)
        except Exception:
            dep = None
        cals_a = cal_by_alias.get(alias) or []
        out.append({
            "alias": alias, "host": s.get("hostname"), "mode": s.get("mode"),
            "status": s.get("status"), "has_collection": has_coll,
            "deployed_model": (dep or {}).get("model"),
            "deployed_from": (dep or {}).get("from_run"),
            "calibrations": [{"target_key": c.get("target_key"),
                              "model_name": c.get("model_name"),
                              "fit_error": c.get("fit_error"),
                              "n_scenes": c.get("n_scenes"),
                              "calibrated_at": c.get("calibrated_at")}
                             for c in cals_a],
        })
    return jsonify({"ok": True, "targets": out})


@app.post("/api/sim/preview-model")
def api_sim_preview_model():
    """HF/魔搭 repo / 本地 config / 远端模型目录 → 模型档案预览（不入库）。"""
    data = request.get_json(silent=True) or {}
    src = (data.get("source") or "").strip()
    alias = (data.get("alias") or "").strip() or None
    if not src:
        return jsonify({"ok": False, "error": "缺少模型来源（repo id / config 路径 / deployed:别名）"})
    try:
        mp = sim_svc.build_model(src, alias=alias, log=lambda *a: None)
        return jsonify({"ok": True, "model": {
            "name": mp.get("name"), "arch": mp.get("arch"),
            "quant": mp.get("quant"), "attention_kind": mp.get("attention_kind"),
            "params_total_b": round((mp.get("params_total") or 0) / 1e9, 2),
            "weights_gb": round(mp.get("weights_gb") or 0, 1),
            "kv_bytes_per_token": mp.get("kv_bytes_per_token"),
            "state_bytes_per_seq": mp.get("state_bytes_per_seq"),
            "num_layers": mp.get("num_layers"),
            "n_full_layers": mp.get("n_full_layers"),
            "source": mp.get("source"),
            "max_conc_hint": min(1024, max(1, int(3e9 / max(1.0, (mp.get("weights_gb") or 1))))),
        }})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


@app.get("/api/sim/versions")
def api_sim_versions():
    """vLLM 版本档案目录（版本下拉用：id/调度器/max_num_seqs）。"""
    from simulator.versions import KNOWN_VERSIONS
    items = [{"id": vid, "label": "vLLM " + vid, "scheduler": p["scheduler"],
              "max_num_seqs": p["max_num_seqs"], "dev": False}
             for vid, p in sorted(KNOWN_VERSIONS.items())]
    return jsonify({"ok": True, "versions": items})


@app.post("/api/sim/run")
def api_sim_run():
    """一键模拟运行（后台线程）：全部输入 → 模拟 benchmark 成绩 → 落库。"""
    data = request.get_json(silent=True) or {}
    alias = (data.get("alias") or "").strip() or None
    custom_hw = data.get("custom_hw") or None
    model_source = (data.get("model_source") or "").strip() or None
    vllm_version = (data.get("vllm_version") or "").strip() or None
    if not model_source:
        return jsonify({"ok": False, "error": "缺少模型来源"})
    if not alias and not custom_hw:
        return jsonify({"ok": False, "error": "缺少目标机（或自定义硬件 JSON）"})
    workload = {}
    if data.get("prefix"):
        workload["prefix_tokens"] = int(data["prefix"])
    if data.get("unique"):
        workload["unique_tokens"] = _int_list(data.get("unique")) or None
    if data.get("conc"):
        workload["conc"] = _int_list(data.get("conc")) or None
    if data.get("out_div"):
        workload["out_div"] = int(data["out_div"])
    if data.get("num"):
        workload["num"] = int(data["num"])
    if data.get("sched"):
        workload["sched"] = True    # 分层推演：确定性 vLLM 调度模拟 + 工程因子
    use_calibration = bool(data.get("use_calibration", True))
    auto_calibrate = bool(data.get("auto_calibrate", True))

    tag = "sim-" + time.strftime("%Y%m%d%H%M%S")
    job = {"alias": alias or "hw:custom", "status": "running", "log": [],
           "error": None, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    SIM_JOBS[tag] = job

    def log(msg):
        job["log"].append(time.strftime("[%H:%M:%S] ") + str(msg))
        if len(job["log"]) > 500:
            del job["log"][:250]

    def worker():
        try:
            row = sim_svc.run_simulation(alias=alias, custom_hw=custom_hw,
                                         model_source=model_source,
                                         vllm_version=vllm_version, workload=workload,
                                         auto_calibrate=auto_calibrate,
                                         use_calibration=use_calibration,
                                         log=log, store=svc.store)
            job["status"] = "ok"
            job["sid"] = row["id"]
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)
            log("✗ 失败: %s" % e)

    threading.Thread(target=worker, name=tag, daemon=True).start()
    return jsonify({"ok": True, "tag": tag})


@app.post("/api/sim/calibrate")
def api_sim_calibrate():
    """按目标校准（后台线程）：实测 bench 场景 → 拟合因子 → 落库。"""
    data = request.get_json(silent=True) or {}
    alias = (data.get("alias") or "").strip()
    model_name = (data.get("model_name") or "").strip() or None
    vllm_version = (data.get("vllm_version") or "").strip() or None
    if not alias:
        return jsonify({"ok": False, "error": "缺少目标机别名"})
    tag = "cal-" + time.strftime("%Y%m%d%H%M%S")
    job = {"alias": alias, "status": "running", "log": [],
           "error": None, "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    SIM_JOBS[tag] = job

    def log(msg):
        job["log"].append(time.strftime("[%H:%M:%S] ") + str(msg))
        if len(job["log"]) > 500:
            del job["log"][:250]

    def worker():
        try:
            r = sim_svc.calibrate_target(alias, model_name=model_name,
                                         vllm_version=vllm_version, log=log,
                                         store=svc.store)
            job["status"] = "ok"
            job["key"] = r["key"]
            log("✓ 校准完成 %s（拟合误差 %s%%，%s 个场景）" % (
                r["key"], r["fit_error"], r["n_scenes"]))
        except Exception as e:
            job["status"] = "error"
            job["error"] = str(e)
            log("✗ 失败: %s" % e)

    threading.Thread(target=worker, name=tag, daemon=True).start()
    return jsonify({"ok": True, "tag": tag})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="infer-sota Web 控制台")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    run_web(args.port)
