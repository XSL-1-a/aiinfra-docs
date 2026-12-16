# -*- coding: utf-8 -*-
"""模拟测试编排：一键模拟运行 → sim_runs 落库；校准 → sim_calibrations 落库。

一键模拟运行（全部输入均可）：
  - 目标机：采集库某主机最近采集（GPU/CPU/拓扑/带宽探针模拟硬件）或自定义硬件 JSON
  - 模型：HF repo / ModelScope repo / 本地 config.json / 目标机已部署模型（最近压测发现）
  - vLLM 版本：任意版本串（已知档映射 + dev/fork 标注）
  - 场景矩阵：共享前缀 × 新增前缀 × 并发（与 benchmark/matrix 同构）
流程：构建模型档案 → 构建硬件档案 → 解析版本 → 查/迁移校准因子 →
      逐场景推演 → 误差对比（有实测时）→ 落库。
"""
import json
import os
import time
import uuid

from . import calibrate as calib_mod
from . import gpu_specs
from . import hardware as hw_mod
from . import hf_fetch
from . import modelcfg as modelcfg_mod
from . import predict as predict_mod
from . import versions as versions_mod
from benchmark import matrix as matrix_mod


def gen_sim_id(store) -> str:
    """模拟运行唯一 ID：S + yyyymmddHHMMSSmmm（撞车自动顺延 + uuid 兜底）。"""
    for _ in range(60):
        t = time.time()
        sid = "S" + time.strftime("%Y%m%d%H%M%S") + "%03d" % int(t % 1 * 1000)
        if not store.get_sim_run(sid):
            return sid
        time.sleep(0.003)
    return "S" + time.strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:4]


class SimulatorService:
    def __init__(self, collector_service=None):
        self.collector = collector_service

    # ---------------- 硬件档案 ----------------
    def latest_collection(self, alias):
        """某主机最近一次采集 payload（collections 表完整 JSON）。"""
        if self.collector is None:
            return None
        return self.collector.store.latest_collection_payload(alias)

    def build_hardware(self, alias=None, custom_hw=None, log=print):
        """构建硬件档案：采集库 → 自定义 JSON → 报错。

        alias: 目标机别名（用其最近一次采集的 GPU/CPU/拓扑/带宽探针）
        custom_hw: 自定义硬件 dict/JSON（无采集数据时）
        """
        if alias:
            payload = self.latest_collection(alias)
            if payload is None:
                if custom_hw is not None:
                    log("主机 [%s] 无采集数据，改用自定义硬件" % alias)
                else:
                    raise ValueError("主机 [%s] 无采集数据（请先在 Web 控制台采集该机，"
                                     "或改用自定义硬件 JSON）" % alias)
            else:
                hw = hw_mod.from_collection_payload(payload, alias=alias)
                log("硬件档案: %s（%s）%d×%s mem=%sGB decode带宽=%sGB/s（%s）" % (
                    hw["alias"], hw["source"], hw["gpu_count"], hw["gpu_name"],
                    hw["gpu_mem_gb"], hw["bw_decode_gbps"] and round(hw["bw_decode_gbps"]),
                    hw["bw_source"]))
                return hw
        if custom_hw is not None:
            hw = hw_mod.from_custom(custom_hw)
            log("硬件档案: %s（自定义）%d×%s decode带宽=%sGB/s" % (
                hw["alias"], hw["gpu_count"], hw["gpu_name"],
                hw["bw_decode_gbps"] and round(hw["bw_decode_gbps"])))
            return hw
        raise ValueError("需要目标机别名或自定义硬件 JSON")

    # ---------------- 模型档案 ----------------
    def deployed_model_source(self, alias):
        """目标机已部署模型（最近一次压测发现的 served-model-name + 模型目录）。"""
        if self.collector is None:
            return None
        runs = self.collector.store.list_bench_runs(alias=alias, limit=8)
        for run in runs:
            eng = run.get("engine") or {}
            if isinstance(eng, str):
                try:
                    eng = json.loads(eng or "{}")
                except Exception:
                    eng = {}
            served = eng.get("model_served")
            if served:
                args_key = eng.get("args_key") or {}
                return {"model": served, "model_path": args_key.get("model"),
                        "from_run": run["id"],
                        "spec": args_key.get("speculative-config"),
                        "kv_cache_dtype": args_key.get("kv-cache-dtype"),
                        "gpu_mem_util": args_key.get("gpu-memory-utilization"),
                        "tp": args_key.get("tensor-parallel-size")}
        return None

    def build_model(self, model_source, alias=None, kv_dtype=None, log=print):
        """构建模型档案：HF/魔搭 repo / 本地 config.json / 目标机已部署模型。

        model_source: 字符串（repo id / 本地路径 / "deployed:<别名>" / 远端模型目录）
        alias: 目标机别名（远端模型目录或 deployed 模型经 ssh 只读读取 config）
        kv_dtype: KV cache 精度（fp8/bf16/auto），缺省 auto
        """
        deployed = None
        src = str(model_source or "").strip()
        if src.lower().startswith("deployed:"):
            dalias = src.split(":", 1)[1].strip() or alias
            deployed = self.deployed_model_source(dalias)
            if not deployed:
                raise ValueError("主机 [%s] 无已部署模型记录（先 bench --dry 发现，"
                                 "或改用 HF/魔搭 repo / 本地 config.json）" % dalias)
            src = deployed["model_path"] or deployed["model"]
            if kv_dtype is None:
                kv_dtype = deployed.get("kv_cache_dtype") or "auto"
            log("目标机已部署模型: %s（%s）" % (deployed["model"], deployed.get("from_run")))
        fetch_alias = alias or (deployed or {}).get("_alias")
        if deployed and fetch_alias is None:
            fetch_alias = str(model_source or "").split(":", 1)[1].strip()
        cfg, source_desc = self._fetch_config_any(src, fetch_alias, log=log)
        mp = modelcfg_mod.parse_model_profile(cfg, model_name=os.path.basename(
            str(src).rstrip("/")) or "unknown", source=source_desc, kv_dtype=kv_dtype)
        if deployed:
            mp["name"] = deployed["model"]
            mp["deployed"] = deployed
            mp["source"] = "remote:%s:%s" % (fetch_alias, deployed.get("model_path"))
        # 计算精度：FP8 量化 → fp8 算力档（vLLM FP8 GEMM 走 FP8 峰值）
        if mp.get("quant") and "fp8" in str(mp.get("quant")):
            mp["compute_dtype"] = "fp8"
        else:
            mp["compute_dtype"] = "fp16"
        log("模型档案: %s（%s）%s | 参数≈%.1fB 激活/tok≈%.2fB 权重≈%.1fGB | "
            "KV=%sB/tok 状态=%sB/seq | %s" % (
                mp["name"], mp["arch"], mp.get("quant") or "bf16",
                (mp["params_total"] or 0) / 1e9,
                (mp.get("params_active_per_layer") or 0) / 1e9,
                mp.get("weights_gb") or 0,
                mp.get("kv_bytes_per_token"), mp.get("state_bytes_per_seq"),
                mp.get("attention_kind")))
        return mp

    def _fetch_config_any(self, src, ssh_alias=None, log=print):
        """按来源取 config.json：本地文件 / HF / ModelScope / 远端模型目录（ssh 只读）。

        远端形态：绝对路径且本地不存在（如 /data/models/GLM-5.3-Flash...），
        且给出目标机别名（或 deployed:别名 形式）→ 经 ssh cat 读取；
        目标机模型在 docker 内时宿主机路径读不到 → 回退**本地 config 缓存**
        （data/model_cache/<模型名>.json，此前成功拉取时已存）。
        """
        import os as _os
        s = str(src or "").strip()
        if s.startswith("/") and not _os.path.isfile(s):
            if ssh_alias:
                try:
                    return self._fetch_remote_config(ssh_alias, s, log=log)
                except Exception as e:
                    cached = self._cached_config(s, log=log)
                    if cached:
                        return cached
                    raise
            cached = self._cached_config(s, log=log)
            if cached:
                return cached
            raise ValueError("远端模型目录 %s 需要目标机别名（deployed:<别名> 或先选目标机）" % s)
        cfg, desc = hf_fetch.fetch_config(s, log=log)
        self._save_config_cache(s, cfg, log=log)
        return cfg, desc

    def _cache_dir(self):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(base, "data", "model_cache")

    def _cache_key(self, src):
        import re as _re
        s = str(src or "").strip().rstrip("/")
        return _re.sub(r"[^A-Za-z0-9._-]+", "_", s.replace("\\", "/").split("/")[-1] or s)

    def _cached_config(self, src, log=print):
        """本地 config 缓存回退（远端/docker 模型此前成功拉取时已存）。"""
        path = os.path.join(self._cache_dir(), self._cache_key(src) + ".json")
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8-sig") as f:
                    cfg = json.load(f)
                log("使用本地 config 缓存: %s" % path)
                return cfg, "cache:%s" % self._cache_key(src)
            except Exception:
                return None
        return None

    def _save_config_cache(self, src, cfg, log=print):
        """config 拉取成功后存本地缓存（下次远端不可达时可回退）。"""
        try:
            d = self._cache_dir()
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, self._cache_key(src) + ".json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=1)
        except Exception:
            pass

    def _fetch_remote_config(self, alias, path, log=print):
        """经 ssh 只读读取目标机模型目录 config.json（不动目标机任何服务）。"""
        import shlex
        from collector.runners import SshRunner
        if self.collector is None:
            raise ValueError("无采集服务（collector），无法经 ssh 读取远端 config")
        runner = SshRunner(alias, self.collector.ssh_config)
        cmd = "cat %s" % shlex.quote(path.rstrip("/") + "/config.json")
        log("远端读取 config: %s@%s" % (alias, path))
        rc, out, err = runner.run(cmd, timeout=45)
        if rc != 0 or not out.strip():
            raise ValueError("远端读取 config 失败（%s）: %s" % (
                alias, (err or "").strip()[:200] or "无输出"))
        try:
            cfg = json.loads(out)
        except Exception as e:
            raise ValueError("远端 config 解析失败: %r" % e)
        return cfg, "remote:%s:%s" % (alias, path)

    # ---------------- 一键模拟运行 ----------------
    def run_simulation(self, alias=None, custom_hw=None, model_source=None,
                       vllm_version=None, workload=None, auto_calibrate=True,
                       use_calibration=True, sim_id=None, log=print, store=None):
        """一键模拟运行：全部输入 → 模拟 benchmark 成绩 → 落库。

        workload: {prefix_tokens, unique_tokens(list), out_div, conc(list), num}
        auto_calibrate: 有实测数据且无已校准因子时自动校准
        use_calibration: 使用校准因子（默认开；关闭则纯解析推演）
        """
        store = store or (self.collector.store if self.collector else None)
        sid = sim_id or (gen_sim_id(store) if store else "S" + time.strftime("%Y%m%d%H%M%S"))
        started = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            mp = self.build_model(model_source, alias=alias, log=log)
            hw = self.build_hardware(alias=alias, custom_hw=custom_hw, log=log)
            vp = versions_mod.resolve_version(vllm_version, log=log)
            wl = self._normalize_workload(workload)
            cases = matrix_mod.build_cases(conc=wl["conc"], prefix_tokens=wl["prefix"],
                                           unique_tokens=wl["unique"],
                                           out_div=wl["out_div"], num_override=wl["num"])
            log("版本: vllm [%s] → %s 档（%s）scheduler=%s max_num_seqs=%s" % (
                vp["input"], vp["matched"], "dev/fork" if vp["dev"] else "已知版本",
                vp["scheduler"], vp["max_num_seqs"]))
            log("场景矩阵: %d 个场景（并发 %s × 新增前缀 %s，共享 %d，输出=新增÷%d）" % (
                len(cases), wl["conc"], wl["unique"], wl["prefix"], wl["out_div"]))

            # ---- 校准因子：查已校准 → 迁移 → 自动校准 → 默认 ----
            factors, factors_info = self._resolve_factors(
                store, mp, hw, vp, auto_calibrate, use_calibration, log=log)
            log("校准因子: %s" % factors_info)

            # ---- 逐场景推演（sched=true → 分层推演：确定性 vLLM 调度模拟
            #      + models 层计算 + 工程因子；否则解析法推演）----
            if wl.get("sched"):
                sims = [predict_mod.predict_case_sched(mp, hw, vp, c, factors)
                        for c in cases]
                log("推演路径: 分层（vllm_sched 确定性调度模拟 → models 层 → "
                    "工程因子，GPU 内核不可知舍弃）")
            else:
                sims = predict_mod.predict_matrix(mp, hw, vp, cases, factors)
                log("推演路径: 解析法（predict_case 位置排队 + 分析 shortcuts）")

            # ---- 误差对比（该目标机有实测同场景时）----
            errors = None
            measured = self._load_measured_for_errors(store, alias, mp.get("name"))
            if measured:
                sc_by_key = {}
                for sc in sims:
                    key = "p%d_u%d_c%d" % (sc["prefix_tokens"], sc["unique_tokens"],
                                           sc["conc"])
                    sc_by_key[key] = sc
                errors = predict_mod.error_vs_measured(
                    [sc_by_key[k] for k in sc_by_key if k in measured], measured)
                log("误差对比: %d 个场景有实测同场景数据" % len(errors))

            summary = []
            for sc in sims:
                key = "p%d_u%d_c%d" % (sc["prefix_tokens"], sc["unique_tokens"], sc["conc"])
                row = dict(sc)
                row["case_key"] = key
                if errors and key in errors:
                    row["errors"] = errors[key]
                summary.append(row)

            row = {
                "id": sid, "alias": hw["alias"], "collected_at": started,
                "status": "ok",
                "model": mp, "hardware": hw, "engine": vp,
                "workload": wl, "factors": {"factors": factors, "info": factors_info},
                "summary": summary,
                "started_at": started, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            if store:
                store.save_sim_run(row)
                log("✓ 模拟完成，记录 %s" % sid)
            return row
        except Exception as e:
            if store and sim_id:
                store.save_sim_run({"id": sim_id, "alias": alias or "hw:custom",
                                    "collected_at": started, "status": "error",
                                    "error": str(e), "started_at": started,
                                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")})
            raise

    def _normalize_workload(self, workload):
        """场景矩阵输入规范化（缺省与 benchmark/matrix 一致）。"""
        wl = dict(workload or {})
        conc = wl.get("conc") or list(matrix_mod.DEFAULT_CONC)
        if isinstance(conc, str):
            conc = [int(x) for x in conc.replace("，", ",").split(",") if x.strip()]
        unique = wl.get("unique_tokens") or list(matrix_mod.UNIQUE_SUFFIXES)
        if isinstance(unique, str):
            unique = [int(x) for x in unique.replace("，", ",").split(",") if x.strip()]
        prefix = int(wl.get("prefix_tokens") or matrix_mod.SHARED_PREFIX_TOKENS)
        out_div = int(wl.get("out_div") or matrix_mod.OUT_DIV)
        num = wl.get("num")
        return {"prefix": prefix, "unique": sorted(int(u) for u in unique),
                "out_div": out_div, "conc": sorted(int(c) for c in conc),
                "num": int(num) if num else None,
                "sched": bool(wl.get("sched"))}

    def _resolve_factors(self, store, mp, hw, vp, auto_calibrate, use_calibration, log=print):
        """校准因子解析：已校准 → 迁移 → 自动校准 → 默认（纯解析）。

        返回 (factors, 说明)。
        """
        if not use_calibration:
            return dict(predict_mod.DEFAULT_FACTORS), "未使用校准（纯解析推演，误差可能放大）"
        hw_sig = hw_mod.hardware_signature(hw)
        m_sig = modelcfg_mod.model_signature(mp)
        v_cluster = calib_mod.version_cluster_of(vp)
        key = calib_mod.calibration_key(hw_sig, m_sig, v_cluster)
        if store:
            cal = calib_mod.get_calibration(store, key)
            if cal and cal.get("factors"):
                return dict(cal["factors"]), \
                    "已校准目标 %s（拟合误差 %s%%，%s 个场景，%s）" % (
                        key, cal.get("fit_error"), cal.get("n_scenes"),
                        cal.get("calibrated_at") or "")
            if auto_calibrate:
                samples = calib_mod.load_measured_scenes(store, hw["alias"],
                                                         model_name=mp.get("name"), log=log)
                if samples:
                    log("自动校准: 用 %d 个实测场景拟合因子…" % len(samples))
                    pf_table = calib_mod.build_pf_table(samples, log=log)
                    dstep_table = calib_mod.build_dstep_table(store, samples, log=log)
                    fixed = {}
                    if pf_table:
                        fixed["pf_table"] = pf_table
                    if dstep_table:
                        fixed["dstep_table"] = dstep_table
                    factors, err = calib_mod.fit_factors(mp, hw, vp, samples, log=log,
                                                         fixed_factors=fixed)
                    calib_mod.save_calibration(store, key, factors, err, samples,
                                               hw["alias"], mp.get("name"), log=log)
                    return factors, "自动校准（%d 个场景，拟合误差 %s%%）" % (len(samples), err)
            # 迁移
            t_key, t_cal, note, match = calib_mod.find_transfer_source(store, hw_sig, m_sig,
                                                                        v_cluster, log=log)
            if t_cal and t_cal.get("factors"):
                log("迁移: %s" % note)
                # pf_table/dstep_table 为源机硬件+语料族特定实测表，跨机迁移
                # 无意义 → 丢弃，回退物理公式（t_pf_tok × 倍数）
                t_factors = dict(t_cal["factors"])
                dropped = [k for k in ("pf_table", "dstep_table")
                           if t_factors.pop(k, None) is not None]
                # 按匹配类型分拣因子：同硬件（模型不同）只搬硬件因子；
                # 同模型（硬件不同）只搬模型因子；都不同全部回退默认。
                # k_kv 等模型/内核因子跨模型簇搬会差数倍（GLM 稀疏索引把
                # k_kv 拟合到上界 3.0，qwen 标准 paged KV 实测 ≈0.45）。
                if match == "hw":
                    keep = set(calib_mod.HW_TRANSFER_FACTORS)
                elif match == "model":
                    keep = set(calib_mod.MODEL_TRANSFER_FACTORS)
                else:
                    keep = set()
                # MTP 投机净增益只依赖模型 MTP 结构，与硬件无关（1 层 MTP
                # 实测跨模型一致：GLM 拟合 net 1.64 tok/步 ≈ qwen3.8 实测
                # 1.655 tok/步）。目标模型有 MTP 且源拟合 spec_gain>0 时
                # 保留；源无 MTP 时拟合值为 0，保留无害（等于默认）。
                if mp.get("mtp_layers") and t_factors.get("spec_gain"):
                    keep = keep | {"spec_gain"}
                dropped += [k for k in sorted(t_factors) if k not in keep]
                t_factors = {k: v for k, v in t_factors.items() if k in keep}
                if dropped:
                    log("迁移: 丢弃跨簇不可迁移因子 %s（回退默认/物理公式）"
                        % ",".join(dropped))
                return t_factors, "%s（源拟合误差 %s%%；保留因子: %s）" % (
                    note, t_cal.get("fit_error"),
                    ",".join(sorted(t_factors)) or "无（默认物理因子）")
        return dict(predict_mod.DEFAULT_FACTORS), "无校准/迁移源（默认物理因子，误差可能放大）"

    def _load_measured_for_errors(self, store, alias, model_name):
        """该目标机(+模型)最近实测场景（误差对比用）。

        list_bench_runs 按 id DESC（最新在前），每 case_key 取**首次出现**=最新 run
        的实测值（对比旧 run 的冷启动异常无意义）。
        """
        if not store or not alias:
            return None
        samples = calib_mod.load_measured_scenes(store, alias, model_name=model_name,
                                                 log=None)
        if not samples:
            return None
        out = {}
        for s in samples:
            if s["case_key"] in out:
                continue          # 已有（更新的 run）→ 保留
            out[s["case_key"]] = s["measured"]
        return out

    # ---------------- 校准 ----------------
    def calibrate_target(self, alias, model_name=None, vllm_version=None,
                         log=print, store=None):
        """按目标校准：实测 bench 场景 → 拟合因子 → 落库。"""
        store = store or (self.collector.store if self.collector else None)
        if store is None:
            raise ValueError("无存储（store）")
        payload = self.latest_collection(alias)
        if payload is None:
            raise ValueError("主机 [%s] 无采集数据（先采集该机硬件）" % alias)
        hw = hw_mod.from_collection_payload(payload, alias=alias)
        samples = calib_mod.load_measured_scenes(store, alias, model_name=model_name,
                                                 log=log)
        if not samples:
            raise ValueError("主机 [%s] 无实测 bench 场景（先 python cli.py bench %s 压测）"
                             % (alias, alias))
        # 模型档案：用实测 run 的引擎档案（served 模型）或最近部署记录
        dep = self.deployed_model_source(alias)
        src = dep["model_path"] if dep else None
        mp = None
        if src:
            try:
                cfg, source_desc = self._fetch_config_any(src, alias, log=log)
                mp = modelcfg_mod.parse_model_profile(
                    cfg, model_name=dep["model"], source=source_desc,
                    kv_dtype=(dep.get("kv_cache_dtype") or "auto"))
                mp["deployed"] = dep
            except Exception as e:
                log("模型 config 拉取失败（%r），改用已部署模型名占位档案" % e)
        if mp is None:
            if not dep:
                raise ValueError("无法确定模型（无已部署记录且 config 拉取失败）")
            mp = {"name": dep["model"], "arch": "unknown", "params_total": 0,
                  "weights_bytes": 0, "kv_bytes_per_token": 0, "state_bytes_per_seq": 0,
                  "params_active_per_layer": 0, "flops_decode_tok": 0,
                  "flops_prefill_tok": 0, "num_layers": 1, "n_full_layers": 1,
                  "attention_kind": "mha_gqa", "quant": None, "compute_dtype": "fp16"}
            log("警告: 使用占位模型档案（无 config），拟合因子仅反映调度/缓存行为")
        vp = versions_mod.resolve_version(vllm_version or
                                          (dep or {}).get("vllm_version") or "", log=log)
        log("校准目标: %s | %s | %s" % (hw["alias"], mp.get("name"), vp["matched"]))
        # 实测表（校准数据随因子落库，损失中常量）：
        #   pf_table   每语料族×并发 t_pf_eff——查表驱动 TTFT（恒定 t_pf_tok
        #              无法拟合 c16~c128，见 calibrate.build_pf_table）
        #   dstep_table 每语料族×并发 decode 有效步长——c64+ prefill 步
        #              interleaved 进 decode，物理 t_step 低估 span
        pf_table = calib_mod.build_pf_table(samples, log=log)
        dstep_table = calib_mod.build_dstep_table(store, samples, log=log)
        fixed = {}
        if pf_table:
            fixed["pf_table"] = pf_table
        if dstep_table:
            fixed["dstep_table"] = dstep_table
        factors, err = calib_mod.fit_factors(mp, hw, vp, samples, log=log,
                                             fixed_factors=fixed)
        hw_sig = hw_mod.hardware_signature(hw)
        m_sig = modelcfg_mod.model_signature(mp)
        v_cluster = calib_mod.version_cluster_of(vp)
        key = calib_mod.calibration_key(hw_sig, m_sig, v_cluster)
        calib_mod.save_calibration(store, key, factors, err, samples, alias,
                                   mp.get("name"), log=log)
        return {"key": key, "factors": factors, "fit_error": err, "n_scenes": len(samples)}
