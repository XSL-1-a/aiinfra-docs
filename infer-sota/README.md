# infer-sota GPU 采集器 + vLLM 模拟测试

采集某台特定远程/本地服务器的 GPU 相关数据并模拟存档（SQLite）；在此之上提供
**vLLM 模拟测试**：输入选取 vLLM 版本 + 模型（HF/魔搭/本地 config/目标机已部署），
用采集的 GPU/CPU/拓扑数据模拟硬件，一键模拟该模型该机器的 benchmark 成绩（不发请求）。

## 采集内容（29 项）

| 分组 | 内容 |
|---|---|
| 一、nvidia-smi 每卡查询（1~21） | index、name、uuid、serial、driver_version、memory.total(+GB)、memory.used、utilization.gpu、temperature.gpu、pstate、clocks.sm/mem、clocks.max.sm/mem、power.limit/max_limit、pcie.link.gen.current/max、pcie.link.width.current/max、compute_cap |
| 二、驱动/CUDA（22~23） | driver_version、cuda_version（`nvidia-smi --version`） |
| 三、GPU 拓扑（24） | pair_links 两两互联方式（NVLink/PIX/PXB/PHB/NODE/SYS，`nvidia-smi topo -m`） |
| 四、NVLink（25） | present 是否有 NVLink + 原始输出（`nvidia-smi nvlink -s`） |
| 五、带宽探针（26~29 + 扩展，**默认开启**） | gpu_count、每卡 d2d（**CE / SM 双路**）、每卡 h2d（pinned）、**全部卡对 P2P**；块尺寸扫描 64KB / 256KB / 1MB / 4MB / 16MB / 64MB / 256MB |

探针**首选 CUDA Driver API 直测**（`collector/gpu_probe_cuda.py`，单文件零安装）：
ctypes 直调驱动自带 libcuda + 内嵌 PTX float4 拷贝核（驱动 JIT），无需 torch / nvcc / 任何目标机环境。
测量路径说明：

- **d2d_ce**：`cuMemcpyDtoDAsync`，走 Copy Engine（DMA 引擎，不占 SM，可与计算重叠——对应 vLLM 权重预取/传输与计算并行的场景）
- **d2d_sm**：PTX 拷贝核，走 SM（与计算争抢资源）
- **h2d**：页锁定内存 `cuMemcpyHtoDAsync`
- **p2p**：`cuMemcpyPeerAsync` 逐一测量**所有卡对**（i<j），尽量启用 Peer Access；不支持时经主机中转（如实反映可达成带宽），结果与拓扑矩阵逐对对应
- 计时为同一流上 CUDA event 包夹；d2d 按读+写双倍计，h2d/p2p 单倍计；KB 级块受内核提交开销影响，反映可持续小块传输吞吐

仅当 Driver API 探针不可用时回退 torch 探针：优先复用系统 torch → 复用
`/home/mini-work/infer-sota` 虚拟环境 → 都没有则对多个 pip 镜像节点实测速度后
安装最小 `torch==2.4.1`（环境长期保留）。显存紧张时测试缓冲自动从 256MiB 降级到 64MiB。

## 目录结构

```
infer-sota/
├── config/
│   └── ssh_config.example  # SSH 配置模板（复制为 config/ssh_config 后填入自己的服务器）
├── collector/             # GPU 采集核心包
│   ├── sshcfg.py          #   ssh 配置解析
│   ├── runners.py         #   执行通道：本地 / 系统 ssh / paramiko(密码)
│   ├── nvidia.py          #   nvidia-smi 命令与解析
│   ├── gpu_probe_cuda.py  #   带宽探针：CUDA Driver API 直测（单文件零依赖，首选）
│   ├── probe.py           #   探针编排 + torch 兜底探针（上传远端运行后即删）
│   ├── storage.py         #   SQLite 存储（servers/collections/gpu_records/bench_*/sim_*）
│   └── service.py         #   注册/采集/展示编排
├── simulator/              # vLLM 模拟测试包（纯解析推演，不发请求）
│   ├── gpu_specs.py        #   GPU 规格库（名称→显存/带宽/FLOPS/算力）
│   ├── modelcfg.py         #   模型 config 解析（参数/层数/注意力结构/量化/KV/专家激活）
│   ├── hf_fetch.py         #   模型来源：HF / ModelScope / 本地 config
│   ├── versions.py         #   vLLM 版本库与引擎默认值（任意版本串 → 最近已知档）
│   ├── hardware.py         #   硬件档案（采集器数据 → 模拟输入；自定义硬件 JSON）
│   ├── predict.py          #   物理推演（decode 带宽瓶颈 / prefill 位置排队 / KV 池逐出）
│   ├── calibrate.py        #   校准（11 因子按目标拟合/迁移；实测 bench 场景 → 落库）
│   ├── service.py          #   run_simulation / build_model / calibrate_target
│   └── report.py           #   文本报告 + SVG 曲线（模拟实线/实测虚线）
├── benchmark/             # vLLM 基准测试包（独立于 collector）
│   ├── discovery.py       #   vLLM 实例发现 + 引擎档案（参数/版本/补丁）
│   ├── matrix.py          #   场景矩阵（128k 共享前缀 × 新增前缀 2k/4.5k × 并发 8~128）
│   ├── corpus/            #   真实 agent 长上下文语料（01.txt~10.txt + manifest.json）
│   ├── bench_client.py    #   压测客户端（目标机本机运行；TTFT/ITL/速度逐请求记录）
│   ├── charts.py          #   曲线图（纯 Python SVG：TTFT / prefill / decode 速度）
│   └── runner.py          #   编排：发现 → 校准+矩阵 → 压测 → 落库
├── cli.py                 # 交互一：命令行交互入口
├── webapp.py              # 交互二：本地 Web 控制台
├── templates/index.html   #   Web 页面
├── data/                  # 运行时生成：gpu_collect.db（SQLite）+ 探针/轨迹目录
├── requirements.txt
└── README.md
```

## 快速开始

```powershell
pip install -r requirements.txt   # paramiko + flask
Copy-Item config\ssh_config.example config\ssh_config   # 复制模板并填入自己的服务器
python cli.py                     # 进入命令行交互
```

### 交互一：命令行（python cli.py）

```
gpu-collect> config                 # 查看 config/ssh_config 中可注册的主机
gpu-collect> register gpu8          # 手动注册（连通测试 + 记录机器信息）
gpu-collect> register-local         # 或注册本机（local 模式，不经 ssh）
gpu-collect> collect gpu8           # 采集/更新该机信息并打印（默认含带宽探针）
gpu-collect> collect gpu8 --no-probe# 跳过探针，仅采集 nvidia-smi 数据
gpu-collect> show gpu8              # 展示该机最近一次采集
gpu-collect> history                # 采集历史
gpu-collect> web 5000               # 顺便启动 Web 控制台
```

> **无需每次手动注册**：cli.py / webapp.py 启动时会自动把 `config/ssh_config`
> 里的主机补注册到本地库（offline 占位，采集时刷新状态与机器信息）；
> 只有 config 文件被删除时才需要手动 `register`。

也支持单次命令：`python cli.py register gpu8`、`python cli.py collect gpu8 --no-probe`、
`python cli.py show gpu8`、`python cli.py serve --port 5000`。

### 交互二：本地 Web

```powershell
python webapp.py --port 5000        # 或在 cli 交互中输入 web
# 浏览器打开 http://127.0.0.1:5000（仅监听回环地址）
```

页面三步：① 注册服务器（别名 + 可选密码）→ ② 选择主机开始采集（可勾选探针）→ ③ 采集历史与详情（含原始 JSON）。

## 数据存放

- 每次采集以**采集时间生成唯一 ID**（`C + yyyymmddHHMMSSmmm`，毫秒级防撞车），
  整次完整 JSON 存入 `data/gpu_collect.db` 的 `collections` 表；
- 每卡参数同时展开到 `gpu_records` 表（collection_id + gpu_index 主键），便于后续按卡统计；
- 服务器注册表 `servers`（别名、地址、端口、用户、状态、机器信息、最近采集时间）。
- 密码认证的服务器：`register gpu8 --password`（交互输入，密码**不落盘**，collect 时同参传入）。
- benchmark 记录在 `bench_runs` / `bench_cases` 表，每请求轨迹 JSONL 落 `data/bench/<run_id>/`。
- 模拟记录在 `sim_runs` 表、校准因子在 `sim_calibrations` 表（目标键 = 硬件签名|模型签名|版本簇）；
  模型 config 缓存落 `data/model_cache/<模型名>.json`（远端/docker 模型成功拉取时自动存）。

## Benchmark（benchmark/）

对**运行中的 vLLM 服务**做在线压测：

```powershell
python cli.py bench gpu8                # 默认矩阵：128k 共享前缀 + 新增前缀 2k/4.5k × 并发 8~128
python cli.py bench gpu8 --dry          # 只发现 vLLM、打印引擎档案与矩阵，不压测
python cli.py bench gpu8 --conc 16,64 --unique 2048   # 覆盖矩阵维度
python cli.py bench-list / bench-show <runID> / bench-del <runID>
```

场景 = 128k 共享前缀（预热建缓存）+ 新增前缀 2k/4.5k，输出 = 新增输入 × 1/4，
每场景请求数 = 并发（一波压满，最快口径；需要更多分位数样本用 --num）。
共享前缀用**真实语料**：`benchmark/corpus/` 内 10 条真实 agent 长上下文
样本（源自 uaibasic 数据收集，01.txt~10.txt + manifest.json，远大于 128k，
保证经目标 tokenizer 压缩后仍有富余可裁）；runner 整批上传到客户端同目录，
客户端每场景随机挑一个 txt；唯一后缀为同一文档的字符窗口。
**一次性语料校准**：矩阵前只校准一次（客户端 `--calibrate` 模式）——在目标
服务端实测每条语料 token 数、超出目标的就地裁剪并写 sidecar，场景直接读
结果，不再逐场景重复校准。统计见 run 记录的 `matrix.corpus_calib` /
`matrix.corpus_stats` 与各场景 `metrics.corpus`。
每场景采集 TTFT / prefill 速度 / decode 速度三类曲线（平均 + p95，客户实测口径：含排队），
Web 控制台「压测详情 → 曲线图」查看（SVG，零依赖）。

## 模拟测试（simulator/）

**不发请求**，用采集硬件数据 + 模型 config 解析推演该模型该机器的 benchmark 成绩：

```powershell
python cli.py sim gpu88 --model deployed:gpu88 --conc 4,8,16,32      # 目标机已部署模型
python cli.py sim gpu88 --model Qwen/Qwen3-32B                       # HF/魔搭 repo
python cli.py sim gpu8  --model /path/to/config.json --version 0.9.2 # 本地 config + 版本
python cli.py sim-list / sim-show <simID> / sim-del <simID>
python cli.py sim-calibrate gpu88                                    # 用实测 bench 校准因子
```

模型来源（`--model`）：HF/魔搭 repo id（如 `Qwen/Qwen3-32B`）· 本地 config.json 路径 ·
`deployed:<别名>`（该机已部署模型，经 ssh 只读取 config；docker 内模型回退本地 config 缓存）·
远端模型目录（如 `/models/Qwen4-35B-A3B-FP8`，需先选目标机）。
vLLM 版本（`--version`）：任意串可选，已知档自动映射（0.5.4~0.11.2）+ dev/fork 标注。

Web 控制台「vLLM 模拟测试」标签页：目标机下拉（含已部署模型与校准状态）+ 模型来源 +
版本下拉/自由输入 + 工作负载 → 一键模拟 → 档案 / 场景+误差 / 曲线图（模拟实线、实测虚线）。
API：`GET /api/sim[/<sid>|/targets|/versions]`、`POST /api/sim/run|/calibrate|/preview-model`。

原理（decode 显存带宽瓶颈 + 逐序列 KV 全上下文 / prefill 位置排队 / 连续 batching /
KV 块共享 + 池容量逐出 / 注意力二次项 / 校准迁移）详见 `docs/sim_principles.html`。

### 校准与验证

- 校准 = 用该机实测 bench 场景拟合 11 个经验因子（按「硬件签名|模型签名|版本簇」落库，
  无实测时迁移同簇校准），5 次随机重启取最优；`sim-calibrate <别名>` 一键完成；
- **held-out 验证**（node05 qwen4 tp=2：校准用 28 个稳态场景，验证用**新鲜 run**
  B20261215111129945，held-out 语料 04.txt / prefix 157k，8 场景 c8~c64）：
  - **c8（最常用档）全指标 ≤±12%，满足 ±10% 目标**：out −3.5~−7.8%、TTFT −11.6~+7.7%、
    decode −0.4~+2.2%；
  - c16/c32：decode ≤±15% ✓，out −5~−17%，TTFT +26~+73%（TTFT 过预测为主，out 误差是其后果）；
  - c64：TTFT ≤±5% ✓，decode −3~+33%，out u4608 +8.7% ✓ / u2048 +54%（实测该场景有
    stall 事件，TTFT p95 56.5s ≫ avg 12.2s）；
- gpu88（GLM-5.3-Flash tp=8）：拟合误差 23.76%（MTP 接受率 run 间波动 ±15-25% 为主因），
  u2048 各并发 out 误差 −12~−14%、decode c4/c8 ±12%；
- **诚实原则**：误差表永远展示实测 spread；高并发（c64+）涉及 KV 池重逐出与 decode 错峰
  耦合 + run 间 stall 事件，误差放大，报告如实标注。

## SSH 配置说明

`config/ssh_config` 与 `~/.ssh/config` 格式一致（Host/HostName/User/Port/IdentityFile…），
支持多主机、注释；远程执行走系统 `ssh -F config/ssh_config <别名>`，因此 ProxyJump、
known_hosts 等语义全部继承。探针临时脚本按公约放在远端 `/home/mini-work/`，运行完即删。

## 依赖

- Python ≥ 3.9
- paramiko（密码认证兜底通道）
- flask（Web 控制台）
- 目标机：nvidia-smi；探针另需 CUDA 版 torch（可选）
