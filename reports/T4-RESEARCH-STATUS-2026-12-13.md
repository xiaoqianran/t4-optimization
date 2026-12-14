# T4 Optimization 研究进度总览

> 快照时间：2026-12-13 23:29（GMT+8）  
> 项目：xiaoqianran/t4-optimization  
> 目标硬件：NVIDIA Tesla T4 / Turing SM75  
> 当前阶段：M01–M11 历史与机制研究已形成阶段性证据；M12-00 剖析前置工作已完成，但被证据回收与 Kaggle 状态核验阻塞。

## 1. 执行摘要

本项目不是单纯收集某个 CUDA 仓库的加速倍数，而是要理解 T4 的硬件边界、真实指令、计算布局、访存、量化、Attention 和执行调度，并把经过验证的机制迁移到 Kaggle 的 T4 环境中。

当前已经完成：

- 建立 Modal 原生 CUDA 12.4.1 / SM75 实验环境，能够在单卡 T4 上运行原生 CUDA Driver API、PTX、cuBLAS 和自定义 Kernel。
- 建立可复用的实验入口、CPU 预检、独立参考实现、同卡 ABBA、原始结果归档、App 停止和账户容器核销流程。
- M07–M11 已有真实 T4 机制实验记录；Attention 和 INT4 两个研究方向均有独立 CPU 参考和完整输出检查。
- 已将时间优先、并行优先、批次冻结、统一结果门禁等流程写入 T4 Skill，并安装到 CNB AgentDock Managed Skills。
- 已生成供 ChatGPT Skills 导入的 t4-optimization.zip，包含 31 个文件；但当前没有 ChatGPT 账户侧的安装完成回执。
- 最新研究转向 M12：先用真实模型 Profiler 定位热点，再决定做哪一种 Kernel Fusion。M12-00 只完成 CPU 预检，没有分配 GPU。

**当前最重要的阻塞：** Phase20 的 6 个原始 Evidence ZIP 未找回，Kaggle Active Events 也未能独立核验。因此暂不启动 M12 GPU Profiler，避免在旧 Notebook / 旧任务状态不明时启动新资源。

## 2. 研究进度总览

| 阶段 | 研究方向 | 当前状态 | 主要证据 |
|---|---|---|---|
| M01–M06 | 早期硬件、内存、推理与调度实验 | 历史档案未完整恢复 | 不补造数据；M06 仍作为 KV Cache 历史待恢复线索 |
| M07 | T4 基础画像、内存带宽、cuBLAS 基线 | 已完成初筛 | 18 条抽样检查通过；不是完整输出验收 |
| M08 | Tensor Core、MMA、矩阵布局、热态与融合 | 已完成机制初筛 | 48/48 + 30/30 完整输出检查 |
| M09 | Shared Memory、Bank Conflict、转置、LDSM→MMA | 已完成机制初筛 | 72/72 + 34/34 完整输出检查 |
| M10 | Attention Prefill、Decode、Online Softmax、Split-KV | 已完成第一轮机制研究 | 60/60 + 82/82 完整输出检查 |
| M11 | INT4、W4A16、W4A4、Packing、低秩补偿 | 已完成算子级初筛 | 24/24 + 84/84 完整输出检查 |
| M12 | 真实模型热态 Trace、Roofline、Power Attribution | CPU 预检完成，GPU 前阻塞 | 87 项 CPU 检查通过；6 个 Evidence ZIP 缺失 |
| M13 | KV Cache / Paged Attention / Split-KV 生产路径 | 待开展 | M06 历史证据待恢复 |
| M14 | 编译器、Triton、PTX/SASS、CUDA Graph | 待开展 | 需要真实调用路径和 Kernel Trace |
| M15 | vLLM / SGLang / llama.cpp 模型链与调度 | 待开展 | 必须记录 TTFT、TPOT、吞吐、P95 和质量 |
| M16 | MiniMax H3、扩散模型、医学 AI 迁移 | 待开展 | 必须先 Profile，不直接套用 LLM 结论 |

M01–M06 当前没有足够的本仓原始数据支撑重建。后续如恢复旧 Notebook 或旧实验文件，应保留原始 ID、版本和证据，不把新实验伪装成历史结果。

## 3. 已完成的核心实验

### 3.1 M07：T4 基础画像

硬件信息：Tesla T4、SM75、40 SM、256-bit 显存总线。

- 128 MiB stride 1 与 stride 33 的逻辑读写带宽结果相差约 8.99 倍。
- 原生 cuBLAS FP16 大矩阵测试达到约 17.89 TFLOP/s。
- INT8 cuBLAS 的结果受矩阵布局影响，不能从一次 NN 结果推断 INT8 整体性能。
- 本轮 18 条记录为抽样正确性检查，不是全输出数值验收，也没有证明真实 Tensor Core Kernel Dispatch。

证据：runs/M07-20261213-04/SUMMARY.md

### 3.2 M08：Tensor Core、矩阵布局与热态

M08-01：

- 48/48 完整输出验证通过。
- 原生寄存器 MMA：FP16 / INT8 / INT4 的微基准分别达到 27.34 TFLOP/s、47.44 TOPS、101.58 TOPS（单链短时结果）。
- cuBLAS INT8 TN 对 NN：部分形状提升 1.75–3.40 倍；布局准备成本尚需单独计算。
- Bias → ReLU → Scale 三 Kernel 融合成一个 Kernel，64 MiB 形状约 2.99 倍，完整输出逐字节匹配。

M08-02：

- 30/30 完整输出验证通过。
- 热态寄存器 MMA：FP16 63.70 TFLOP/s、INT8 121.49 TOPS、INT4 244.29 TOPS。
- INT4 约为标称 260 TOPS 的 94%，但这是寄存器驻留的合成微基准，不是完整 GEMM 或模型推理速度，也不能直接称为 T4 的最终理论极限。
- 将动态转置计入后，INT8 TN 链相对 NN 仍取得约 1.44–3.13 倍的同卡收益，依赖矩阵形状。

证据：runs/M08-20261213-01/SUMMARY.md、runs/M08-20261213-02/SUMMARY.md

### 3.3 M09：访存、Shared Memory 与 LDSM

M09-01：

- 72/72 完整输出验证通过。
- Shared Memory stride 32 相比 stride 1 的依赖指针追逐延迟约 20.63 倍；stride 33 消除了理论上的 32 路 Bank Conflict。
- INT8 转置的 padding 布局在 2048×2048 形状达到约 4 倍于直接转置的逻辑带宽。
- LDSM compact / conflict 布局差异约 3.40 倍；但不能把全部差异都归因于某条指令。

M09-02：

- 34/34 完整输出验证通过。
- 将 padded transpose 计入 INT8 GEMM 链，2048³ 形状相对 NN 提升约 2.32 倍，相对旧的直接转置链提升约 1.32 倍。
- GPU 加载的 CUBIN SHA-256 已核对，LDSM→MMA 路径使用非均匀输入并通过完整数值检查。
- 真实 cuBLAS 内部 Kernel Dispatch 和动态硬件事务计数仍未完整采集。

证据：runs/M09-20261213-01/SUMMARY.md、runs/M09-20261213-02/SUMMARY.md

### 3.4 M10：Attention 与 Split-KV

- M10-01：CPU 预检完成，但第一次大载荷 RPC 调度阻塞；没有 GPU 结果，App 已停止并归档失败。
- M10-02：四路 T4，60/60 完整输出检查通过。
- M10-03：四路 T4，82/82 完整输出检查通过。
- 两轮成功实验共 142 条完整输出记录，CPU 参考输入和输出摘要一致。

关键发现：

- 初版 WMMA Prefill 在测试形状中普遍慢于 cuBLAS。
- 新版寄存器驻留 MMA 在 D64、Q=K=2048 的形状达到 0.43934 ms，相对 materialized cuBLAS 的 0.58032 ms 约 1.32 倍；D96 / D128 仍慢于 materialized 基线。
- GQA Decode、16K KV 长度下 Split32 在两轮不同 T4 上分别约 2.62 倍和 2.43 倍于各自同卡 materialized 基线。
- Split64 对 16K 仅有很小收益，却增加部分状态空间；目前保留 Split32 作为候选，不替换生产 PagedAttention。
- 目前没有成熟上游 FlashAttention / SDPA 的完整同卡资格对照，也没有真实模型 TTFT / TPOT 数据。

证据：runs/M10-20261213-02/SUMMARY.md、runs/M10-20261213-03/SUMMARY.md、skills/t4-optimization/references/modal-m10.md

### 3.5 M11：INT4 / W4A16 / W4A4 / 低秩补偿

上游源码已固定版本并审计：

- CUTLASS：SM75 的 m8n8k32 S4×S4→S32 Tensor Core Warp MMA。
- Nunchaku：FP16 W4A4 路径支持 SM75；BF16 路径要求 SM80；Group Size 64；低秩 Down Projection 与 Activation Quantization 融合。
- Marlin：本次检查的关键 Kernel 使用 Ampere 专有的 cp.async / m16n8k16 路径，不直接视为 T4 可用实现。

最终 M11-09 使用四个独立 T4 Worker 并行执行：

| 轨道 | 完整输出记录 |
|---|---:|
| W4A16 | 24 |
| W4A4 | 12 |
| Group64 Packing / Dequantization | 24 |
| Rank-32 低秩补偿 | 24 |
| **合计** | **84** |

84/84 记录均为 full_correct=true，无错误元素。Packing 使用逐字节完整校验，不需要 sampled_correct 字段。

性能筛选结果：

| 形状 M/N/K | W4A16 独立反量化 + cuBLAS | W4A16 融合 MMA 全链 |
|---|---:|---:|
| 16/128/1024 | 0.029076 ms | 0.014726 ms |
| 64/128/4096 | 0.029606 ms | 0.050048 ms |
| 256/256/4096 | 0.069116 ms | 0.234084 ms |

结论：

- W4A16 融合原型仅在小 M 形状有潜力；M64 / M256 明显落后于独立反量化 + cuBLAS。
- W4A4 数值正确，但激活量化开销明显；M256 计时波动较大，不声称稳定加速。
- 简单低秩融合在 M64 / M256 的执行时间明显变差；尚未复现 Nunchaku 完整的 Warp Fragment 和投影调度实现。
- M11 是合成算子机制实验，没有真实模型质量、端到端吞吐或生产推理资格结论。

M11-09 的原始本地进程退出码为 1，原因是旧验收程序错误要求所有行必须具有 sampled_correct=true，而 Packing 行只有 full_correct=true。这属于结果门禁缺陷，不是 GPU 数值失败。后续已修复统一验收逻辑，并保留原始退出码与 closeout 状态。

M11 九次尝试的资源估算合计约 $0.3277008，不是实际账单；实际账单没有从 Modal 账单接口取得。

证据：runs/M11-20261213-09/SUMMARY.md、skills/t4-optimization/references/modal-m11.md

## 4. M12：当前工作与阻塞

M12 的目标不是继续盲目写融合 Kernel，而是先使用真实模型的 Profiler 证据回答：

- 哪些 Kernel 占用了主要 GPU 时间？
- 是算力受限、显存带宽受限、访存不合并，还是 Launch / Scheduler 开销？
- GPU 是否处于稳定热态？频率、功耗、温度与利用率如何变化？
- 哪些算子之间存在可融合机会？融合会减少多少中间读写，又会增加多少寄存器、重算和同步？

M12-00 已完成：

- 从最新 129-cell AgentDock ML Lab Notebook 中通过 AST literal extraction 恢复 Phase20 源码 ZIP。
- ZIP 为 28,081 bytes，SHA-256 与记录值一致：b8f75ad6701690484b179a4e091348c9dec3be0197d082485a8a40305a23f322；15 个成员的 Manifest 已核验。
- 恢复 Phase14 vLLM Torch Profiler 实现，版本与 Phase20 的 vLLM 0.34.0 一致。
- Profiler 具备有界 start/stop、scheduler / runner / CUDAGraph 标注和保守的 CUDA Launch Correlation 分析。
- Phase20 逻辑测试 5/5、Telemetry Parser 自测通过、Profiler Observer / Analyzer 23/23、仓库测试 26/26、Skill 脚本测试 32/32，共 87 项 CPU 检查通过。
- Kaggle CLI 显示 Notebook COMPLETE，加速器配额显示已使用 0 秒、预留 0 秒。
- Modal 账户容器列表为空（报告生成时再次查询返回空列表）；本轮没有分配 GPU。

仍未解决：

1. 6 个 Phase20 原始 Evidence ZIP 未回收。Notebook 审计单元把它们写入 /tmp/agentdock-phase20，没有复制到 /kaggle/working；当前 Kaggle 输出只看到 agentdock-ml-lab.log。
2. Kaggle Active Events = 0 尚未独立观察，不能把 CLI 的 COMPLETE 当作完整资源释放证明。
3. Kaggle Official MCP 的 Notebook / Session 读取和输出接口被当前权限拒绝。
4. PC1 浏览器连接报 CDP_AMBIGUOUS，需要明确 CDP URL；PC2 AgentDock 节点离线。
5. Notebook 元数据是 CPU-only（enable_gpu=false），最后两个单元也验证了零个可见 GPU；这不是一次 T4 Profile 结果。

**M12-00 决策：不启动新的 T4 GPU 任务。** 先恢复六个 Evidence ZIP，或通过可验证的 Notebook / Browser 会话重新取得证据，并独立确认 Kaggle Active Events 状态。完成后按 PROFILE-PROTOCOL.md 运行有界单 T4 诊断，再根据热点选择一个融合方向。

证据：runs/M12-20261213-00/SUMMARY.md、m12_profile/phase20/、m12_profile/plugin/sm75_phase14_diag/

## 5. 架构、实验纪律与执行策略

### 5.1 唯一研究流程

真实模型 / 官方机制 → 固定上游 commit 与实际调用路径 → 解释瓶颈 → 最小对照实现 → CPU 门禁 → 单卡同机 ABBA → 保存原始数据与失败 → 链路验收 → 模型验收 → Kaggle 迁移

### 5.2 并行方式

- 独立算子族使用独立单卡 T4 Worker 并行，例如 W4A16、W4A4、Packing、低秩分支。
- 同一张卡上的候选与基线保持顺序 ABBA，不能让 A/B 同时竞争同一 GPU 后再宣称因果加速。
- GPU 开始运行前冻结代码、镜像、输入、参考结果、结果 Schema 和源代码 Hash；运行中不修改代码。
- 单个 Worker 失败时，只修复并重跑失败轨道；已通过轨道不重复运行。
- Worker 使用一个明确 Payload 对象传递，避免多组并行参数数组错位。
- Modal 二进制工件统一 Base64 传输，Worker 端解码后核对 SHA-256。
- CPU 预检必须完成编译、SASS 检查、spill 报告、参考程序、Fixture、RPC、序列化和结果门禁测试。

### 5.3 时间与预算原则

项目执行优先缩短 wall-clock time，而不是默认最小化 GPU 花费。用户已明确授权合理投入资源提升研究效率。

仍然必须：

- 估算资源成本和运行时长，但区分估算与实际账单。
- 限制单次 Worker 超时与并发数量。
- 不允许无界自动重试。
- 不部署持久 GPU 服务，不遗留运行容器。
- 每轮停止准确 App，并分别核验所属容器列表和账户级容器列表为空。
- 没有新的瓶颈假设，不启动无意义的 GPU 扫参。

### 5.4 当前核心代码

| 文件 / 目录 | 职责 |
|---|---|
| native_lab.py | CUDA Driver API / 原生基础设施 |
| sm75_lab.py | SM75 Kernel、CUBIN、Benchmark 共享设施 |
| memory_lab.py | M09 内存与 Fragment 机制 |
| attention_lab.py、kernels/attention.cu | M10 Attention |
| int4_lab.py、kernels/int4.cu | M11 INT4 / W4A16 / W4A4 |
| native_modal.py、modal_lab.py | Modal 执行 Adapter |
| record_run.py | 统一结果和资源释放验收 |
| run_modal.sh | 唯一 Modal 运行入口 |
| skills/t4-optimization/ | Agent Skill、决策和证据索引 |
| runs/ | 不可覆盖的实验原始记录 |

M12 当前新增恢复的 m12_profile/ 文件仍处于 Git 未跟踪状态，尚未完成源码审查和正式提交；不要把它们当作已发布的生产代码。

## 6. Skill 与同步状态

| 位置 | 当前状态 | 说明 |
|---|---|---|
| GitHub skills/t4-optimization/ | 已推送 | M11 并行研究、CPU 预检、Base64 工件、统一数值门禁、时间优先策略已入库 |
| CNB AgentDock Managed Skill | 已安装并读取验证 | t4-optimization，Skill 脚本测试 32/32 |
| ChatGPT 专用导入包 | 已生成，安装待确认 | t4-optimization.zip，31 个文件，88,645 bytes |
| ChatGPT 账户内 Skill | 未取得安装完成回执 | 需用户在 ChatGPT Skills 界面导入 ZIP；不能声称已自动替换 |

ChatGPT ZIP SHA-256：a5136955df79960b38099cb3e537da3f3382c4c06ac54a40d30eef017545aa83。

三个位置需要继续作为独立交付目标维护，不能把 GitHub 推送或 AgentDock 安装误认为 ChatGPT 账户也已自动更新。

## 7. 当前 Git / 发布状态

- 仓库：xiaoqianran/t4-optimization
- 分支：main
- 本次报告生成前本地 HEAD：1f41daa21ba56bf9cb15efbbdf6d571dda9a1724
- 报告生成前远程 origin/main 与该 HEAD 一致。
- 当时 Git 工作区存在以下未跟踪产物：
  - dist/：本次生成的 ChatGPT Skill ZIP。
  - m12_profile/：M12 恢复出的 Profiler / Phase20 源码。
  - m12_profile_modal.py：M12 Modal 执行草稿，尚未审查、提交或执行。
- 以上产物没有被自动加入历史提交；应分别审查后再决定是否提交。
- 研究路线图和原始实验索引位于 ROADMAP.md 与 runs/INDEX.md。

## 8. 下一步计划（按优先级）

### P0：解除 M12 前置阻塞

1. 恢复 Phase20 缺失的 6 个 Evidence ZIP，核对文件数量、SHA-256 和 Notebook Version。
2. 通过官方或浏览器会话独立观察 Kaggle Active Events；确认旧 Notebook / Session 没有仍在运行的 GPU 资源。
3. 修复 PC1 CDP 明确端点，或恢复其他可用会话读取路径；不要把权限错误当作空结果。
4. 审查 m12_profile/ 的来源、依赖、API 和测试；冻结可复现的 M12 Profile 版本。
5. 只有以上门禁通过后，才分配一张 Modal T4 做有界真实 Profiler 诊断。

### P1：完成真实热点归因

1. 收集 vLLM 0.34.0 的真实 Torch Profiler Trace、Kernel 时间、Launch Correlation、CUDAGraph 和 Scheduler 时间。
2. 采集 GPU 活跃频率、功耗、温度、显存与利用率，并将热态信息与 Profile 时间窗口对齐。
3. 计算 Roofline 所需的 FLOPs、逻辑/物理访存证据；无法取得硬件事务计数时明确标注估算。
4. 找到最主要的一个或两个瓶颈，再选择 RoPE+Attention、RMSNorm+Quant、Bias+Activation 或 Dequant+GEMM 其中真正有证据支持的方向。

### P2：融合与模型资格验收

1. 先做单算子同卡对照，量化减少的 Kernel Launch 和中间读写。
2. 同时检查寄存器、Shared Memory、Occupancy、额外重算和精度误差。
3. 只有算子级结果稳定后，才进入固定模型、固定输入的端到端测试。
4. 最后再决定是否迁移 Kaggle；Modal 与 Kaggle 必须分别建立同机基线，不能直接混比。

### P3：历史和 Skill 收尾

- 逐步恢复 M01–M06 历史 Notebook、数据和源码，不补造旧结果。
- 把 M12 Profile 的正式证据写入 runs/M12-<new-run-id>/，失败和成功均保留。
- 每轮更新 README / ROADMAP / runs index / Skill 决策，并按中文 Conventional Commits 分功能提交推送。
- 重新生成 ChatGPT Skill ZIP，并取得用户侧导入确认。

## 9. 结论

T4 的原生计算、布局、Shared Memory、Attention 和 INT4 机制已经有相当多真实单卡证据；其中 INT8 TN 布局、M09 padding、M10 长上下文 Split-KV 和 M11 的 W4A16 / W4A4 完整数值路径都值得保留。

但目前最缺的不是更多算子，而是**真实模型的热点归因和已验证机制到模型的闭环**。

因此下一阶段不应无差别地继续堆 Kernel。先完成 M12 的证据回收与 Profiler 资格门禁，再根据实际热点确定唯一优先优化方向。

## 2026-12-14 Addendum — M12-01 first NCU attempt

- Modal Profile: weizhiqianran. Run: M12-20261214-01. App: ap-AXt6cjAMOZX5qfG880dCbU. Exactly one Tesla T4 SM75 was allocated.
- The M12-05 20-file source archive was re-verified by byte count and SHA-256 before execution. CPU preflight passed with Python 3.12.15, Torch 2.14.0+cu130, vLLM 0.34.0 and Triton-Turing 3.8.0. The SM75 PTX canary compiled with 64 HMMA SASS lines, 26 registers and zero spill stores/loads. Phase20 assets: 60 files, 2,086,747,957 bytes; 21,934 rows; canonical input SHA-256 unchanged.
- CPU Trace attribution: 11,865/12,129 kernel events were uniquely phase-attributed; 264 events (197.515 ms GPU active-union) launched outside the 24 captured Phase14 annotation scopes. The diagnostic sink contains 122 scheduler steps, runner batches and execute records. The 24 Torch Profiler iterations and 122 diagnostic rows are different observation windows and must not be conflated.
- Trace-selected targets were Mixed CUTLASS GemmShape 128x128x64 (1,408 events; 1,594.110 ms cumulative kernel time) and Decode CUTLASS GemmShape 128x128x128 (1,536 events; 337.045 ms). The 400th trace invocation grids were [48,1,1] and [32,1,1].
- The fixed 384-request workload passed 384/384, producing 14,611 output tokens over 384 unique IDs. NCU metric query returned 448,212 bytes of T4 metric inventory. However, NCU reported "No kernels were profiled" and created no report. Root cause: the filter used Torch Profiler's GemmShape<128,...> spelling, while NCU demangled names include GemmShape<(int)128,...>. This is a filter mismatch, not a counter-permission failure. No measured DRAM bytes, hardware occupancy, tensor throughput or Roofline result is claimed.
- App stopped at 16:47:22+08:00. Owned and account-wide containers were empty; temporary Volume t4-m12-01-run was deleted; all 13 archived files passed manifest SHA-256/byte-count verification. Closeout release_verified=true. Estimated resource cost $0.481467; actual billing not retrieved.
- Corrective code adds shared escaped filter definitions and positive/negative tests in m12_profile/ncu_filter.py. Retry the same two trace-selected invocation-400 kernels only, under a new run ID. Preserve this first attempt unchanged as a failed filter run.
## 2026-12-14 Addendum — M12-02 NCU clock-control restriction

- Run M12-20261214-02 used the corrected escaped demangled-name regex. The NCU output matched the actual Mixed CUTLASS GemmShape<(int)128, (int)128, (int)64> invocation 400. This confirms the M12-01 name-filter defect is fixed.
- NCU then exited 9 before report creation. Exact stderr: "Failed to lock GPU clock frequencies!" The default NCU clock-control mode is base; Modal's serverless T4 does not allow this privileged frequency lock. Decode was not reached, no counters were collected and the 384-request workload was aborted before completion. This is a Modal clock-control restriction, not a filter or model error.
- Resource closeout passed at 17:07:39+08:00: App stopped, owned/account containers empty, temporary Volume deleted, 12/12 artifacts verified by manifest SHA-256/byte count. Estimated cost $0.481467; actual bill unknown.
- Next bounded attempt adds --clock-control none and --pipeline-boost-state dynamic to both CPU preflight and NCU profile. Clock state is dynamic; profile timing remains diagnostic only. No sweep, no production default change.
## 2026-12-14 Addendum — M12-03 NCU report and trace-joined shape analysis

- M12-20261214-03 successfully profiled both selected INT8 CUTLASS kernel variants on one Modal Tesla T4 SM75. NCU 2025.3.1 exited 0 and generated a 5,564,619-byte report (SHA-256 b32e1562f45d6fea4cc89258c4dabff8c033ac26d6c8121a74e9f9937b928df7). The first in-function raw CSV import used an unsupported --print-metric-name option; the unchanged report was imported successfully offline on a CPU-only Modal container using --import report.ncu-rep --page raw --csv.
- Fixed workload correctness: 384/384 valid requests, 384 unique IDs, 14,611 output tokens, canonical input hash unchanged. Dynamic clock mode (clock-control none, pipeline-boost-state dynamic) was required because Modal denies privileged GPU clock locking. NCU explicitly warned that frequencies were not fixed.
- NCU Mixed 128x128x64 launch: grid 1024, block 128, 254 registers/thread, 32.768 KiB shared memory/CTA, theoretical occupancy 25%, zero spill requests. NCU Decode 128x128x128 launch: grid 32, block 256, 253 registers/thread, 65.536 KiB shared memory/CTA, theoretical occupancy 25%, zero spill requests; 32 CTAs underfill the 40-SM T4.
- Independent M12-05 trace join maps 384 Mixed INT8 GEMM calls to 12 exact shapes: 41.977 TFLOP over 1,277,301.937 us = 32.86 TOPS aggregate; per-shape range 27.15–34.72 TOPS. Those calls account for 65.75% of CUTLASS kernel time and 47.92% of all GPU kernel active-union time. This is trace-derived throughput, not NCU replay timing.
- NCU SM/IMMA percent-of-peak values do not reconcile with the independent trace-derived TOPS in this dynamic-clock run; preserve them as raw diagnostics but do not use them alone for compute-vs-memory classification. This is not a full-model Roofline.
- App stopped; owned/account containers empty; temporary Volume deleted; all 16 archived Modal artifacts passed manifest byte-count/SHA-256 checks. Estimated resource cost $0.481467; actual billing not retrieved. See runs/M12-20261214-03/ANALYSIS.md, SUMMARY.md, ncu-metrics.json and final-summary.json.
- Next discriminator: a same-T4 cuBLAS INT8 control on five exact M/K/N shapes, with matched layout, accumulation/output semantics, warmup and clock/thermal sampling. No kernel candidate or production-default change until a reproducible gap is established.
