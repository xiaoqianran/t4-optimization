# T4 Optimization 研究路线图

目标：理解 SM75 的真实边界，并将可复用的计算、访存、算法优化迁移到 Kaggle。不是收集速度截图，不是照搬第三方仓库，也不重复已失败的模型级扫参。

## 研究流程（唯一入口）

真实模型 / 官方机制 → 固定上游 commit 与实际调用路径 → 解释瓶颈 → 写最小对照 → CPU 门禁 → 单卡同机 ABBA → 保存原始数据及失败 → 通过后做链路和模型验收 → Kaggle 迁移。

每个课题必须回答：
1. 原始实现是什么，实际瓶颈或不兼容证据在哪里？
2. 修改的是计算、数据布局、访存、调度还是算法？源码文件、commit/diff 是什么？
3. 为什么预期更快；是否引入复制、重排、量化、同步或质量代价？
4. 同卡同精度/逻辑输入 A/B，数值/质量、时延、分布和实际 kernel 证据怎样？
5. 适用形状、失败条件和回退是什么？有无完整模型收益？

上游源码证据统一见 [research/upstreams.md](research/upstreams.md)。每轮原始数据统一见 [runs/INDEX.md](runs/INDEX.md)。不新增每轮独立运行框架。

## 研究矩阵

| 优先级 / ID | 机制与目标 | 具体实验和验收 | 现状 |
|---|---|---|---|
| P0 / M07 | 硬件画像 | GDDR6 有效访存、stride、cuBLAS 基线；记录频率、温度、算法 | Modal 已验证 native 18 条，历史 PyTorch 镜像失败保留 |
| P0 / M08 | Tensor Core 与布局 | SM75 FP16 m16n8k8、INT8 m8n8k16、INT4 m8n8k32；依赖链/独立累加；NN/TN 与融合 | Modal 48/48 完整输出校验，见 M08-01 |
| P0 / M08-H | 真正计算上限与适用边界 | 同卡热态、频率/功耗采样、原生 MMA vs CUTLASS；实际 SASS；TN 布局准备成本（动态 A 与静态权重区分） | M08-02 30/30，热态 63.70/121.49/244.29，含动态准备 1.44–3.13×；实际 kernel/SASS 与长时模型仍未资格验收 |
| P0 / M09 | 内存系统 | coalescing、缓存容量、shared memory bank conflict、swizzle、LDSM、vector load；仅有证据时比较布局 | M09-01/02 106/106，bank / padding / swizzle / LDSM；INT8 2048³ pad 链 2.32× NN，精确 CUBIN LDSM→MMA 通过；缓存/vector load 仍待验证 |
| P0 / M10 | Attention 算法 | 朴素 QK/softmax/PV vs tiled online softmax；标记 causal、mask、GQA、D=64/96/128、prefill 与 decode；区分输入输出精度 | M10-02/03 142/142；D64 2048 register MMA 1.32× cuBLAS，D96/D128 未胜；16K Decode Split32 2.43–2.62×；成熟上游与模型未资格验收 |
| P0 / M11 | 量化与 Linear | INT8/INT4 真实 GEMM/GEMV，CUTLASS/cuBLAS/Marlin；W4A16 vs W4A4，scale、packing、低秩和误差；逐段、整链、模型质量 | Modal T4 M11：84/84 完整输出检查；W4A16/W4A4/Pack/低秩机制微基准完成；未完成模型质量/端到端资格验收，见 skills/t4-optimization/references/modal-m11.md |
| P1 / M12 | Modal T4 真实模型 Trace / Roofline / Power Attribution → profile-guided kernel / scheduler optimization | 先固定 Phase20 模型与输入，在 Modal 单卡建立独立 A/A，再用 Phase14 Profiler、CUDA launch correlation、CUDAGraph 与遥测归因；仅按真实热点选择下一候选 | M12-05 已完成 Modal 单卡 A/A 与 Trace（2930.37/2905.62 output t/s，A/A 0.848%）；12,129 kernel events，92.59% phase-attributed。M12-03 完成两个真实 INT8 CUTLASS Kernel 的 NCU 采集、离线导入和 384 调用 Trace join：41.977 TFLOP / 1.2773s = 32.86 TOPS，12 个形状 27.15–34.72 TOPS。Decode launch 为 32 CTA / 40 SM；两者 occupancy 25%，无 spill。NCU 百分比计数器与 Trace TOPS 不一致且动态时钟，仅保留原始诊断，不据此判断算力/带宽瓶颈；未完成全模型 Roofline。下一步先做同卡、同形状、同语义、时钟采样的 cuBLAS INT8 对照，再决定是否开发候选。见 runs/M12-20261214-03/ANALYSIS.md 和 [Modal M12](skills/t4-optimization/references/modal-m12.md) |
| P1 / M13 | KV Cache / Paged / Split-KV | 不缓存 vs KV 复用；页表、不同页大小、cache traffic、长短序列；防止因隐藏 reformat 或重复 QKV 而虚高 | M06 历史待恢复；M13 需生产路径验证 |
| P1 / M14 | 编译器/执行 | Triton 官方与审计 fork，实际 PTX/SASS、寄存器、local memory、CUDA Graph、launch 与 stream | 历史 Kaggle 证据见 skill；当前 Modal 待独立验证 |
| P1 / M15 | 模型链与调度 | vLLM/SGLang/llama.cpp；实际 kernel dispatch；固定模型/数据/精度；TTFT、TPOT、tokens/s、p95、质量；Kaggle 双卡迁移 | 未验收新候选；已有 Phase20 作为历史基线 |
| P2 / M16 | 视觉和医学模型迁移 | MiniMax H3/扩散 DiT 或实际医学 AI 模型；先 profile，辨别 attention/MLP/VAE，针对瓶颈复用已资格算子 | 不把 LLM 成果直接套用；需模型授权、真实输入和质量门禁 |

历史 Modal M01–M06 原始档案未恢复；不要用相同 ID 重造历史数据。M08-H 即 M08-02，已进行同卡热态和动态准备筛选，不覆盖 M08-01。其他命名后续按机制而非仓库数量推进。

## 架构与门禁

- `native_lab.py`：共享 Driver API / M07 参考；`sm75_lab.py`：M08 机制验证，memory_lab.py：M09 内存与片上 fragment（含 INT8 转置链、LDSM→MMA）；后续按算子族增加少量模块而非每轮复制框架；`t4lab.py`：PyTorch 对照（真实兼容预检后运行）。
- `native_modal.py` / `modal_lab.py`：平台 adapter；`run_modal.sh`：唯一受限 Modal 入口，预检、一次性 App、有限并发、退出和独立释放；新实验扩展 suite，不复制调度器。Kaggle 直接运行后端无关代码，先建立同机新基线。
- `runs/<run-id>/`：intent（代码 SHA、镜像、资源、输入/候选）、preflight、原始 results、closeout、SUMMARY。原始数据不覆盖；中间 partial 只用于断点，最终等同结果时不重复提交。所有错误留档。实际账单与预测分开。
- `skills/t4-optimization/`：复用决策与跨平台操作规范；只记录已验证或明确标注的假设，链接本仓证据。路线图和源码审计以本仓为准，不维护多份相互冲突的表。
- CPU 测试只覆盖关键合同、packing、参考输入、结果/释放校验。GPU 实验优先实测相同输入，避免无限扩展泛化测试；单卡 A/B，不拿不同 GPU 绝对速率充当因果证明。微基准筛选阈值、重复稳定性和真实模型验收分层。无新的瓶颈假设不盲跑。
- 每轮数据、失败、更新决策和源码按中文 Conventional Commits 分功能提交并推送；不提交密钥、模型权重、第三方源码镜像或冗余大日志。不默认公开私有证据。保留已有稳定实现，候选未资格不改默认。
