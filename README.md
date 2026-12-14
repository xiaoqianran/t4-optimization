# T4 Optimization

SM75/Turing 专项研究：从上游源码与硬件机制出发，单卡同机对照、可复现微基准、原始证据及 Agent Skill。

[决策账本（续接先读）](ledger.md) · [研究进度总览](reports/T4-RESEARCH-STATUS-2026-12-13.md) · [研究路线图](ROADMAP.md) · [上游源码审计](research/upstreams.md) · [实验索引](runs/INDEX.md)

- ledger.md: 决策账本，单一续接入口。
- harness.py: 运行合同、生命周期状态与形状注册表的单一定义处。
- t4lab.py: 后端无关的六路 GPU 微基准。
- modal_lab.py: 一次性有界 Modal 实验，CPU 依赖预检通过才分配 GPU，无部署、无自动重试。
- native_lab.py / sm75_lab.py / memory_lab.py: 原生 CUDA Driver API、PTX、cuBLAS，机制实验不依赖 PyTorch。
- attention_lab.py / kernels/attention.cu / kernels/attention_ref.cpp: 原生 SM75 Attention 与独立 CPU 双精度参考。
- int4_lab.py / kernels/int4.cu / kernels/int4_ref.cpp: SM75 INT4、W4A16、W4A4 与 SVDQuant 低秩分支实验。
- native_modal.py: 共享 native suite 调度入口；M07–M11 复用，M11 四条独立轨道并行。
- record_run.py: 结果与释放核验，自动生成 closeout.json。
- run_modal.sh: 运行时限、App ID 捕获及独立停止核验。
- skills/t4-optimization/: 已有 Skill 快照。
- runs/: 结果及释放凭证。
- tests/: CPU 逻辑测试。

```sh
python -m unittest discover -s tests
python -m unittest discover -s skills/t4-optimization/scripts -p "test_*.py"
python -m py_compile t4lab.py modal_lab.py lab_config.py
bash -n run_modal.sh
# 经授权且确认资源状态、价格后：
bash run_modal.sh M07-001 0 160
# 已验证原生 CUDA 镜像的两路轻量实验：
bash run_modal.sh M07-native 0 65 native_modal.py m07
# M08 五路原生实验：
bash run_modal.sh M08-NEW 0 105 native_modal.py m08
# 热态 MMA 与动态转置：
bash run_modal.sh M08-HOT-NEW 0 105 native_modal.py m08h
# M09 bank, transpose, ldmatrix:
bash run_modal.sh M09-NEW 0 120 native_modal.py m09
# M09 完整计算链（CPU 端 ptxas/cuobjdump 门禁）：
bash run_modal.sh M09-CHAIN-NEW 0 120 native_modal.py m09c
# M10 Attention baseline / register MMA refinement:
bash run_modal.sh M10-NEW 0 150 native_modal.py m10
bash run_modal.sh M10-REFINE-NEW 0 150 native_modal.py m10r
# M11 INT4 / W4A16 / W4A4 / SVDQuant:
bash run_modal.sh M11-20261213-NEW 0 160 native_modal.py m11
# Kaggle 单张 T4:
python t4lab.py --track memory
```

微基准不能代替完整模型验收。原生 INT4/W4A16/W4A4 已有 M11 机制微基准，但真实模型质量和端到端收益仍需独立验证；生产 paged KV 仍需独立验证。项目执行优先缩短 wall-clock time，而非默认压低 GPU 花费。run_modal.sh 的预算参数为 0 时不启用估算费用门槛；仍记录费用估算、限制单次运行时长和并发数并禁止无界重试。正数才启用单次估算费用门槛。实验后必须核实 App 停止与账户容器为零。

## 研究边界

默认使用固定标签 PyTorch 2.6.0/CUDA 12.4 镜像，先在无 GPU 的容器中校验 PyTorch、Triton 和 SM75 编译支持；可显式指定已验证的 T4_LAB_IMAGE_ID。六个方向各自单卡独立运行，同一方向内的候选和基线共用该卡。不同容器的结果不得直接作为严格 A/B。

本阶段仅为微基准筛选：采样正确性、CUDA Event 延迟、离散度与硬件标识。M11 已有原生 INT4/W4A16/W4A4 机制微基准（84/84 全输出校验），但均为受控实验实现、非生产 dispatch 算子；Split-KV 仅为数学参照，并非生产 PagedAttention 算子。

每次实验保存 intent、preflight、partial、results、app-info 和 containers；只有 App 已停止、所属与账户容器列表均为空且临时 Volume 已核销才能核销。预算参数是资源费用预测，并非 Modal 的硬消费上限。

镜像导入超时不代表 T4 不支持某算法。M07 首轮发现历史 CUDA 镜像缺少 PyTorch，第二轮标准 PyTorch 镜像导入在 160 秒内未完成；需核销该 App 和镜像构建容器后再尝试原生路径。

M08 的 ABBA 仅为同卡短时机制筛选；完整输出校验仅限构造输入。独立热态重复、实际 kernel trace、动态布局准备成本和模型质量是进一步资格门禁。每次结束后更新实验索引、SUMMARY 和 skill 决策，中文 Conventional Commits 提交推送。

M10 uses small CPU reference executable + digest transfer, rather than large RPC reference arrays. CPU computes independent dense reference, GPU worker reconstructs and verifies hashes before timing. M10-01 dispatch stalled and was stopped; M10-02/03 completed 142 full-output checks. See run summaries for scoped decisions and rejected candidates.
## M12 NCU 定点（已完成，run M12-20261214-03）

新运行必须使用新的 run ID，例如：`bash run_modal.sh M12-YYYYMMDD-NEW 0 5400 m12_ncu_modal.py`（已完成的 run ID 不得重跑）。

先在 Modal CPU Function 中恢复固定 Phase20 输入、运行 SM75 编译门禁并核验 NCU CLI；只有 CPU 预检通过后才申请一张短时 T4。NCU 只捕获 Trace 中 Mixed GemmShape 128x128x64 与 Decode GemmShape 128x128x128 的第 400 次调用，不把诊断运行当作吞吐基线。实验结束由 run_modal.sh 独立核验 App、Container 和临时 Volume 释放。
