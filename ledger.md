# 决策账本（单一续接入口）

续接本项目先读这一份。其他文档（README、ROADMAP、状态报告、skill references）
只保留指针或历史证据；与本账本冲突时以本账本和 `runs/` 原始证据为准。
数字只记录已核实结果，提案与实测分开写。

## 当前状态（2026-12-14）

- 目标：Hy-MT3 W8A8 + vLLM 在 T4/SM75 上更快。Kaggle 双卡热态基线约
  5298 t/s（目标 6000 未达）；Modal 单卡 A/A 2930.37 / 2905.62 t/s 已合格。
- M12 trace 归因完成：真实引擎成本由 INT8 CUTLASS GEMM 主导（按名约占
  kernel 时间 72.9%），trace join 精确形状推导约 32.86 TOPS（子集均值，
  选择机制见 runs/M12-20261214-03/SUMMARY.md）。
- M12 NCU 定点完成（run `M12-20261214-03`，status partial 仅因 NCU
  `--import --page raw` 参数缺陷，报告与计数器完整）：两个 CUTLASS GEMM
  均为 254 寄存器/线程、25% 理论占用率，DRAM 约 104/121 GB/s，
  decode grid 32 在 40 SM 上 underfill。瓶颈指向占用率/延迟而非带宽，
  此为计数器推断，未经候选实测。
- P0 门禁修复已推送（86b955a）：预算/WALL/Volume 删除/App ID 全部
  fail-closed，NCU 分析器必填计数器与 tile 集合校验，import 失败降级
  partial，CPU 预检含 import 参数探针，input hash 完整并入 gate。
- 瘦身重构进行中：合同与生命周期收敛到 `harness.py`，形状注册表与
  dispatch 守卫同处；不建插件框架，不动 `runs/` 证据。

## 已定决策（勿重跑）

- 编译器：固定审计版 Triton-Turing，隔离缓存。
- 引擎默认：W8A8 一卡一副本、原始 TRITON_ATTN、256 active sequences、
  token budget 8192、memory .60、prefix cache 关。
- GEMM：CUTLASS 为基线；Phase 10–13 的融合/GEMM 扫参已证伪，
  无新实测机制不得重扫。cadence2、graph1024 不重跑。
- 预算：0 = 显式无上限策略；正数才启用估算门槛。nan/inf 一律拒绝。
- 编号：完整 run ID（如 `M12-20261214-03`）指一次运行；阶段名另起
  （profile / ncu / acceptance），禁止三义编号。

## 下一步（按优先级）

1. **M13–M16 已完成，目标形状已更正**：大 M cuBLAS 组合 1.10–1.34×
   胜 CUTLASS，但引擎形状普查显示 95.8% GEMM FLOPs 在 M=513–1024
   （典型约 600），大 M 分派在连续热状态零调用。CUTLASS 配置扫参
   最佳 64x256 仅 0.96–1.09×。M17 已完成：CUTLASS 128x128+独立 epilogue 36.6–46 TOPS
   （约 1.12× 引擎融合），填充 cuBLAS 组合第二。下一步：填充组合
   进引擎 A/B，再做 CUTLASS 独立 epilogue 插件候选。
2. trace join 子集选择机制声明与防双计（analysis 修正，纯 CPU）。
3. 台账传播：operator-registry、状态报告正文与本账本对齐。

## 证据入口

- 实验索引：`runs/INDEX.md`
- M12 NCU：`runs/M12-20261214-03/SUMMARY.md`、`ANALYSIS.md`
- 历史决策细节：`skills/t4-optimization/references/decisions.md`
  （2026-12-14 前的记录；其 M12 前沿描述已被本账本取代）
- 合同与形状：`harness.py`；预算/预检合同：`lab_config.py`
