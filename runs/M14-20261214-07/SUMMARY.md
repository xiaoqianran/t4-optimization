# M14 双轨并行总结（M14-20261214-03..07）

八张 T4 同时运行：A 轨四 lane 验证 cuBLAS+缩放 epilogue 组合路径，
B 轨四 lane 测小 tile WMMA GEMM 候选。同形状、同 oracle、同输出语义
（fp16 行主序、行 scale × 列 scale）。

## A 轨：组合路径成立（大 M）

- v1 epilogue 非合并写与 GEMM 等时；v2 smem tile 转置 epilogue 后，
  顺序组合在 M=8192 四形状 **36.6–46.3 TOPS，为 CUTLASS trace 的
  1.10–1.34×**（M14-05、M14-07 两轮复现）。
- N 分块双流流水线无收益：epilogue 带宽受限且与 GEMM 竞争 DRAM。
- M=4714/692 组合仍输（cuBLAS M 悬崖）。分派规则：大 tile 整除的 M
  走 cuBLAS 组合，其余走 CUTLASS。

## B 轨：小 tile 候选未达标

- WMMA 候选寄存器 69–90/线程（CUTLASS 254）、零 spill；v2 双缓冲
  BK64 后最佳 128x64 为 **23.7 TOPS，仍为 CUTLASS 的 0.74×**。
- 低寄存器/高占用率不是充分条件，WMMA smem 加载路径是瓶颈。
- CUTLASS 库配置扫参：RowMajor A / ColumnMajor B / RowMajor C int32
  在 SM75 s8 下无 Params（不支持的布局组合），需先探明可实例化的
  布局族再谈计时。

## 过程证据

- CPU 预检在 GPU 分配前拦截三次编译错误（M14-01/02/04），零 GPU 成本。
- 每轮 release_verified=true、账户容器为空；M14-07 共 208/208 行
  采样校验通过。估算成本为八卡上限估算，实际账单未知。
