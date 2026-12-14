# M16 引擎 A/B/A 与形状普查（M16-20261214-04/05）

同会话 120s 热身 + A1/B/A2 各 60s，flag 文件切换大 M cuBLAS 组合分派。
结果：B/A tps = 1.0004，A/A spread 0.21%，零 invalid——但组合路径
**零调用**，B 窗口从未真正 engaging，这个 null 不是组合路径的判决。

形状普查（366,336 次 cutlass_scaled_mm 调用）揭示真因：
**95.8% 的 GEMM FLOPs 发生在 M=513–1024**（典型 M≈542–621，
493 个不同 M 值），M=8192 只占 1.4%。M12 trace 的大 M 形状来自
profiled finite 批次的 prefill chunk，不是连续热状态的常态。
cuBLAS 在这个 M 区间正处悬崖（约 14–16 TOPS），组合路径无从发挥。

结论：真正的优化目标是 **M≈600、任意 M** 的 INT8 GEMM。
该区间 CUTLASS 128x128+独立 epilogue 约 32.4 TOPS（M=692 实测），
小 tile 配置更差。下一步应在 M≈512–1024 任意形状上找候选
（split-K、stream-K、任意 M 谓词化 WMMA），而不是大 M 分派。

过程：插件签名/fullgraph/三维形状三轮失败后跑通（custom_op +
fake impl）；每轮 release 核验、容器为空，临时 Volume 归档后删除。
