# M13 cuBLAS 精确形状判别（M13-20261214-02）

## 判定

**占用率假设成立（限大 M）**：主变体 TN algo99 在判别形状集上的
FLOP 加权聚合吞吐，四 lane 为 47.63 / 48.52 / 48.62 / 47.26 TOPS，
中位 **48.08 TOPS**，vs CUTLASS trace 推导 32.86 TOPS（1.46×）。
预注册阈值 ≥40 达成。写新 kernel 有实测依据。

## 关键结构：M 悬崖

| M | cuBLAS TN TOPS（中位） | CUTLASS trace TOPS | 比值 |
|---|---:|---:|---:|
| 8192 | 47.5–50.5 | 32.2–34.5 | **1.46–1.48×** |
| 4714 | 15.8–16.3 | 31.0–32.9 | 0.49–0.51× |
| 692 | 15.2–16.6 | 27.2–34.7 | 0.48–0.57× |
| 32 (decode) | 10.3 | 无 trace 对照 | — |
| 8 / 1 (decode) | 1.0 / 0.38 | 无 trace 对照 | — |

- cuBLAS 只在 M=8192（大 tile 整除）时跑到 47+ TOPS；M=4714/692 时
  只有约 16 TOPS，反被 CUTLASS 快约 2×。这是 dispatch/tile 对齐悬崖，
  不是硬件天花板。
- NN 布局全程约 17 TOPS（M=4714 时 status=15 不支持），证明布局决定
  dispatch；真实引擎的 TN 物理布局正是 cuBLAS 的快路径。
- TN algo99 与 TN 默认算法无差异（同一 dispatch）。
- trace 时间份额：M=8192 占 GEMM 时间 59.4%，4714 占 35.2%，692 占
  5.4%。若 M=8192 形状达到 cuBLAS 速度、其余不变，GEMM 总时间约降
  18.8%（推导估算，非实测；GEMM 约占 kernel 时间 72.9%）。

## 口径与限制

- cuBLAS 输出 int32、无缩放 epilogue；CUTLASS 路径含 TreeVisitor2x
  双缩放 epilogue 输出 fp16。对比对 cuBLAS 略有利，46% 差距远超
  epilogue 字节差量级，但候选 kernel 验收必须带 epilogue 同口径 A/B。
- 四 lane 并行复制，每 lane 本卡跑全矩阵；时钟动态（约 870–1575 MHz
  采样），lane 间聚合离散约 ±1.4%。
- 采样校验（每行至多 4096 点非均匀图案），非全输出校验。
- M13-20261214-01 首轮因缺 cuBLAS workspace 四 lane status=15 失败，
  证据已归档；本轮补 128MiB workspace 后 TN 全通。

## 下一步

候选方向按证据排序：(1) 大 M 形状的小 tile/低寄存器占用率 GEMM
（目标 M=8192 四形状，带缩放 epilogue）；(2) 或先验证 vLLM 是否可对
M=8192 形状 dispatch 到 cuBLAS INT8 + 独立缩放 epilogue 的组合路径
（不写 kernel 的路线）；(3) decode 小 M 的 grid underfill 另行处理，
cuBLAS 在小 M 同样弱（0.38–10.3 TOPS），不是现成答案。

资源：App 已停止，所属与账户容器均为空，release_verified=true，
164/164 行采样校验通过。估算成本约 $0.58（四卡并行上限估算），
实际账单未知。
