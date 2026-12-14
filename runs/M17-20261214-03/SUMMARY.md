# M17 M≈600 三轨猎手结论

真实任意 M（542–621）形状，8 卡并行，1280 行全正确：
- CUTLASS 128x128 + 独立 tiled epilogue：36.6–46.0 TOPS，
  约为引擎融合路径 32.86 的 1.12×，全形状第一。
- cuBLAS 填充 M 到 64 的组合：32.3–44.2 TOPS，第二。
  不填充的 cuBLAS 在任意 M 只有 16–18（M%32==0 才快，
  真实负载仅 4.4% FLOPs 对齐）。
- split-K CUTLASS 修正后正确但 1.2 TOPS，死。
- 谓词化 WMMA 20–26 TOPS，未达标。
下一步：填充 cuBLAS 组合进引擎同会话 A/B（插件已有 cuBLAS+
epilogue，改分派条件与填充）；CUTLASS 独立 epilogue 需在插件内
编译候选库，作为第二候选。
