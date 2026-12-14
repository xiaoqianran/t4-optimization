# M18 填充 cuBLAS 组合引擎 A/B：B 窗口半速

同会话 A/B/A，A/A 偏差 0.55%，B/A tps = 0.475，零 invalid，
组合路径 35,443 次调用。微基准 34 TOPS 的组合在引擎里半速。
epilogue stream 修正（M18-01→04）无变化，排除 default stream 同步。
嫌疑：逐调用 Python/custom_op 开销、a/out 两次拷贝、cuBLAS 在
引擎上下文的算法选择。下一步先给插件加逐段计时再下结论，
不要盲改。CUTLASS 独立 epilogue 候选（微基准第一）尚未进引擎。
