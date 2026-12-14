# 历史代码边界

以下代码是历史阶段的证据实现，保留原地以免破坏已归档 run 的复现路径，
但新代码不得新增对它们的依赖；需要的常量与函数应提取到 `harness.py`。

- `m12_profile/phase20/`：Kaggle Phase20 热态协议实现。M12 主链路仍经
  `prepare19`/`hot20` 恢复固定输入（EXPECTED 哈希已同步到
  `harness.EXPECTED_INPUT_SHA256`），迁移需一次 GPU 验收，暂缓。
- `m12_profile/plugin/`：Phase14 诊断 monkey-patch，仅诊断用途，
  不得进入生产路径；其热路径抛错与写放大问题见 2026-12-14 审查。
- `skills/t4-optimization/references/` 中与 `ledger.md` 重复的决策复述：
  以账本为准，references 保留历史细节。
