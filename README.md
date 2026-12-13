# T4 Optimization

SM75/Turing 专项研究：单卡同机对照、可复现微基准、原始证据及 Agent Skill。

- t4lab.py: 后端无关的六路 GPU 微基准。
- modal_lab.py: 一次性有界 Modal 实验，无部署、无自动重试。
- skills/t4-optimization/: 已有 Skill 快照。
- runs/: 结果及释放凭证。
- tests/: CPU 逻辑测试。

```sh
python -m unittest discover -s tests
python -m py_compile t4lab.py modal_lab.py
# 经授权且确认资源状态、价格后：
T4_LAB_IMAGE_ID=im-QufbPbkJiY57ZDfoZ6eG0O modal run modal_lab.py --run-id M07-001 --budget 0.25
# Kaggle 单张 T4:
python t4lab.py --track memory
```

微基准不能代替完整模型验收。原生 INT4、生产 paged KV 等尚需独立验证。费用为估算而非硬上限；实验后核实 App 停止与容器为零。
