# T4 Optimization

SM75/Turing 专项研究：单卡同机对照、可复现微基准、原始证据及 Agent Skill。

- t4lab.py: 后端无关的六路 GPU 微基准。
- modal_lab.py: 一次性有界 Modal 实验，CPU 依赖预检通过才分配 GPU，无部署、无自动重试。
- native_lab.py / native_modal.py: 轻量 CUDA Driver API / cuBLAS 原生后备探针，不依赖 PyTorch。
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
bash run_modal.sh M07-001 0.25 160
# 已验证原生 CUDA 镜像的两路轻量实验：
bash run_modal.sh M07-native 0.04 65 native_modal.py
# Kaggle 单张 T4:
python t4lab.py --track memory
```

微基准不能代替完整模型验收。原生 INT4、生产 paged KV 等尚需独立验证。费用为估算而非硬上限；实验后核实 App 停止与容器为零。

## 研究边界

默认使用固定标签 PyTorch 2.6.0/CUDA 12.4 镜像，先在无 GPU 的容器中校验 PyTorch、Triton 和 SM75 编译支持；可显式指定已验证的 T4_LAB_IMAGE_ID。六个方向各自单卡独立运行，同一方向内的候选和基线共用该卡。不同容器的结果不得直接作为严格 A/B。

本阶段仅为微基准筛选：采样正确性、CUDA Event 延迟、离散度与硬件标识。INT4 仅为未融合的 W4A16 解包参照，Split-KV 仅为数学参照，并非原生 INT4 Tensor Core 或生产 PagedAttention 算子。

每次实验保存 intent、preflight、partial、results、app-info 和 containers；只有 App 已停止且所属容器列表为空才能核销。预算参数是资源费用预测，并非 Modal 的硬消费上限。

镜像导入超时不代表 T4 不支持某算法。M07 首轮发现历史 CUDA 镜像缺少 PyTorch，第二轮标准 PyTorch 镜像导入在 160 秒内未完成；需核销该 App 和镜像构建容器后再尝试原生路径。
