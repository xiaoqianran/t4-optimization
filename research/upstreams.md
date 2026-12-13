# 上游源码审计

2026-12-13：8 个项目已检查指定 commit 的实际源码，另一个仓库读取失败。以下是源码机制、可见修改与待验证假设；没有下载权重、执行上游安装脚本或将作者宣传性能当作本仓实测。非完整历史审计，未取得上游原始基线时，明确标为源码结构对照。

## 1. FlashAttention-Turing（SM75 的计算与片上布局）

- [ssiu/flash-attention-turing@9ef98fc](https://github.com/ssiu/flash-attention-turing/tree/9ef98fcb506bb1e2fe3cece50935e2935bf6b124)：[kernel_traits.h:22–30](https://github.com/ssiu/flash-attention-turing/blob/9ef98fcb506bb1e2fe3cece50935e2935bf6b124/csrc/flash_attn/src/kernel_traits.h#L22-L30) 用 CuTe 的 SM75 16×8×8 FP16→FP32 MMA atom 和不同 LDSM copy atom；[flash_fwd_kernel.h:223–301](https://github.com/ssiu/flash-attention-turing/blob/9ef98fcb506bb1e2fe3cece50935e2935bf6b124/csrc/flash_attn/src/flash_fwd_kernel.h#L223-L301) 根据实际序列与 causal mask 决定 tile；[QK/PV 循环](https://github.com/ssiu/flash-attention-turing/blob/9ef98fcb506bb1e2fe3cece50935e2935bf6b124/csrc/flash_attn/src/flash_fwd_kernel.h#L481-L610) 不走朴素完整 scores 矩阵。
- 实际历史 diff：[2026-09-14 head_dim=96 支持](https://github.com/ssiu/flash-attention-turing/commit/9ef98fcb506bb1e2fe3cece50935e2935bf6b124)。原 QK/V shared atom 为 16×64、swizzle<3,3,3>；D=96 新增 8×32、swizzle<2,3,3> 分支，global copy 线程布局由 32×8 变成 64×4，反向 MMA tile 也改变。问题是 head_dim=96 对原 tile/layout 适配；该 diff 是支持新形状的证据，不是其性能提升的证明。
- 待测：M09 bank conflict、LDSM 与布局的独立实验；M10 按 D=64/96/128、causal/GQA/varlen 比较正确性及带宽，不假定所有 KV-cache 接口已支持。M08 已独立验证 SM75 原生 MMA 形状。
- 另一个实现：[JohnScheuer/flash-attention-sm75@e2d4fb2](https://github.com/JohnScheuer/flash-attention-sm75/tree/e2d4fb2b61605a276563c8fafb665f1deb8d1298)。[naive_attention.cu](https://github.com/JohnScheuer/flash-attention-sm75/blob/e2d4fb2b61605a276563c8fafb665f1deb8d1298/src/kernels/naive_attention.cu#L130-L164) 有独立 softmax kernel 和 workspace；[flash_attention_forward.cu:248–263](https://github.com/JohnScheuer/flash-attention-sm75/blob/e2d4fb2b61605a276563c8fafb665f1deb8d1298/src/kernels/flash_attention_forward.cu#L248-L263) shared Q/K → WMMA QK，[751–768](https://github.com/JohnScheuer/flash-attention-sm75/blob/e2d4fb2b61605a276563c8fafb665f1deb8d1298/src/kernels/flash_attention_forward.cu#L751-L768) WMMA PV。可以从同仓朴素/WMMA 变体做逐项消融，避免将 WMMA 与 Online Softmax 的收益混为一谈。该核心源文件初始提交为 86fb538，未假装有外部历史 diff。

## 2. RoPE + Attention（融合而非改变权重）

[BhoumikPatidar/flash_attn_turing@448184e](https://github.com/BhoumikPatidar/flash_attn_turing/tree/448184ef9e60daf1149d72042c013ac3ecf18ca3)：
[1D RoPE 参考和内循环](https://github.com/BhoumikPatidar/flash_attn_turing/blob/448184ef9e60daf1149d72042c013ac3ecf18ca3/kernels/flash_attn_rope.py#L80-L190) 从独立 PyTorch rotation 改为 Q 的两半与 tile 内 K rotation，再以两个 dot 相加；[wrapper](https://github.com/BhoumikPatidar/flash_attn_turing/blob/448184ef9e60daf1149d72042c013ac3ecf18ca3/kernels/flash_attn_rope.py#L430-L479) 描述原先 separate RoPE + FA2；[2D RoPE](https://github.com/BhoumikPatidar/flash_attn_turing/blob/448184ef9e60daf1149d72042c013ac3ecf18ca3/kernels/flash_attn_rope_2d.py) 采用轴向四分量。减少 Q_rot/K_rot 全局写回和再读，但不同 CTA 可能重复 rotation，需计入寄存器压力和实际 cos/sin 访问。初始提交 82fb1e4；不将源文件示例当实测。
M08 验证最小精确值三算子融合，M12 再用真实 RoPE 和 Attention 输入做端到端消融。

## 3. SageAttention-Turing（精度 + 动态 dispatch）

[netrunner-exe/SageAttention-Turing@7f4d90a](https://github.com/netrunner-exe/SageAttention-Turing/tree/7f4d90a39e8c263390bbdf4986aab4d787dcd0a1) 是 1506086927/SageAttention2_Optimized_Test 的 fork。
- 实际 diff：[2026-11-10 dispatch 修改](https://github.com/netrunner-exe/SageAttention-Turing/commit/7f4d90a39e8c263390bbdf4986aab4d787dcd0a1)。之前用 max(q_len, kv_len) < 1024 判短并选 sm75_short；新实现用 min 长度、默认阈值 1024（环境变量可配置），短或 cross-attention 走 torch SDPA，return_lse 例外保留长路径。作者源码说明短序列 INT8 开销可能超过收益，不是 INT8 永远更快。
- [core.py:125–152](https://github.com/netrunner-exe/SageAttention-Turing/blob/7f4d90a39e8c263390bbdf4986aab4d787dcd0a1/sageattention/core.py#L125-L152) 真实分发长路径到 sageattn_qk_int8_pv_fp16_cuda；[228–237](https://github.com/netrunner-exe/SageAttention-Turing/blob/7f4d90a39e8c263390bbdf4986aab4d787dcd0a1/sageattention/core.py#L228-L237) 存在 Q/K block quantization 和 causal/noncausal 路径。
- 重要反例：[Triton per-block:29–56](https://github.com/netrunner-exe/SageAttention-Turing/blob/7f4d90a39e8c263390bbdf4986aab4d787dcd0a1/sageattention/triton/attn_qk_int8_per_block.py#L29-L56) 的直接整数 dot 被注释，实际先反量化为 FP16 再 dot。不能凭文件名或 API 名断言走了 IMMA；这是不同路径，不能误指长 CUDA path 也如此。
- 实验：M10/M11 对称短序列及 q_len=1 长 KV 解码、量化开销、误差/相似度、实际 PTX/SASS 与真实模型质量。阈值必须按本机和工作负载复测。

## 4. Nunchaku（整条低比特 Linear 链）

[nunchux-ai/nunchaku@302e0e9](https://github.com/nunchux-ai/nunchaku/tree/302e0e97024ebd68688fe890e5df83731edf7b54)：
[linear.py](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/nunchaku/models/linear.py#L13-L59) 替代普通 Linear，存储 packed W4、分组 scale、FP16/BF16 low-rank 投影；[quantize.py:11–81](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/nunchaku/ops/quantize.py#L11-L81) 一次算子量化激活并计算低秩 down 投影；[gemm.py:12–64](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/nunchaku/ops/gemm.py#L12-L64) W4A4 GEMM 支持融合低秩与后续操作。
- 核心实证：[mma.cuh:67–153](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/zgemm/mma.cuh#L67-L153) 按 `__CUDA_ARCH__ >= 800` 分支选择较大 MMA，较早架构通过多个 m16n8k8 FP16 或 m8n8k16/32 整数 MMA 组合。M08 独立测试了这些 SM75 tile；这才是底层兼容的实证路径。README 2026-01-12 声称 20 系 INT4 支持，但不能据此承诺所有 T4 模型、wheel 或 NVFP4 可运行。
- SVDQuant 改变权重表示，需要兼容量化检查点及质量验收，非普通 FP16 权重无损替换。M11 先拆分 packing/scale/MMA/低秩，比较 W4A16 与 W4A4，再实际模型。暂不移植全部上游引擎。

## 5. 小型引擎、教学代码与服务评估

| 项目固定版本 | 原始问题、真实实现 | 应用与限制 |
|---|---|---|
| [nano-llm-inference@029d209](https://github.com/Tech-GabrielLima/nano-llm-inference/tree/029d2098bfef513e4d5db1b6c16698903fd48a23) | [attention.py](https://github.com/Tech-GabrielLima/nano-llm-inference/blob/029d2098bfef513e4d5db1b6c16698903fd48a23/nanollm/attention.py) 朴素 vs online-softmax；[quant.py:38–65](https://github.com/Tech-GabrielLima/nano-llm-inference/blob/029d2098bfef513e4d5db1b6c16698903fd48a23/nanollm/quant.py#L38-L65) 真实 nibble packing 和反量化；README 明确 GPT-2 KV-cache 加速是 CPU NumPy，独立 T4 测试并不总胜 SDPA/cuBLAS | M13 KV 缓存，M11 融合反量化。必须区分 CPU 加速与 GPU 算子，不复制宣传倍数 |
| [triton-kernel-lab@1ba94a8](https://github.com/varad-more/triton-kernel-lab-for-llm-inference/tree/1ba94a878dcc8534fd876f12db67ff14dee4b470) | [flash_attention.py:62–100](https://github.com/varad-more/triton-kernel-lab-for-llm-inference/blob/1ba94a878dcc8534fd876f12db67ff14dee4b470/src/triton_llm_kernels/kernels/flash_attention.py#L62-L100) 在线 max/denominator/acc；[paged_attention_toy.py:33–81](https://github.com/varad-more/triton-kernel-lab-for-llm-inference/blob/1ba94a878dcc8534fd876f12db67ff14dee4b470/src/triton_llm_kernels/kernels/paged_attention_toy.py#L33-L81) 页表索引与单 query attention | M10/M13 小规模教学对照；toy context 上限 2048，不能当生产 PagedAttention |
| [llm-inference-engine](https://github.com/shlokkvaishnav/llm-inference-engine) | 仓库 API 读取失败，未取得源码或 commit | 未核验，不做归因；以可访问 vLLM/PagedAttention 参考替代 |
| [llm-serving-bench@b827bdf](https://github.com/Nirmitdagli/llm-serving-bench/tree/b827bdf432755bafc955c90788015619a7f82728) | [bench.py:38–50](https://github.com/Nirmitdagli/llm-serving-bench/blob/b827bdf432755bafc955c90788015619a7f82728/bench.py#L38-L50) 区分 TTFT/TPOT；[162–182](https://github.com/Nirmitdagli/llm-serving-bench/blob/b827bdf432755bafc955c90788015619a7f82728/bench.py#L162-L182) 吞吐/分位数 | M15 服务级验证，不是加速 kernel；需要固定真实输出和质量 |

## 6. 官方硬件与 API 依据

- [NVIDIA PTX ISA: mma 指令](https://docs.nvidia.com/cuda/archive/11.7.1/parallel-thread-execution/index.html)：SM75 使用 m16n8k8 FP16、m8n8k16 S8、m8n8k32 S4。不同 warp fragment 是不同数据类型和布局，不可简单替换更大 Ampere tile。
- [cuBLAS 12.2: IMMA regular ordering](https://docs.nvidia.com/cuda/archive/12.2.0/cublas/)：regular ordering 的 IMMA 路径要求 TN 布局和对齐/leading dimensions；M08 验证 NN→TN 在相同逻辑输入时的收益，仍需 profiler 证实所选内部 kernel，并衡量输入布局准备代价。
- 不直接复制第三方源码；若后续移植，先记录许可证、来源、版本和变更范围。

## M09 机制复现
在 [M09-01](../runs/M09-20261213-01/SUMMARY.md) 中以固定共享内存容量的依赖加载验证了 bank conflict；用实际字节转置验证 padding/XOR 的代价与适用范围；用 SM75 LDSM x1/x2/x4 与 trans fragment 校验隔离 layout。CPU ptxas/cuobjdump 确认离线 SASS 含 LDSM，尚不等同真实 JIT trace。NVIDIA [共享内存 Bank](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks) 和 [PTX ldmatrix](https://docs.nvidia.com/cuda/archive/11.2.0/parallel-thread-execution/index.html) 是直接依据；ssiu D96 swizzle 属真实上游例子，但此处未运行该项目。

## M10 机制复现
[FlashAttention 原论文](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html) 的在线归一化机制在本仓以独立 native CUDA reference 实现；非上游代码移植。M10-02/03 对照 cuBLAS、WMMA 和显式 SM75 m16n8k8、LDSM.trans 与寄存器累加，验证完整非均匀输入；D64 2048 单形状胜出、D96/D128 未胜。实际源码、数值和硬件限制见 runs/M10-20261213-03/SUMMARY.md。Decode 对照 Split-KV 8/16/32/64，保留 32 作为长上下文筛选候选，暂不替换生产 PagedAttention。


## 7. T4 INT4 / SVDQuant / W4A16 源码审计（M11）

固定提交与实际机制：

- [NVIDIA/CUTLASS@4c30781](https://github.com/NVIDIA/cutlass/tree/4c307811cae344367ea98073ae871383bc20cc75)：[include/cutlass/arch/mma_sm75.h:454–511](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/arch/mma_sm75.h#L454-L511) 明确实现 m8n8k32 的 S4×S4→S32 Warp MMA；这是 Turing 的真实 Tensor Core 路径，不是把 Ampere kernel 改 target 字符串。CUTLASS 2.x 有 SM75 S4 TensorOp GEMM 测试，需按实际形状/布局选取。
- [nunchaku-ai/nunchaku@302e0e9](https://github.com/nunchaku-ai/nunchaku/tree/302e0e97024ebd68688fe890e5df83731edf7b54)：[mma.cuh:108–172](https://github.com/nunchaku-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/zgemm/mma.cuh#L108-L172) 的 mma_m16n8kx_s32common 对 S4/U4 设 K=64；SM80+ 使用 m16n8k64，较早架构将其拆成四条 m8n8k32。 [gemm_base.cuh:29–53](https://github.com/nunchaku-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/zgemm/gemm_base.cuh#L29-L53) 使用 BLOCK_M=256、BLOCK_N=128、INSN_K=64；[gemm_w4a4.cuh:525–689](https://github.com/nunchaku-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/zgemm/gemm_w4a4.cuh#L525-L689) 对 FP16 activation/weight 以每 64 元素一组求 max、scale=max/7、量化到 signed int4 并重排 MMA fragment。 [1046–1094](https://github.com/nunchaku-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/zgemm/gemm_w4a4.cuh#L1046-L1094) 真实 kernel 标注 FP16 MIN_ARCH=750、BF16 MIN_ARCH=800；FASTER_I2F 仅 SM75 可选，源注释明确提示某些情况下可能错误，不能未经数值门禁启用。 FP4 gemm_w4a4_fp4_kernel MIN_ARCH=1200，绝非 T4 INT4 路径。
- [nunchaku linear.py](https://github.com/nunchaku-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/nunchaku/models/linear.py#L13-L65) 将 INT4 group_size=64、packed qweight、scales、smooth_factor、proj_down/proj_up 作为 SVDQW4A4Linear 状态；[191–218](https://github.com/nunchaku-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/nunchaku/models/linear.py#L191-L218) 的 activation quantize 调用 svdq_quantize_w4a4_act_fuse_lora_cuda，即量化与低秩 Down Projection 同一入口；forward_quant 再进入 W4A4 GEMM，低秩 Up/其它 epilogue 由 GEMM launch 层组合。它不只是一个裸 INT4 MMA。
- [Nunchaku README method](https://github.com/nunchaku-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/README.md#L63-L75) 描述 SVDQuant 吸收权重/激活 outlier 的低秩分支；工程报告中将论文原理、作者端到端数据和本仓独立算子测试严格分开。 [AWQ dequantize.cuh](https://github.com/nunchaku-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/awq/dequantize.cuh#L17-L75) 展示 S4 nibble 到 FP16x2 的 inline PTX 转换，可作 W4A16 unpack/dequant 的源码参考。
- [IST-DASLab/Marlin@1f25790](https://github.com/IST-DASLab/marlin/tree/1f25790bdd49fba53106164a24666dade68d7c90)：[marlin_cuda_kernel.cu:54–103](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu#L54-L103) 采用 cp.async 和 m16n8k16 FP16 MMA；这不是 SM75 的 INT4 MMA 路径（cp.async/该 MMA shape 是 SM80 机制），本轮不把 Marlin 标为 T4 可用候选。它的 [dequant:128–157](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu#L128-L157) 仍可学习 LOP3 nibble unpack + FP16x2 scale 融合思路。

M11 本仓复现范围：以 CUTLASS/PTX SM75 指令作为硬件边界；W4A16 使用 groupwise INT4 weight dequant+FP16 MMA；W4A4 使用 per-row/per-output-channel group64 activation/weight quantize+INT4 MMA；SVDQuant 用 activation quantize + low-rank down/up 组合验证融合收益。此阶段不是完整 Nunchaku 移植，也不改 Kaggle/模型默认。
