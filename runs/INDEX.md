# 实验索引

所有数据为对应 run ID 的原始证据，不覆盖历史。详见各 run 的 intent、results、release 文件和 SUMMARY。

| Run ID | 实验 | 结果 | 资源 |
|---|---|---|---|
| [M07-20261213-01](M07-20261213-01/) | 六路 PyTorch | 镜像缺 torch，0 条性能 | 已停止，容器 0 |
| [M07-20261213-02](M07-20261213-02/) | PyTorch 镜像 | 构建超时，未创建 GPU Function | 构建容器显式停止后核销 |
| [M07-20261213-03](M07-20261213-03/) | 原生 CPU 预检 | 打包遗漏，无 GPU 调用 | 已停止，容器 0 |
| [M07-20261213-04](M07-20261213-04/SUMMARY.md) | 两路 native | 18 条抽样数值通过 | 已停止，容器 0 |
| [M08-20261213-01](M08-20261213-01/SUMMARY.md) | 五路 native，ABBA | 48/48 完整输出；INT8 TN 最高 3.40×，64 MiB 三算子融合 2.99× | 已停止，容器 0 |

| [M08-20261213-02](M08-20261213-02/SUMMARY.md) | 四路热态与动态布局 | 30/30；FP16/INT8/INT4 热态 63.70/121.49/244.29；TN+copy 1.44–3.13× | 已停止，容器 0 |

| [M09-20261213-01](M09-20261213-01/SUMMARY.md) | 四路共享内存、转置与 LDSM | 72/72；stride32 vs 1 ~20.6×；INT8 pad 最高 4.00×；LDSM 布局 ~3.39× | 已停止，容器 0 |

| [M09-20261213-02](M09-20261213-02/SUMMARY.md) | 四路 INT8 布局链与 LDSM MMA | 34/34；2048³ 含 pad 转置 2.32× NN、1.32× 旧转置链；LDSM+MMA CUBIN 校验 | 已停止，容器 0 |

| [M10-20261213-01](M10-20261213-01/SUMMARY.md) | CPU 预检通过，调度阻塞 | 0 GPU 结果，取消归档 | 已停止，容器 0 |
| [M10-20261213-02](M10-20261213-02/SUMMARY.md) | 四路 Attention | 60/60；WMMA prefill 慢于 cuBLAS，16K GQA Split32 2.62× | 已停止，容器 0 |

| [M10-20261213-03](M10-20261213-03/SUMMARY.md) | 寄存器 MMA 与 Decode 分片复测 | 82/82；D64 2048 prefill 1.32× cuBLAS；16K Split32 2.43×，Split64 无明显增益 | 已停止，容器 0 |

历史 M01–M06 尚无本仓原始档案；仅按已记录的历史状态引用，不补造实验。


## M11 — INT4 / W4A16 / W4A4 / low-rank compensation

| Run ID | Experiment | Result | Resource |
|---|---|---|---|
| [M11-20261213-01](M11-20261213-01/) | Four-lane first attempt | RPC binary list serialization failed before kernels | App stopped; account containers empty |
| [M11-20261213-02](M11-20261213-02/) | Four-lane retry | Nested RPC list/dict serialization failed before kernels | App stopped; account containers empty |
| [M11-20261213-03](M11-20261213-03/) | Single-lane dispatch debug | M11 CPU artifacts not routed; no valid result | App stopped; account containers empty |
| [M11-20261213-04](M11-20261213-04/) | Single-lane dispatch debug | M11 CPU artifacts not routed; no valid result | App stopped; account containers empty |
| [M11-20261213-05](M11-20261213-05/) | Binary transport debug | Worker received dictionary where executable bytes were expected | App stopped; account containers empty |
| [M11-20261213-06](M11-20261213-06/) | Binary transport debug | Same RPC serialization defect retained | App stopped; account containers empty |
| [M11-20261213-07](M11-20261213-07/) | Explicit payload dispatch | Result assembly duplicate full_correct field | App stopped; account containers empty |
| [M11-20261213-08](M11-20261213-08/) | Single-lane W4A16 | 24/24 full-output checks; microbench complete | App stopped; account containers empty |
| [M11-20261213-09](M11-20261213-09/) | Four-lane parallel low-bit batch | 84/84 full-output checks; result-complete, entrypoint gate error preserved in closeout | App stopped; owned and account-wide containers empty |

See the immutable source hashes, SASS evidence, timing tables, conclusions and lessons in [Modal M11 Skill reference](../skills/t4-optimization/references/modal-m11.md).


## M12-00 — Hot-state trace / Roofline / power attribution preflight

| Run ID | Experiment | Result | Resource |
|---|---|---|---|
| [M12-20261213-00](M12-20261213-00/SUMMARY.md) | Phase20 archive reconciliation + Phase14 vLLM Torch Profiler CPU preflight | 87 CPU checks passed; Phase20 source ZIP recovered with exact SHA-256; six raw Evidence ZIPs absent; Active Events not independently verified; blocked before GPU | No GPU allocated; Modal account-wide containers 0 |


## M12 — Modal T4 profile-guided optimization

| Run ID | Experiment | Result | Resource |
|---|---|---|---|
| [M12-20261213-01](M12-20261213-01/SUMMARY.md) | CUDA 13.0.1 + Nsight image build | Failed before CPU preflight: duplicate NVIDIA apt source `Signed-By` conflict; no GPU allocated | App stopped; account containers 0; temporary Volume deleted |
| [M12-20261213-02](M12-20261213-02/SUMMARY.md) | CUDA/Nsight/vLLM image build | CUDA 13.0.1, Nsight Compute/Systems, vLLM 0.34.0 + Torch cu130 and Triton wheel passed; Modal local-source build-step ordering failed before CPU preflight | App stopped; account containers 0; temporary Volume deleted |
| [M12-20261213-03](M12-20261213-03/SUMMARY.md) | Modal CUDA/Nsight/vLLM image and plugin build | Image + plugin built; CPU function failed during module hydration because local volume-name env was not propagated; no GPU dispatched | App stopped; account containers 0; temporary Volume deleted |
| [M12-20261213-04](M12-20261213-04/SUMMARY.md) | Modal CPU ABI/asset preflight | CPU preflight passed: exact Phase20 input hashes, vLLM/Torch/Triton/Profiler APIs and SM75 HMMA compile (64 HMMA, 26 regs, zero spills); local return deserialization failed before GPU dispatch | No T4 allocated; App stopped; account containers 0; Volume deleted and SHA-verified |


## M12-05 — Modal single-T4 real-engine profile

| Run ID | Experiment | Result | Resource |
|---|---|---|---|
| [M12-20261213-05](M12-20261213-05/SUMMARY.md) | Hy-MT3 INT8 hot-state A/A + Phase14 Torch Profiler | Qualified A/A: 2930.37 vs 2905.62 output t/s; 0.848% TPS spread; 12,129 CUDA kernel events; 122/122 matched scheduler/runner steps; 92.59% phase-attributed active-union time. NCU follow-up captured separately in M12-20261214-03. | App stopped; owned/account containers empty; temporary Volume deleted; `release_verified=true`; original exit code 3 preserved as entrypoint/archive-check error |
## M12-01–03 — trace-selected NCU attempts

| Run ID | Experiment | Result | Resource |
|---|---|---|---|
| [M12-20261214-01](M12-20261214-01/closeout.json) | First trace-selected NCU attempt | 384/384 requests valid, but the filter omitted NCU's explicit (int) template spelling; no kernel matched and no NCU report was produced. | App stopped; account containers empty; temporary Volume deleted; release verified |
| [M12-20261214-02](M12-20261214-02/closeout.json) | Corrected NCU name filter | Mixed invocation 400 matched; NCU then exited 9 because Modal denied the default GPU clock lock. No report was produced. | App stopped; account containers empty; temporary Volume deleted; release verified |
| [M12-20261214-03](M12-20261214-03/final-summary.json) | Final trace-selected NCU capture | Both INT8 CUTLASS targets profiled; 5.56 MB report imported offline; 384/384 requests valid. Separate M12-05 trace join: 384 calls, 12 shapes, 32.86 TOPS aggregate. NCU percent-of-peak counters are diagnostic only; clocks were dynamic and this is not a full-model Roofline. | App stopped; account containers empty; temporary Volume deleted; 16/16 artifacts SHA-256 verified; estimated cost $0.481467, actual bill unknown |

## M13 — cuBLAS exact-shape discriminator

| Run ID | Experiment | Result | Resource |
|---|---|---|---|
| [M13-20261214-01](M13-20261214-01/closeout.json) | cuBLAS INT8 exact shapes, 4 parallel T4 lanes | All lanes failed cublasGemmEx status=15 on first shape (missing cuBLAS workspace); no performance rows. | App stopped; account containers empty; release verified |
| [M13-20261214-02](M13-20261214-02/SUMMARY.md) | cuBLAS INT8 exact shapes, 4 parallel T4 lanes, 15 shapes x 3 variants | TN algo99 aggregate median 48.08 TOPS vs CUTLASS trace 32.86 (1.46x) at M=8192 shapes; cuBLAS cliff to ~16 TOPS at M=4714/692 where CUTLASS is ~2x faster. Occupancy hypothesis survives for large M. | App stopped; account containers empty; release_verified=true; 164/164 sampled-correct rows |

## M14 — parallel composite vs candidate tracks (8 T4 lanes)

| Run ID | Experiment | Result | Resource |
|---|---|---|---|
| M14-20261214-01/02/04 | CPU preflight compile failures | Template __global__/launch_bounds/union-lambda errors caught before GPU allocation | No GPU allocated; release verified |
| [M14-20261214-03](M14-20261214-03/closeout.json) | A cuBLAS+epilogue v1, B WMMA small-tile v1 | A composite only wins K=6144 (stride-n epilogue); B 15-19 TOPS | Release verified; 136/136 rows |
| [M14-20261214-05](M14-20261214-05/closeout.json) | A tiled epilogue v2, B BK64 double-buffer v2 | A composite 1.09-1.32x CUTLASS at M=8192; B best 23.7 TOPS | Release verified; 184/184 rows |
| [M14-20261214-06](M14-20261214-06/closeout.json) | A N-chunk pipeline, B CUTLASS sweep attempt | Pipeline no gain; CUTLASS layout combo unsupported, B fell back to WMMA | Release verified; 208/208 rows |
| [M14-20261214-07](M14-20261214-07/SUMMARY.md) | Replication of v2/v3 matrix | A sequential tiled composite 1.10-1.34x CUTLASS at M=8192 confirmed | Release verified; 208/208 rows |
