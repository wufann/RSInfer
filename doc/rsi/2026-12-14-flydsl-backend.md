# DS 1017 的 FlyDSL 后端（MI350X，2026-12-14）

需求：在 `aiter` 后端之外新增一个 `flydsl` 后端，把 aiter 库的 kernel 换成 FlyDSL kernel，用同样的配置跑 DS 4.1（DP4 + EP4，8K / 1K，并发 32）。确定的取舍：

- 只换 aiter 库的 kernel。我们自己的 Triton / Gluon kernel 不动（decode attention、indexer、cache 读写、各种融合）。
- 稀疏 MLA prefill 在 FlyDSL 里没有现成的 kernel，新写一个。
- 专家并行的通信继续用 MoRI。

FlyDSL 0.5.0 随 aiter 一起装在镜像里（`aiter.ops.flydsl`），所以 `flydsl` 后端仍然 import aiter 这个 Python 包，但只调里面的 FlyDSL kernel。

## 1. 包的结构

| 包 | 版本 | 内容 |
|---|---|---|
| `kernels-rocm`（新，库包，没有单元） | 0.1.0 | 两个 AMD 后端共用的部分，从 `kernels-aiter` 挪出来：Triton / Gluon kernel（`common.py`、`attention.py`、`indexer.py`、`store.py`、`reduce.py`），`backend.py` 里的 `Backend`（DS 1017 的组合，写一次，五个库 kernel 由后端注入：dense MXFP8 GEMM、稀疏 prefill attention、mHC seam、MXFP8 量化、路由专家）和 `MoriEP`（MoRI 的交换） |
| `kernels-aiter` | 0.2.0 | 只剩 aiter 的五个调用（`ops.py`）和 aiter 归约的挂钩（`moe_reduce.py`）；行为不变 |
| `kernels-flydsl`（新） | 0.1.0 | 单元 `kernels.flydsl`，后端名 `flydsl`：`ops.py`（FlyDSL 的 GEMM、MoE 流水线、mega mHC、MXFP8 量化）、`sparse_mla.py`（新写的稀疏 MLA prefill kernel） |
| `kernels-ds1017` | 0.2.0 | `ds1017_formats`：dense FP8 权重的预 shuffle 布局 `dense_preshuffle`（来回还原的 CPU 测试） |
| `ds1017` | 0.2.0 | 权重里新增标记 `dense.layout`；`layers.dense_layout()`；`flydsl.ds.moe@1` 用 aiter 的专家布局；recipe 的 `--ds-backend` 加 `flydsl`，`[recommends]` 加 `kernels-flydsl` |

`kernels-ds1017`、`ds1017` 的 0.2.0 还没有进上游 `main`（那里是 0.1.0），所以这次的改动留在 0.2.0 上，没有再升版本。主仓库：`KNOWN_RUNTIMES` 加 `flydsl`；skill 的包表。

`Backend` 的接口改了两处：`gemm(q, s, weight, scale, packed)` 多传权重的 `packed` 字节（`flydsl` 在里面放按行的 scale）；`experts(..., expected)` 多传这一步预计收到多少行（交换时是本 rank 的行数乘以 rank 数），只用来挑 MoE 的 tile。

## 2. 逐项替换

| `aiter` 后端调的 | `flydsl` 后端 | 结果 |
|---|---|---|
| `gemm_a8w8_blockscale`（dense MXFP8 GEMM，checkpoint 布局 + 32x32 scale） | `run_gemm_a8w8_mxfp8`：权重预 shuffle（16,16），scale 按行放进 `packed` 的字节；每个形状按行数查调好的 kernel（`ops.GEMM_TILES`） | 和 aiter **逐位相同**（调好的 tile 里有 split-K 的，最大相对差 6e-8）。每层 7 个 GEMM，权重不在 cache 里：M = 8 时 62.6 → **42.8 µs**，M = 2048 时 562 → **426 µs** |
| `fused_moe`（A8W4 per_1x32，opus 排序 + HIP 的 scale 排序和量化 + FlyDSL 两段） | 全换 FlyDSL：`moe_sorting_flydsl` → `mxfp4_moe_scale_sort` → 第一段（输出直接量化成 MXFP8）→ 第二段（逐 choice 写出）→ 我们的按行数截止的归约 | 和 `fused_moe` 差 1.7%（见 §3），收到 8 / 32 / 512 / 2048 / 8192 行时 141 / 275 / 501 / 576 / 1133 → **114 / 227 / 453 / 518 / 1078 µs** |
| `mhc_fused_post_pre_delayed_rmsnorm`（Triton） | `flydsl_mega_mhc` | 相对差 3e-7（8 行）到 3e-5（2048 行）；58.5 → **48.4 µs**（8 行），88.2 → **51.0 µs**（2048 行） |
| `get_hip_quant(per_1x32)`（MoRI 发送前的 MXFP8 量化） | `mega_moe/quant.py` 的 `per_1x32_mx_quant` | **逐位相同**，耗时相当 |
| `mla_sparse_prefill`（aiter 汇编，要先在设备上把下标压成 CSR） | 新写的 `sparse_mla.py` | 对 torch 参照 2.0e-3（aiter 3.0e-3）；2048 token × 640 个 key：全有效 485 → **352 µs**，首块（59% 有效）335 → **232 µs**（aiter 的时间含 CSR 压缩，kernel 本身约 342 µs） |
| MoRI dispatch / combine | 不变 | |

计划里说要新写 MXFP8 量化和 a1 scale 排序的 FlyDSL kernel；后来在 aiter 的 `aiter/ops/flydsl/kernels/mega_moe/quant.py` 里找到了现成的两个（`per_1x32_mx_quant`、`mxfp4_moe_scale_sort`），直接用：量化和 aiter 的 `per_1x32` 逐位相同，scale 排序和 aiter 的 HIP 版在有效行上逐位相同（无效行它填最后一个 token 的 scale，HIP 版填 0，不影响结果）。

### 2.1 dense 权重的布局

FlyDSL 的 MXFP8 GEMM 只读预 shuffle 的权重，scale 只认按行（1x32）。照专家布局的做法加了一个标记 `dense.layout`（u8）：

- `formats.dense_preshuffle(weight, scale, packed, to)`：权重字节按 aiter `shuffle_weight(w, (16, 16))` 的顺序原地重排；`packed`（DeepGEMM 的 packed scale，字节数正好是 `[N, K/32]`）改写成按行的 scale（`block_rows(scale)`）。反过来就是逆排列加 `pack_scales(block_rows(scale))`。`.scale` 本身不动。
- `layers.dense_layout()`：读 dense FP8 权重的 5 个 definition（`attn_qkv`、`cache_attn_out`、`sparse_attn_out`、`moe`、`engram`）选中的 solution 都是 `flydsl.*` 时回答"预 shuffle"，混用时报错。
- `models.ds1017._layer_weights`：标记和要求不一致时原地重排每层所有带 `.scale` 的 FP8 权重。先把 dense 恢复成 checkpoint 布局再动专家布局（MEGA 布局会动共享专家的行）；预 shuffle 和 MEGA 专家布局不能同时出现。
- DS 1017 的 8 种 dense 形状都满足 `N % 16 == 0`、`K % 128 == 0`。

### 2.2 MoE 的 tile

`flydsl_moe_stage1` 的 `out_dtype="fp8"` 让第一段自己把 SwiGLU 的输出量化成 MXFP8，并直接写出排好序的 scale，省掉 aiter 流程里的 `dynamic_per_group_scaled_quant` 和第二次 `mxfp4_moe_sort`。tile 是在 FlyDSL 注册的全部 A8W4 kernel 里扫出来的（收到 32、512、6000 行）：

- `FEW`：排序块 64，第一段 `t64x128x256_w3_gui`，第二段 `t64x256x256_reduce`；
- `MANY`：排序块 128，第一段 `t128x256x256_w2_gui`，第二段 `t128x256x256_reduce_bnt2_persist`；
- 两者结果逐位相同（每行求和的顺序一样）；预计行数到 3072 换成 `MANY`（2048 和 4096 之间交叉）。

排序不再给整块输出清零（传空的 `moe_buf`）：第二段逐 choice 写出，最后的归约只读有效行。

### 2.3 GEMM 的调优

aiter 自带的调优脚本（`gemm_a8w8_mxfp8_bpreshuffle_tune.py`）对 48 个形状要跑 21 万组，放弃。改成两段贪心：先在一个朴素变体上比所有 tile，再在最好的 3 个 tile 上比全部变体（wave 数、XCD swizzle、split-K、预取、nt）。每个候选在 CUDA graph 里轮流用 768 MiB 的权重副本计时（权重不在 cache 里），选中的再跑 5 次确认逐位一致。4 张卡并行，15 分钟。比 FlyDSL 自己的启发式快 1.1x–2.6x。

### 2.4 mega mHC 和 CUDA graph

`flydsl_mega_mhc` 在 graph 录制时不能分配 split-K 的 scratch，也不能打包 `fn`，要求先在录制用的 stream 上跑一次同样 token 数的 eager 调用。`core.plan` 每个桶录制前正好在录制 stream 上做一次 eager warm-up（`Recorder.warmup`），大桶先录，所以不需要额外处理。`residual_out` 由包装函数分配。

## 3. 数值

- MoE 和 `aiter` 后端不再逐位相同：第一段的融合量化取 scale 的规则是 amax / 240 向上取 2 的幂（aiter 的 HIP 量化是 amax / 448），隐藏层的 FP8 舍入不一样。用层 36 的真实权重、对照 fp32 精确值：两者误差都是 2.6%；两者之间差 1.7%。`aiter` 后端的结果对"按 aiter 的规则量化隐藏层"的参照是 0.23%，说明差异全在这一次舍入。
- 稀疏 prefill：概率按当前最大值舍入成 bf16 后乘 V（参照按最终最大值舍入），对 torch 参照 2e-3。没有有效 key 的 token 输出 0。
- 确定性：所有 kernel 都不用原子操作。graph 自检通过；同样的请求两次结果逐位相同。曾经两次看到 MoE 在 4096 / 6000 行时两次结果不同，之后 24 次 × 4 种配置、换卡、往空闲显存里填 NaN 都没能复现（当时 GPU 4–7 上在跑调优，FlyDSL 的磁盘 cache 被并发写），没有找到原因，先记在这里。

## 4. 稀疏 MLA prefill kernel

`kernels/flydsl/sparse_mla.py`。语义和 `compose.sparse_attn` 一样：`q [T, 64, 512]` bf16，key 和 value 是同一行 latent `source [N, 512]`，`idx [T, keys]`（-1 表示没有），每个头一个 sink 计入分母。

- 一个 workgroup 一个 token，4 个 wave，每个 wave 16 个头。
- 开头把这个 token 的下标表读进 LDS，只留有效的、保持顺序（workgroup 内的流压缩：每个线程数自己那段，wave 内用 shuffle 做前缀和，wave 之间经 LDS），后面补 -1 到块尾。所以 -1 多的行跑的块少，也不需要 CSR。
- key 按 32 行一块，用 global→LDS DMA（`buffer_load_dwordx4 ... lds`，一条 wave 指令搬一整行 1 KiB）收集进两格的环：算这一块时下一块在路上。
- `S^T = K Q^T`：16x16x32 bf16 MFMA，A 是 LDS 里的 key 行，B 是常驻寄存器的 query。online softmax 从 sink 开始（最大值取 sink，和取 1）。
- `O^T = V^T P^T`：P 舍入成 bf16 后按 S 的累加器布局直接当 B 操作数；A 是用 `ds_read_b64_tr_b16` 转置读出的 key 行。为了让两边的 key 顺序一致，块内第 8g + j 个 key 放在 LDS 的 `krow(g, j)` 行。`ds_read_b64_tr_b16` 的语义是用小探针测出来的：16 个 lane 一组，第 i 个 lane 拿到 `seg[i // 4 + 4e][i % 4]`（e = 0..3），`seg[m]` 是第 m 个 lane 给的地址处的 4 个 16 位数。
- 寄存器 256 个，每个 SIMD 2 个 wave，每个 CU 2 个 workgroup（LDS 71 KiB）。

试过但没留下的（2048 token × 640 key，全有效）：

| 版本 | 时间 | 说明 |
|---|---|---|
| v1：同步加载、V 逐元素 `ds_read_u16` | 602 µs | 正确性先过 |
| v2：DMA 双缓冲 + 转置读 | 389 µs | |
| v4/v5：有效位和下标放 LDS（去掉每块的 global / scalar 读） | 372 µs | 和 aiter kernel 本身（342 µs）相当 |
| v6/v7：8 个 wave，QK 拆 K 维、PV 拆 D 维，经 LDS 交换部分得分 | 439–445 µs | 寄存器松了，MFMA 排得开；但每个 CU 只放得下 1 个 workgroup，同步和延迟露出来，更慢 |
| v8：开头做流压缩 | **339–352 µs** | 留下 |

剩下的瓶颈是 LDS 带宽：每块每个 token 要读 256 KiB（4 个 wave 各读一遍整块做 QK，再各读一遍做 PV），寄存器全被 query（64）和输出累加器（128）占着，QK 的读只能一条一条等。再往下要换结构（例如一个 wave 管 32 个头、K 和 V 的读各用两次），没有做。

## 5. 引擎（MI350X，GPU 0–3，DP4 + EP4）

- `serve --ds-backend flydsl`：1 分 17 秒起来，decode graph 四个桶（1、2、4、8）录上、自检通过；四个 chat 问题 `391`、`Jupiter`、`Bonjour`、`Au`；同样的请求连发两遍，逐字相同。
- 热改：在 `--mode copy` 的工作区里改 `kernels/flydsl/ops.py`（加一行注释）→ `control apply` 只重载 `kernels.flydsl`，2.7 秒提交，graph 重录、自检通过；`pkg status` 标出 `kernels-flydsl` 被改过。改回去 2.2 秒，工作区回到干净。
- 8K / 1K，并发 32，320 个请求，两个后端在同一台机器、同样的 GPU 上先后跑：

  | | `flydsl` | `aiter` | 差别 |
  |---|---|---|---|
  | 输出吞吐 | **1078 tok/s** | 970 tok/s | +11% |
  | TPOT 中位 | **23.1 ms** | 25.9 ms | −11% |
  | ITL 中位 | **39.3 ms** | 44.8 ms | |
  | TTFT 中位 / P99 | 4.30 / **23.6 s** | 4.27 / 30.0 s | |
  | 端到端时延中位 | **28.1 s** | 30.4 s | |

  （上午同一台机器上 `aiter` 测的是 917 tok/s、TPOT 26.7 ms，这次 970 / 25.9；SGLang EPv1 是 809 tok/s。）稀疏 prefill 还借用 aiter 汇编时，`flydsl` 是 1058 tok/s、TTFT 中位 4.70 s；换成新 kernel 后 1078、4.30 s。

## 6. 没做 / 留下的问题

- MoE 偶发不确定（§3）没有复现出来，也就没有定位。
- 稀疏 prefill kernel 还有约 2x 的 LDS 带宽可挖（§4）。
- `flydsl_moe_stage1` 和 `flydsl_moe_stage2` 是 aiter 内部的接口，参数随 aiter 版本可能变化；`GEMM_TILES` 和 MoE 的 tile 名字也跟 FlyDSL 版本走，升级镜像后要重新跑调优。
- dense 权重预 shuffle 以后，`reference` 等其他后端不能和 `flydsl` 混用（混用时 `layers.dense_layout()` 直接报错）。
