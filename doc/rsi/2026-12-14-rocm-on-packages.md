# ROCm（MI355X）移植搬到裸核心 + 包架构（2026-12-14）

2026-11-25 到 11-26 的移植（`doc/rsi/2026-11-25-rocm-port.md`）做在旧的单仓库上（`master@bd26c7e`）。上游 12 月 9–10 日把 `engine/` 精简成裸核心，模型、算子、状态、层、策略都挪进了 [rsinfer-packages](https://github.com/open-agent-infra/rsinfer-packages)。旧分支直接 rebase 不了：上游改写了历史，也删掉了我们改过的全部 DS 1017 文件。这里记下按新架构重新落地的方式。旧分支 `wufann/RSInfer:rocm` 作废，不再更新。

## 1. 放在哪

| 仓库 / 分支 | 内容 |
|---|---|
| `wufann/RSInfer:rocm-gfx950`（基于上游 `master@d4a2428`） | 包管理器新增设备 `rocm`；本文、移植记录、GEAK skill；skill 的包表和设备说明 |
| `wufann/rsinfer-packages:rocm-gfx950`（基于上游 `main@71a35ab`） | 新包 `kernels-aiter` 0.1.0；`kernels-ds1017` 0.2.0、`ds1017` 0.2.0（移植时对它们的改动）；DS 1017 依赖链上的 8 个包补上 `rocm` 设备并升补丁版本 |

DS 1017 相关的包文件和旧基点 `bd26c7e` 逐字节相同，所以旧的改动原样 `git apply` 上去，没有冲突。只有 `recipe.py` 和测试支持文件是手工合并的（上游改过它们）。aiter 单元用到的核心接口（`core.contracts.kernels`、`core.kernels`、`unit.runtime`、`core.manifest.checks`）上游没有变。

## 2. 新设备 `rocm`

`deploy/pkg/env.py`：

- PyTorch 把 AMD GPU 也叫 `cuda`。包管理器看 `torch.version.hip`：是 ROCm 构建，就把这块卡当作设备 `rocm`，arch 取 `gcnArchName` 的 `gfx` 名（MI355X 是 `gfx950`），CUDA 版本留空。原来的代码会把它当成 `cuda/sm95`。
- 只有在 `[compat] devices` 里写了 `rocm` 的包才装得上。`cuda` 包和 `rocm` 包互相不算近似匹配：不推荐用 `pkg adapt` 跨厂商移植，`_near_match_hint` 改为提示换包。
- `_arch_distance` 认识 `gfx*`：同厂商按代际算近似度（`gfx942` 对 `gfx950` 和 `sm90` 对 `sm100` 一样是 0.75），跨厂商是 0.2。
- `serve --device` 仍然是 torch 的设备（`cuda` / `cpu`）。`serve` 自动装配工作区时，经 `package_device()` 换成包的设备。
- `KNOWN_RUNTIMES` 加上了 `aiter`、`mori`。
- 测试：`tests/units/pkg/test_pkg_rocm.py`，用 `monkeypatch` 把 torch 伪装成 ROCm 构建，6 个用例。

## 3. 包的改动

| 包 | 版本 | 改了什么 |
|---|---|---|
| `kernels-aiter` | 新，0.1.0 | 旧分支的 `engine/kernels/aiter/` 原样搬入。`devices = ["rocm"]`、`archs = ["gfx950"]`、`python_packages = ["aiter", "mori", "triton"]`，依赖 `kernels-ds1017`。`DESIGN.md` 写了每个 definition 走哪个 kernel、数值上的差异、怎么验证。`LICENSE.sglang` 对应改编自 SGLang 的 Gluon attention。5 个用了 Triton 的文件统一了文件级 pyright 设置（和 `kernels-ds1017` 的 Triton 文件一样），没装 triton 的 CPU 环境下 Gate 2 也能过。测试：没有 AMD GPU 时单元什么都不注册；`SOLUTIONS` 正好覆盖 `kernels-ds1017` 的全部 definition |
| `kernels-ds1017` | 0.1.0 → 0.2.0 | `ds1017_compose`：可选的融合 RoPE（`Pieces.rope`）、公开的 `choose` 和新增的 `choose_paged`、`load_keys` 按（页，条目）取、`moe` 先转 fp32 再加；`ds1017_formats`：aiter 的专家布局。设备加 `rocm` |
| `ds1017` | 0.1.0 → 0.2.0 | `layers/ds1017`、`models/ds1017`：aiter 专家布局（`experts.layout` = 2）；`recipe.py`：`--ds-backend` 加 `aiter`，`WORKER_ONLY` 加 `kernels.aiter`；`[recommends]` 加 `kernels-aiter`（不放进 `[requires]`，CUDA 机器不受影响）。设备加 `rocm` |
| `kernels-reference`、`layers-common` | 0.1.1 → 0.1.2 | 只在设备里加 `rocm` |
| `state-kv-paged`、`state-swa-slots`、`state-expert-placement`、`policy-fcfs`、`policy-prefill-first`、`policy-eplb` | 0.1.0 → 0.1.1 | 同上 |

没在 ROCm 上跑过的包（`qwen38`、`hicache`、`ergo`、`layers-std`、`state-gdn-slots` 等）没加 `rocm`。

旧分支对 `kernels/tilelang/unit.py` 的改动（ROCm 上不注册）没有搬：新架构里 `kernels-tilelang` 只声明了 `sm90` / `sm100`，在 MI355X 上不会被装。旧的 `tests/gpu/check_ds1017_real.py` 上游已经删掉了，对它的改动也没有搬。

## 4. 已经验证的（CPU，2026-12-14）

- 按目标解析 `ds1017`：
  - `rocm/gfx950` 装 `kernels-aiter`，跳过 `kernels-tilelang`、`kernels-deepinfer`；
  - `cuda/sm100` 和改动前一样，装 TileLang 和 DeepInfer；
  - `cpu` 两个都不装。
- `pkg install ds1017 --device rocm --arch gfx950` 后 `pkg verify --pyright --pytest`：Gate 0–3 全过（11 个包的测试）。
- 包仓库自己的 CI 脚本（`.github/scripts/verify_packages.py`），对照线上已发布的索引和 `origin/main`，配本分支的 RSInfer：24 个包、全部集成组合通过；版本不可变检查、安全审计也通过，aiter 文件没有审计提示。
- 同一个 CI 脚本配上游 `master`（还不认识 `rocm`）也是 24 / 24 通过：包分支单独提给包仓库，它的 CI 能过；但要在 MI355X 上真正装上 `kernels-aiter`，主仓库需要本分支的 `rocm` 设备。
- 本地跑这个脚本时，RSInfer 的目录要和 `rsinfer-packages` 并列（CI 就是这样 checkout 的）。放在别处（例如 `/tmp`）时 Gate 3 会报 `No module named 'policies.fcfs.unit'` 一类的错：包仓库的 `packages/` 目录里也有 `kernels/`、`policies/`，被当成了同名的命名空间包。
- 主仓库：`tests/units/pkg` 33 个测试通过（新增 6 个），改动文件 pyright 0 错误。

## 5. 还没验证的（等 MI355X）

1. 在 MI355X 上：
   - `pkg install` 应识别为 `rocm/gfx950`、装上 `kernels-aiter`；
   - 起 DP4 + EP4：`serve <模型> --workspace ./ws --gpus 0,1,2,3 --ds-backend aiter --cuda-graph auto --graph-buckets 1 2 4 8 --max-rows 8 --max-context 10240 --token-budget 2048 --disable-radix-cache`。
2. graph 自检、文本检查（`"1+1="`、`Paris`）。上游 `core/plan` 改了 688 行（两步异步投机重叠），MoRI 的多卡 decode graph 要重点看。
3. 逐位探针（MXFP8 dispatch、`attn_out` 融合、`load_values`、MoE 归约）和 8K / 1K 并发 32 的性能，对照旧分支的 1118 tok/s、TPOT 23.3 ms。
4. 新架构下的热改：在 `--mode copy` 的工作区里改 `kernels.aiter`，然后 apply，再 `pkg export`。

## 6. 在 MI350X 上的结果（2026-12-14）

环境：`smci350-odcdh2-a07-2`（MI350X × 8，`gfx950`，共享机器），镜像 `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261213`（torch 2.11 + ROCm 10，Triton 3.9，transformers 5.19，SGLang 1.0），容器 `rsinfer-rocm`。模型 475 GiB，两块盘都放不下，放在主机内存里（`/dev/shm/rsinfer-models`，主机重启就没了）。

- **装包**：`pkg install ds1017` 自己探测出 `rocm/gfx950`（CUDA 版本为空），装上 `kernels-aiter`，跳过 `kernels-tilelang`（镜像里有 tilelang，但设备和 arch 都不匹配）和 `kernels-deepinfer`。`pkg verify --pyright --pytest` 四道门在真实的 ROCm 环境里也全过。
- **起引擎**：DP4 + EP4，后端 `aiter`，1 分 40 秒起来；decode graph 四个桶（1、2、4、8）都录上，自检通过。
- **文本**：四个 chat 问题（`391`、`Jupiter`、`Bonjour`、`Au`）和 SGLang 一致。裸续写 `"1+1="` 得到 `3...`，以前是 `2，...`；同一镜像的 SGLang 对它两次给出 `gew` 和 `2...`，自己就不稳定，这个提示词说明不了问题。RSInfer 两次结果相同。
- **热改**：在 `--mode copy` 的工作区里改 `kernels/aiter/ops.py`（加一行注释），`control apply`：只重载各 worker 的 `kernels.aiter`，2.6 秒提交，graph 重录、自检通过，输出不变；`pkg status` 标出 `kernels-aiter` 被本地改过并提示 `pkg export`。改回去再 apply，2.4 秒，工作区回到干净。
- **8K / 1K，并发 32，320 个请求**（同一个客户端命令，同样用 GPU 0–3，两个服务分开跑）：

  | | RSInfer（包架构，`aiter`） | SGLang DP4 + EP4（MoRI EPv1） |
  |---|---|---|
  | 输出吞吐 | **917 tok/s** | 809 tok/s |
  | TPOT 中位 | **26.7 ms** | 30.6 ms |
  | TTFT 中位 / P99 | 5.1 / **31.0 s** | **2.7** / 47.5 s |
  | 端到端时延中位 | **32.6 s** | 34.3 s |

  MI350X 的功耗和频率比 MI355X 低，镜像也换了，所以这些数不能和 11 月 MI355X 上的 1118 / 1179 tok/s 直接比；同一机器、同一镜像下，RSInfer 的吞吐和 TPOT 比 SGLang 好，TTFT 中位仍然差。

### 6.1 碰到的问题

- **SGLang 1.0 默认的 MoRI EPv2 在这台机器上卡死。** `SGLANG_MORI_EP_V2` 默认打开：起服务（光录 graph 就 18 分钟）之后，第一个 warm-up 请求的 decode 再也不返回（调度进程停在 `Event.synchronize`，GPU 占用 0%，内核日志里没有 GPU 错误）。RSInfer 的第一个实例也在 SGLang（EPv2）初始化时卡住了，栈和 SGLang 一样：MoE 前后的 GPU 工作不结束。关掉 EPv2（`SGLANG_MORI_EP_V2=0`，和 11 月的基线一样走 EPv1）后 SGLang 7.5 分钟起来、正常服务；之后 RSInfer 单独跑，完整的 benchmark 没有再卡。结论：不要让两个服务同时用 MoRI；SGLang 的基线用 EPv1。EPv2 为什么卡住没有再查。
- **`hf download` 在这台机器上**：Xet 下载停在 11.5 GB 不动；关掉 Xet（`HF_HUB_DISABLE_XET=1`）后又拒绝下载两个 94.6 GB 的文件（"too large to be downloaded using the regular download method"）。这两个文件用 32 路 HTTP range 并行下载（约 600 MB/s），再按 Hugging Face 列出的 SHA-256 校验。
- `docker exec` 里用 `pkill -f sglang` 会把这条命令自己的 `bash -c` 也杀掉，要写成 `pkill -f "[s]glang"`。

### 6.2 没有重做的

- 11 月的逐位探针（MXFP8 dispatch、`attn_out` 融合、`load_values`、MoE 归约）这次没有重跑。这些 kernel 和 11 月逐字相同，但 aiter、MoRI、Triton 都换了版本。
- 新 aiter 在 DS 1017 的形状上找不到调好的 FlyDSL 配置，日志里写着用了启发式的后备 kernel（第二段带 `atomic` 字样）。graph 自检通过、两次续写一致，看起来确定性没有坏；但没有专门验证。
