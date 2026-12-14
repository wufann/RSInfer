---
name: optimize-kernels-with-geak
description: 在 AMD GPU（ROCm，MI300 / MI355）上，从 RSInfer 的真实推理负载选取算子，抽成 GEAK 的 kernel 题目，用 AMD 的 GEAK kernel_workflow 做 agent 调优，再把验收过的实现接回原调用点，按 kernel、调用点、端到端三层评估。对应 NVIDIA 上的 AKA 流程（AKA 的 skill 在上游的裸核心重构里已移除，下表只作对照）。
---

# 用 GEAK 优化 RSInfer 在 AMD GPU 上的服务路径

GEAK（[AMD-AGI/GEAK](https://github.com/AMD-AGI/GEAK)）v4 的 `kernel_workflow` 是一个多 agent 流水线：Director 建工作区，TechLead 定方向，几个分方向的工程师（算法 / 访存 / 计算 / host runtime）各自出补丁，每个补丁由独立的 verify 在干净工作区里按同一个 harness 重测，按预算分轮，赢家逐轮叠加。你负责它看不到的部分：从真实负载里挑题、把调用点的语义冻结成题目、把结果接回去并在服务里兑现收益。对应关系：

| AKA（`optimize-kernels-with-aka`） | GEAK |
|---|---|
| 冻结契约（参照、输入生成、验证、计时） | 题目目录：`kernel.py`（要改的实现）+ `scripts/task_runner.py`（oracle 和计时，不许改）+ `config.yaml` + `README.md`（契约） |
| `aka.submit` 异步搜索 | 在有 GPU 的机器上后台跑 `kernel_workflow`（GEAK 的 node runtime 或 Claude Code 的 Workflow） |
| `job.export(candidate)` | 运行目录里的最终补丁和 `final_report.md` |
| 接回、三层评估、`job.feedback` | 不变，按 RSInfer skill 热改、探针、benchmark |

## 1. 从真实调用点抽题

- 先在引擎里 profile（`.claude/skills/rsinfer/SKILL.md`「在引擎里做检查」）：decode 是 graph 回放就用 graph 回放的 profile（kernel 名和 GPU 时间），想按 definition 归账就临时关 graph、给 `layers/solutions.py` 的 `Kernels.__call__` 包 `record_function`。按“每步 GPU 时间 × 可能的加速”挑题。能靠改调用路径解决的（重复计算、错误派发）直接改，不出题。
- 题目里的 `kernel.py` 是**当前在服务里跑的实现原样拷出来**，不是重写的简化版；它就是 baseline。
- `scripts/task_runner.py` 是 oracle，写清楚、写死：
  - 正确性按服务要的口径：RSInfer 的 kernel 多数要求和参照逐位相同（记录的字节、量化 scale），就比字节；另外录一份原实现的输出 `reference_io.pt`（`record` 模式）一起比。覆盖调用点的真实实参：行步长、非 2 的幂的 K、特殊值（全零块、`-0.0`、恰好 2 的幂、截断边界）。
  - 要能录进 CUDA graph 就把“录一次、换输入、回放、比对”写进正确性。
  - 计时按服务里的执行方式：decode 在 graph 里，就把多次调用录进一个 graph 回放计时（量的是 GPU 时间，不是 launch 开销）。
  - 形状和权重来自真实负载：每步每个形状调用几次、各 batch 桶出现的比例。逐 case 打印 `GEAK_RESULT_LATENCY_MS=<ms> case=<id> weight=<w>`，最后打印加权的总指标。
- `README.md` 写契约：签名、输出布局、逐位相同、可录 graph、不许改 oracle、指标的方向。
- 先用原实现把 `compile`、`correctness`、`performance` 各跑一遍，确认 baseline 能复现服务里的语义和量级。

参考题目：`doc/rsi/2026-11-25-rocm-port.md` 第 5 节的 `rsinfer_quant_fp8`。

## 2. 在 GPU 机器上跑 kernel_workflow

环境（在跑引擎的那个容器里，和引擎用同一套 torch / triton / aiter）：

```sh
git clone https://github.com/AMD-AGI/GEAK.git            # node runtime 在 interface/runtime/engine/
# Node 20+（runtime 只用 Node 内置模块）、Claude Code CLI（或 codex CLI）
export ANTHROPIC_BASE_URL=https://llm-api.amd.com/Anthropic
export ANTHROPIC_CUSTOM_HEADERS="Ocp-Apim-Subscription-Key: <key>"   # AMD LLM gateway
node interface/runtime/engine/selftest.mjs                 # 期望全部通过
```

启动（后台跑，几十分钟到几小时；GPU 用引擎没占的卡）：

```sh
cd GEAK
nohup setsid node interface/runtime/engine/run_workflow.mjs kernel_workflow/kernel_workflow.js --agent claude \
  --args '{"kernel_path":"<题目目录>","workflow_dir":"<GEAK>/kernel_workflow","budget":4,
           "gpu_ids":"6,7","exp_root":"<输出目录>","task":"先读 README.md 的契约……"}' \
  --result-file <输出目录>/<题目>.result.json > <输出目录>/<题目>.log 2>&1 < /dev/null &
```

- `budget` 是优化方向的总数（benchmark、verify、integrate 不算）；先用小预算把流程走通。
- `task` 里重复最要紧的约束（逐位相同、可录 graph、不许改 oracle、指标是哪一行）。
- 本机就有 Claude Code 时也可以直接让它用 `Workflow` 工具跑 `kernel_workflow/kernel_workflow.js`，参数相同；这会起很多 agent，先和用户确认规模。
- 看进度：`tail` 日志里的 `=== PHASE` 和 `->` 行；结果在 `exp_root` 下的运行目录（`final_report.md`、各轮补丁、verify 的数字）。

## 3. 接回服务、三层评估

- 把赢家的实现搬回原文件。算子在包里：用 `pkg install ... --mode copy` 装出的工作区里改 `<ws>/engine/kernels/aiter/ops.py` 等，保持签名和调用方不变；对搬回的代码重跑题目的 `correctness`（直接 import 工作区里的函数）。
- 热改到跑着的引擎（`control apply --source <ws>`），确认目标调用确实走到新实现（探针或 profile 里的 kernel 名），文本检查，graph 自检通过。
- 三层结果都要：题目 harness 里的独立 kernel、引擎 profile 里这个 kernel 每步的 GPU 时间、服务的 TPOT / 吞吐（如 `sglang.benchmark.serving`，对引擎的 OpenAI 接口）。端到端收益比预期小时先核对调用次数和形状分布，再看是不是 launch 之间的空隙而不是 kernel 本身。
- 采用后用 `pkg export kernels-aiter -w <ws> -o <dir> --version <新版本>`（FlyDSL 后端是 `kernels-flydsl`，共用的 Triton/Gluon kernel 在 `kernels-rocm`）导出，在包仓库里提交（已发布的版本不可变，要升版本号）。
- 在 `doc/rsi/` 的记录里写下：题目、GEAK 版本和运行目录、预算、各轮方向、采用的补丁、三层数字。没被采用的结论也写，下一轮题目可以引用（GEAK 自己也会把经验写进它的知识库）。
