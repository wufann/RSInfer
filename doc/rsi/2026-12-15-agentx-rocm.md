# DS 1017 在 ROCm 上跑 InferenceX AgentX（MI350X，2026-12-15）

依据：`RSInfer_agentx_dev_plan.md`（下称“计划”）的 P0–P4、P8，缺失表 M1–M25 见 `RSInfer_agentx_research.md`。分支：本仓库和 rsinfer-packages 的 `agentx`（从 `rocm-gfx950` 切出）。机器：gbt350-b08（8×MI350X），容器 `rsinfer-rocm`（镜像 `sglang-rocm:v1.0.0-rocm10-mi35x-20261213`）。

## 1. 改了什么

### 1.1 协议（P1：M1、M2、M3、M8 的一半、M15 的一小部分）

`engine/frontend/http`：

- `max_completion_tokens`（AIPerf 默认发这个，旧前端忽略它、按默认 16 个 token 截断）。生效值：`max_completion_tokens`，没有就 `max_tokens`，都没有就 `frontend.default_max_tokens`（16，OpenAI 的默认）。
- 新配置 `frontend.max_context_len`：prompt 加输出超过它就回 400 并说明原因。`deploy/rsinfer.py serve` 把它和 `frontend.max_tokens` 都设成 `--max-context`（以前输出上限固定 4096，AgentX 的 trace 有更长的输出）。
- `stream_options.include_usage`：usage 单独一帧（`choices` 为空），在 `[DONE]` 之前；不带这个选项时和以前一样。
- `content` 是 text part 的数组时拼成字符串，其他 part 回 400。
- `frontend.response_timeout_s`：`serve` 本来就设成 `--timeout`（3600），没改。

### 1.2 观测（P3：M6、M7、M8）

- 契约 `TokenEvents` 加两个带默认值的字段：`cached`（请求被接纳时从前缀缓存拿到的 token 数：设备上的、从下层取上来的），在这个请求之后的第一份事件里带一次；`load`（等待和运行的请求数，各状态种类被请求占着的条目数和总数），至多每秒一次。
- 账本加两个可选调用（`core.contracts.ledger.LedgerUsage`）：`usage()`，只被前缀缓存持有的条目算空闲（和 SGLang 的 `token_usage` 一样）；`host_hit(request)`，HiCache 恢复给这个请求带上来的 token 数。
- 前端 `GET /metrics`，名字和 SGLang 一样，InferenceMINI 的 `backends/sglang.py` 直接能用：`sglang:prompt_tokens`、`generation_tokens`、`cached_tokens{cache_source=device|host}`、`num_requests`、`num_running_reqs`、`num_queue_reqs`、`token_usage`、`max_total_num_tokens`、TTFT 和 E2E 直方图；另外 `rsinfer:state_used`、`rsinfer:state_items`（按种类），`rsinfer:engine_info{identity}`。identity 只放在 `engine_info` 上：放在每个序列的标签上，热改以后计数器会换一个序列从头算，抓取方算增量就错了。
- usage 加 `prompt_tokens_details.cached_tokens`。
- 计数器的 `HELP`、`TYPE` 行要写 `x_total`（prometheus_client 自己就这么写）。写成 `x` 的话，AIPerf 用的 text 解析器会把样本 `x_total` 当成一个无类型的指标，InferenceMINI 按 `x` 找不到（第一次跑 c4 时 GPU 命中率为空就是这个原因）。

### 1.3 chat 模板（P4 的输入端：M15、M16）

请求接受 `tools`、`tool_choice`、`chat_template_kwargs`；消息接受 `role: tool` 和 `tool_calls`、`tool_call_id`、`name`、`reasoning_content`，原样交给 chat 模板。`tool_choice: none` 时不给模板 tools，指定了函数名时只给那一个（照 SGLang 的 `serving_chat`）。`Tokenizer.chat` 多了 `tools`、`template_kwargs` 两个参数，`Message` 多了 `extra`。

输出端：`frontend.reasoning_parser = "think"`（默认关）时，chat 回答里 `</think>` 之前的文字放进 `reasoning_content`（流式的 delta 和非流式的 message 都是）；prompt 以 `<think>` 结尾（模板打开了 thinking）或回答以它开头时从 reasoning 开始；可能是标签开头的片段等下一片。请求带 `separate_reasoning: false` 时不拆（SGLang 的参数）。tool call 的解析没做。

### 1.4 性能相关的两个功能（P6 的 T6.1、T6.2）

- 前端分词的前缀缓存（`frontend.tokenize_cache_tokens`，默认 16M 个 id）。agent 的下一轮会把整个历史重新渲染一遍再分词：DS 1017 的分词器每个 token 约 1.7 µs，258K 的 prompt 要 0.5 s，c4 时 P50 的 57K prompt 约 0.1 s，是 P50 TTFT 的 7%。分词器先按 added token 切开文本，所以一个 added token 之前的 id 和后面接什么无关：每个 prompt 记下它最后 4 个 added token 处的前缀（按长度和 hash 查），新 prompt 在它的最后 16 个 added token 处查，命中就只分后面的部分。DS 1017 的分词器上，4 个对话各 12 轮（最长 16 万 token，带 tool call、tool 结果、非 ASCII 文字），结果和整段分词逐个相同，时间 8.8 → 1.5 s。
- 新包 `policy-lpm` 0.1.0：等待的请求按前缀缓存命中的长度从长到短排（`Candidate.planned` 就是它要去的那个域的命中长度），同样长按到达顺序，照 SGLang 的 `lpm`（不防饿死）。和 `policy-fcfs` 二选一，换包是 sched 里一个单元的热改。官方 recipe 在 c≤8 用 lpm。

### 1.5 跑测脚本（P0、P8）

在 agent-work 的 `framework/RSInfer/agentx/`，同步到 b08 的 `/workspace/scripts/agentx`：

- `agentx_point.sh`：一个点。停掉在跑的引擎、等 GPU 空 → 冷启动 → 等就绪（`/v1/models`，再一次 chat）→ 记 identity（`rsinfer:engine_info`）→ `python -m infx.bench agentic`（下载、`agentx profile`、汇总、10% 失败率校验、要求 `sglang:` 前缀的指标）→ 再记 identity，前后不同这个点作废 → 停引擎。`ENGINE=sglang` 时按 InferenceMINI 的 `dsv41flash-fp4-mi355x-sglang-agentic` recipe 起 SGLang（TP，按并发取那张表里的参数，默认不开 DSpark）。
- `sweep.sh`：一串点依次跑。
- `agentx_eval.sh CANDIDATE.json dev|eval`：dev 是种子 123、FAST、256K 语料，eval 是种子 42、3600 s、全量语料；每个点的引擎就绪后在 run 目录里写 `frozen`，`deploy/rsinfer.py` 的 `control apply`（`--dry-run` 除外）、`sleep`、`wake` 见到它就拒绝；另外记录包工作区的摘要，前后不同判无效；最后调 `score.py`。
- `score.py`：每个点的 output tok/s/GPU 和 P90 E2E 归一化交互性；标量分是固定并发集合上、交互性达标的点的吞吐几何平均（给了参照就除以参照的）。
- `check_prefix.py`：长前缀上的 greedy 请求各发两次，比较输出，检查第二次有缓存命中。

## 2. 跑起来以后发现的问题

| 问题 | 原因 | 修复 |
|---|---|---|
| 带温度的请求全部失败：`Inplace update to inference tensor outside InferenceMode` | `kernels-reference` 的采样 `logits.float().div_(...)`：DS 1017 的 logits 已经是 fp32，`.float()` 原样返回，`div_` 改了调用方在 inference mode 下建的张量。以前的测试都是 greedy，没走到这里 | `kernels-reference` 0.1.3：除法不原地做（还顺带不再改调用方的 logits） |
| 128K 的 prompt 在 prefill 里 OOM（想要 6 GiB），之后引擎停止服务 | `kernels-rocm` 的 prefill indexer：一块 8192 个 query 对一行全部 latent 的分数 `[8192, 32K]` fp32 一次排序，加上排序的拷贝。状态池占了 87.6 GiB 后剩的不够 | `kernels-rocm` 0.1.1：query 分块，每块至多 2^26 个分数；块大小取平均（少于 64 个 query 时打分走另一个 kernel）。三种模式、1 到 12 块，结果和一次做完逐位相同 |
| worker 的失败只有一行消息，看不出在哪 | | `core.worker` 把失败步的 traceback 写进 worker 日志 |
| AIPerf 读不到 trace：HF API 对匿名请求回 429 | `datasets.load_dataset` 要先问 hub 的 API；`HF_HUB_OFFLINE=1` 时它又不认 hub 缓存里的快照 | `agentx_point.sh` 把两个语料的快照软链到工作目录下的 `semianalysisai/<名字>`，`datasets` 先找本地目录，再设 `HF_HUB_OFFLINE=1` |
| SGLang 起不来 | SGLang 1.0 去掉了 `--monokernel-backend amd`（换成 `--enable-amd-monokernel`）和环境变量 `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE*`（换成 `--engram-config '{"placement": "cpu"}'`）；recipe 是给 v0.5.22 写的 | 脚本里换掉 |
| c32 有一个请求 `Connection reset by peer` | uvicorn 5 s 关空闲连接，AIPerf 复用连接 | `frontend.keep_alive_s` 900 |

## 3. 正确性（T2.1、T2.2）

`check_prefix.py`，flydsl 后端，DP4+EP4，`--max-context 262144`，radix 开，token budget 8192：

| 文档长度（token） | 第一次 / 第二次的缓存命中 | 第一次 / 第二次耗时 | 两次输出一样 |
|---|---|---|---|
| 2,103 | 0 → 2,048 | 5.4 → 1.4 s | 否（第 12 个 token 左右分叉） |
| 2,103（另一个问题，文档已缓存） | 2,048 → 2,048 | 1.4 → 1.4 s | 是 |
| 31,431 | 0 → 31,360 | 4.4 → 1.4 s | 否（同上） |
| 128,505 | 0 → 128,384 | 18.0 → 3.7 s | 否 |
| 257,945 | 0 → 257,920 | 38.8 → 1.9 s | 否 |

- 长上下文能跑：258K 的 prompt 冷 prefill 38.8 s，命中以后 TTFT 2 s 以内。
- 缓存命中的长度相同时，两次输出逐 token 一样；冷 prefill 和命中前缀之间，输出在十几个 token 以后分叉，分叉以前一样，分叉处是近似平局的词（“provided”/“gives”），两边的内容都通顺。这是 prefill 的切法不同（一次 2103 个 token，还是缓存 2048 加 55 个）带来的数值差：dense GEMM 按行数选 tile，MoE 按收到的行数选 tile，各 kernel 的规约顺序都随行数变。计划里 T2.1“冷 prefill 和命中前缀逐 token 一致”的验收条件，在没有 batch 不变 kernel 的后端上做不到；改成：命中长度相同的请求逐 token 一致（满足），以及和关掉 radix、按同样边界切块的冷 prefill 比较（待做）。

## 4. AgentX（T2.5，FAST 模式，256K 语料）

RSInfer：flydsl 后端，GPU 0–3，DP4+EP4，radix 开，`--max-context 262144`，`--max-rows 16`，token budget 8192。SGLang：recipe 的 TP2（GPU 0–1），不开 DSpark。

| 引擎 | 并发 | 成功 / 总数 | output tok/s/GPU | P90 E2E 归一化交互性 | P50 TTFT（s） | GPU 命中率（服务端 / 理论） |
|---|---|---|---|---|---|---|
| RSInfer | 4 | 182 / 189 | 23.3 | 20.1 | 1.26 | 0.928 / 0.936 |
| RSInfer | 8 | 253 / 268 | 33.5 | 17.4 | 1.53 | 0.963 / 0.965 |
| RSInfer | 16 | 397 / 429 | 60.9 | 14.1 | 2.84 | 0.948 / 0.949 |
| RSInfer | 32 | 869 / 933 | 113.4 | 10.0 | 3.51 | 0.950 / 0.954 |

总数里不成功的都是 warmup 丢掉的，只有 c32 有 1 个错误：`ClientOSError(104, 'Connection reset by peer')`，发出 26 ms 就断了。uvicorn 默认 5 s 关掉空闲连接，AIPerf 复用连接池里的连接，正好撞上。加了 `frontend.keep_alive_s`（默认 900 s，和 SGLang 的 AgentX recipe 一样）。c4 跑了两次，23.28 和 23.29 tok/s/GPU。

- `osl_mismatch_count` 0：每个请求的输出长度都等于 trace 要求的（AIPerf 按场景要求发 `ignore_eos`）。
- 服务端的设备命中率和 AIPerf 算的理论命中率只差 0.2–0.8 个百分点：DP4 的按前缀选域加上 L1 前缀缓存，基本拿到了全部可能的命中。
- 状态池远不是约束：c32 时 `token_usage` 最大 1.8%（KV 页和 SWA 槽里被请求占着的最多的那种）。是否要 HiCache（P5）：L1 被淘汰的部分几乎没有，按计划的判据 P5 可以降级。
- 4 张卡上 c32 的 output 吞吐 113 tok/s/GPU，P90 交互性 10 tok/s。

SGLang 对照（同一台机器，镜像里的 SGLang 1.0，InferenceMINI recipe 的 TP2 参数，GPU 0–1，不开 DSpark，radix 开）：

| 引擎 | 并发 | 成功 / 总数 | output tok/s/GPU | P90 E2E 归一化交互性 | P50 TTFT（s） | GPU 命中率（服务端 / 理论） |
|---|---|---|---|---|---|---|
| SGLang TP2 | 4 | 340 / 347 | 111.1 | 96.6 | 0.22 | 0.938 / 0.943 |
| SGLang TP2 | 8 | 474 / 489 | 166.0 | 74.0 | 0.38 | 0.957 / 0.962 |
| SGLang TP2 | 16 | 692 / 724 | 279.9 | 72.5 | 0.36 | 0.951 / 0.955 |

差距很大：c8 时每卡吞吐 166 对 33.5（5 倍），P90 交互性 74 对 17。拆开看，SGLang 的 TPOT P50 4.7 ms（`--enable-amd-monokernel` 的 decode），RSInfer 25 ms（DP4+EP4，每层两次 MoRI 交换，为 8K/1K 大并发调的配置）；TTFT P50 0.38 s 对 1.53 s。命中率两边相当，所以差距在 decode 的单步延迟和 prefill 的速度，不在缓存。c32 的 SGLang 点在暂停测试时没跑完。

A/B（单次，FAST，和上表 RSInfer 同配置）：

| 改动 | c8 out tok/s/GPU / P90 交互性 / P50 TTFT | c16 |
|---|---|---|
| 基线 | 33.5 / 17.4 / 1.53 | 60.9 / 14.1 / 2.84 |
| 分词前缀缓存 | 33.4 / 17.8 / 1.64 | 61.3 / 13.4 / 2.78 |
| 分词缓存 + `policy-lpm` | 33.2 / 18.3 / 1.61 | 63.7 / 14.3 / 2.80 |
| 分词缓存 + token budget 16384 | | 53.6 / 13.0 / 2.68 |

分词缓存和 LPM 都在噪声附近（单次，没有 ABAB）；token budget 加大到 16384 明显变差（prefill 一步更长，decode 等得更久）。

## 5. 还没做的

- 测试按要求暂停（2026-12-15 15:40 UTC）：SGLang c32、T2.1 的切块对照（`t21.sh`：token budget 2048，prompt 取 2048 的倍数加 16–100，冷 prefill 和命中前缀切法相同）没跑。
- HiCache 在 ROCm 上：pinned slab 约 5 GiB/s 分配，拷贝 SWA 槽 42–50 GB/s、KV 页 8–42 GB/s（`probe_hicache_rocm.py`）；DS 1017 的布局在引擎上恢复（T5.3）没做。

- T2.1 的切块对照；T2.2 的 512K、1M（要 `--max-context 1048576`，graph 和持久 batch 的代价没量）。
- T2.3、T2.4：`max_context_len` 对 decode TPOT 的影响，槽池压力的 PROBE。
- P4：tool call 的输出解析、和 SGLang 的 token 级对照、GSM8K。

- P5–P7。
