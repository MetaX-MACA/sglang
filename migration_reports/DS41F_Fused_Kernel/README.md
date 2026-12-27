# DS41F · MACA 3.11 融合算子复测

[测试结果](RESULTS.md) · [46 点 Base 对照](comparison.csv) · [100K D-only](donly-100k.csv) · [AIME 成绩](aime.json) · [进程核验](kernels.json) · [算子测试](../../test/c600u_ep16/README.md)

**融合测试默认在 Decode 端同时启用新版 INT8 Score4 和 Top-K。** 直接运行下列命令即可。P1、P2 只加载 `ds41_c600u_prefill`。

代码分支起点为 `b97d5da305`，融合实现来自 `1df8973f9a`。移植范围包括 CP8 Prefill 插件、INT8 Indexer、Decode FlashMLA 和 EP16 MegaMoE。保留基线的 SWA bounded replay、预计算路由和原生稠密索引快捷路径。支持 MACA 3.11 的链接器标识，构建时校验汇编和 ELF 摘要。共享专家在主流分配输出，辅助流执行 GEMM，主流等待后消费，从而允许下一层复用显存。

## 构建和运行

脚本使用 2406 容器的 32 个空闲 C600-U 逻辑设备，16 张双 die 物理卡。默认绑定本机回环地址，P1、P2、D、路由端口分别为 21501、23501、25501、27501。复用相邻目录的 [2406 配置](../DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221/benchkit/profile.json)、进程管理和原始测试客户端。GPU 排列、HCA 和 NUMA 绑定针对该机，移机需核对拓扑。

在仓库根目录执行。构建使用当前提交的 Git 快照，未提交的文件不会进入运行目录。所有构建、请求明细和服务日志均写到代码树外。短路径用于 Engram 的 Unix socket。

```bash
set -eu
kit=migration_reports/DS41F_Fused_Kernel
work=$(mktemp -d /workspace/fk-XXXXXX)
rt=$work/runtime
bash "$kit/build.sh" "$work"
bash "$kit/check_gpu.sh" "$rt" "$work/check" all
bash "$kit/aime.sh" "$rt" "$work/aime"
bash "$kit/bench.sh" "$rt" "$work/perf" all
```

单独对比新测的 Base 时，在同一工作目录准备 2406 Base 运行环境。首次构建后可重复使用。

```bash
ref=migration_reports/DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221
bash "$ref/benchkit/stage.sh" "$work/base"
BASE_RT=$work/base/runtime-0215776cc0
```

### 插件与结果核验

[部署入口](deploy.sh) 为 AIME、短文本、长文本、P-only 和固定 BS 的融合版本选择 `score4_topk`。Decode 加载 `ds41_c600u_indexer`，MXMesh 保持最高搜索优先级。

| Decode 环境变量 | 默认值 |
| --- | --- |
| `DS41_S1_INT8_SCORE` | `1` |
| `DS41_S1_INDEX_TOPK` | `1` |
| `SGLANG_DSV4_INDEX_CACHE_TYPE` | `int8` |
| `SGLANG_TOPK_V2_MODE` | `1` |
| `DS41_INDEXER_AUDIT` | `1` |

- [check_kernels.py](check_kernels.py) 在自动测试结束、服务退出前核验 16 个 Decode rank 的 Score4 首次成功分发及分页和 BF16 两种 Top-K 动态库映射，写入各阶段的 `service-*/kernels.json`。
- [compare.py](compare.py) 读取本轮启动配置、核验记录和各阶段测量数据。插件配置或 rank 覆盖不完整时停止汇总。完整矩阵生成 `$work/perf/comparison-all.csv`，按负载与 2406 Base（运行快照 `0215776cc0`）配对，包含两组吞吐、延迟、变化率和逐轮数据。归档来源和统计口径见[报告](RESULTS.md#base-对照口径)。
- 真实 PD 另从 `client_events.jsonl` 及各轮事件文件计算在途并发，从短文本 `metadata.json` 和长文本 `matrix-result.json` 读取 Decode 采样统计。脚本将结果与 [2406 Base 逐轮记录](base-pd-concurrency.csv) 配对，输出[平均并发数和最高并发数](RESULTS.md#平均并发数和最高并发数)。只汇总已有测试时，保留 `short/pd` 和 `long/pd` 下的请求明细及元数据。
- [check_gpu.sh](check_gpu.sh) 在两个 Indexer 数值测试中都同时开启 Score4 和 Top-K，分别校验评分和筛选结果。

### 手工部署和依赖

只启动真实 PD 服务可运行 `bash "$kit/deploy.sh" "$rt" "$work/manual" short`。就绪后访问 `http://127.0.0.1:27501`，Ctrl-C 或创建 `$work/manual/service-short/STOP` 停止。启动器持有主机锁，退出时只停止本次创建的服务并用 `mx-smi` 检查进程。测试入口会自动启停各阶段，按 `short`、`long`、`fixed` 也可以分开运行。每个阶段使用新的服务目录。三阶段均完成后，运行 `python3 "$kit/compare.py" "$work/perf" all` 生成 46 点表。

环境依赖包括容器内的 MACA 3.11、cu-bridge、PyTorch 2.10、DeepGEMM 0.7、Triton 3.6、Rust 扩展、Mooncake、SGLang Router、MXMesh 1.0.0+git6fc8e09torch2.10 和下表中的本机资源。

| 变量 | 用途 |
| --- | --- |
| `MXMESH_DIR` | MXMesh 兼容包所在目录，D 端检查版本和 Buffer 实现 |
| `AIME_MODEL` / `PERF_MODEL` | 分别指向 Flash-1214 和 Flash-1017 权重 |
| `AIME_TOOLS` | 含 `rounds.py`、`eval/run_eval.py`、`eval/score.py` 和 `eval/data/aime_2026.jsonl` 的评测目录，执行前校验数据 SHA-256 |
| `DS41_HOST_LOCK` | 主机各任务共用的已有锁文件 |
| `DECODE_ISA_ARCHIVE` | 可选。构建时提供匹配的 Decode ISA 生成器源码包以运行附加的 Decode FlashMLA 校验，主矩阵无需该包。输入 SHA-256 由 [prepare_isa.py](../../benchmark/disaggregation/c600u_s1_v1_31/prepare_isa.py) 固定 |

## 单独复测 P-only

[闭环客户端](p_only.py)在两个 Prefill 实例间平分并发槽，每槽完成一个请求后立即补发。每个长度先清缓存，长文本再逐实例预热共享前缀。正式请求仅发往 P，D 参与前缀预热。每轮预先生成并序列化输入，使用独立 HTTP 连接，记录从发出请求到收到首 token 的时间。每档先预热一轮，再执行 3 轮。请求失败、缓存命中偏离目标、并发未达标或两组输入摘要不匹配时，脚本会报错。

沿用上面的 `kit`、`work` 和 `rt`。仅测融合版本可运行第一行，默认与[本报告附带的 2406 Base 闭环结果](p-only.json)配对。如需重跑 Base，将 `BASE_RT` 指向 [2406 构建脚本](../DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221/benchkit/stage.sh)生成的 `0215776cc0` 运行目录。第三行直接比较两组新测量。最后一行需要上面的完整矩阵，用新测量替换其中的 P-only，保留其余 32 个点。

```bash
bash "$kit/bench.sh" "$rt" "$work/p-fused" p-only
bash "$kit/bench.sh" "$BASE_RT" "$work/p-base" p-only-base
python3 "$kit/compare.py" "$work/p-fused" p-only --p-only-base "$work/p-base"
python3 "$kit/compare.py" "$work/perf" all --p-only-out "$work/p-fused" --p-only-base "$work/p-base"
```

`p-only/short.json` 和 `p-only/long.json` 保存每档实际耗时、在途请求累计时间、并发峰值、输入摘要和 TTFT。输入吞吐按总 token 数除以正式轮总时长计算。汇总按同一窗口校验输入吞吐、实测平均在途数与平均 TTFT 的关系。旧的固定速率 P-only 行不参与汇总。

## 100K D-only 与 950DT 对照

[运行脚本](donly_100k.sh)按 2406 参考实验串行部署 Base 和融合版本，仅启动 Decode。使用 TP16/EP16/DP16、上下文上限 131,072、100,000 输入、1,024 输出、FP8 E4M3 KV 和模拟 bootstrap。每 rank BS 8、16、32、64 共用上限 64 和静态显存比例 0.65。BS 128 单独以 0.80 启动，上限 128。融合版本开启新版 INT8 Score4 和 Top-K。

```bash
bash "$kit/donly_100k.sh" "$BASE_RT" "$rt" "$work/d100k"
python3 "$kit/compare_100k.py" "$work/d100k"
```

运行脚本结束时会自动汇总。第二行可独立重算已完成的结果。复用 [100K 客户端](../DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221/950DT/scripts/kit/bench.py)及 [950DT 参考表](../DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221/950DT/DP16/reference.csv)。每档 1 轮预热和 3 轮正式测量。所有请求均处于输出第 128 至 895 个 token 的区间时，要求全部 rank 同时满载，连续至少 4 个采样点且覆盖至少 1.5 秒。按区间内增量 token 数除以时长计算稳态吞吐。三轮取算术均值。请求正常完成但未形成公共稳态窗口时，客户端对该轮最多重试两次，原记录留在运行目录。若用全新服务重跑整档，汇总器只接受原始轮次缺少有效窗口的替换，目录名为 `<base|fused>-<BS>-repeat`。在图捕获或预热阶段显存不足的档位单独标记，不填吞吐。

如果任一版本在 BS 128 启动时显存不足，脚本会保留该记录，再对两个版本各测一次 `128_only` 配置。仅捕获每 rank BS 128 的图，静态显存比例设为 0.791，图和请求上限仍为 128。结果放入 `base-128-reserve` 和 `fused-128-reserve`。汇总和[逐轮 CSV](donly-100k-rounds.csv) 通过 `graph_profile` 区分 `default` 与 `128_only`。

## 运行路径和统计口径

- P1/P2 各 TP8/CP8，共享 Engram，分块和最大预填充均为 32,768，静态显存比例 0.80。显式选择 `ds41_c600u_prefill`，保留短输入的打包布局，关闭额外拼接等待及 FFN 局部图回放。
- D 端 TP16/EP16/attention-DP16，启用 `DS41_C600U_EP16=1`。模型、并行和量化条件由 [policy.py](../../python/sglang/srt/layers/moe/c600u_ep16/policy.py) 检查。未设置开关的普通服务不依赖编译产物。基线 mHC 接口在移交 FP8 时保留 BF16 张量。草稿模型继续使用 MXMesh。
- [build.sh](build.sh) 从源码构建 10 个 EP16 特化库及包含 INT8 评分库的 Prefill wheel。主矩阵使用原生 Decode Attention，关闭可选 relay。
- AIME 2026 通过 Chat Completions，`reasoning_effort=max`，每题一次，DSPARK 3+1 自然接受。性能测试均为 DSPARK 3+1，`match-expected` 模拟接受长度 3.25。
- 真实 PD 和 D-only 的短输入 1,024，BS 16、32、64、128、256，每档 3 轮。长输入 64,000、75,000、128,000，各 2、4、6 请求/秒，每点 384 个正式请求，两类测试生成 1,024 token。真实 PD 和 P-only 的长文本使用按页对齐的 90% 共享前缀。
- P-only 生成 1 个 token。短文本全局并发依次为 16、32、64、128、256，每轮 128、128、256、512、1,024 条请求。长文本用相同三档长度，全局并发 2、4、6，每轮 48 条请求。
- 64K 固定 BS 只启动 D，每 rank BS 1、2、4、8，各 1 轮预热和 3 轮正式测量。P-only 比较逻辑输入吞吐，固定 BS 比较稳态输出吞吐，其余为输出吞吐。
