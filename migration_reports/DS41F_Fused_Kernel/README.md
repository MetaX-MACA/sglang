# DS41F · MACA 3.11 融合算子复测

[Score4 + Top-K 联合复测](score4_topk/RESULTS.md) · [联合复测 CSV](score4_topk/comparison.csv) · [原生 Indexer 结果](RESULTS.md) · [原生 Indexer CSV](comparison.csv) · [2406 历史报告](../DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221/DS41F-2406.md) · [数值校验](../../test/c600u_ep16/README.md)

基线为 `b97d5da305`，融合实现来自 `1df8973f9a`。移植范围包括 CP8 Prefill 插件、INT8 Indexer、Decode FlashMLA 和 EP16 MegaMoE。保留基线的 SWA bounded replay、预计算路由和原生稠密索引快捷路径。支持 MACA 3.11 的链接器标识，构建时校验汇编和 ELF 摘要。共享专家在主流分配输出，辅助流执行 GEMM，主流等待后消费，从而允许下一层复用显存。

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

### 同时启用 Decode INT8 Score4 和 Top-K

上面示例默认使用原生 Indexer。联合复测使用同一个构建步骤，在新的结果目录中执行下列命令。脚本只为 Decode 添加插件目录，保留 MXMesh 搜索优先级，P1/P2 继续使用原有 Prefill 插件。

```bash
export DS41_BENCH_INDEXER=score4_topk
out=$work/score4_topk
bash "$kit/aime.sh" "$rt" "$out/aime"
bash "$kit/bench.sh" "$rt" "$out/perf" all
python3 "$kit/compare.py" "$out/perf" all --native-indexer "$kit/comparison.csv"
unset DS41_BENCH_INDEXER
```

`DS41_BENCH_INDEXER=score4_topk` 选择 `ds41_c600u_indexer`，同时设置 `DS41_S1_INT8_SCORE=1`、`DS41_S1_INDEX_TOPK=1`、`SGLANG_DSV4_INDEX_CACHE_TYPE=int8` 和 `SGLANG_TOPK_V2_MODE=1`。每阶段检查 16 个 Decode 调度进程的 Score4 首次调用和两种 Top-K 动态库映射，结果写入各服务目录的 `kernels.json`。切换 Indexer 需要重启服务。完整的对照表为 `$out/perf/comparison-all.csv`。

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

## 运行路径和比较口径

- P1/P2 各 TP8/CP8，共享 Engram，分块和最大预填充均为 32,768，静态显存比例 0.80。显式选择 `ds41_c600u_prefill`，保留短输入的打包布局，关闭额外拼接等待及 FFN 局部图回放。
- D 端 TP16/EP16/attention-DP16，启用 `DS41_C600U_EP16=1`。模型、并行和量化条件由 [policy.py](../../python/sglang/srt/layers/moe/c600u_ep16/policy.py) 检查。未设置开关的普通服务不依赖编译产物。基线 mHC 接口在移交 FP8 时保留 BF16 张量。草稿模型继续使用 MXMesh。
- [build.sh](build.sh) 从源码构建 10 个 EP16 特化库及 Prefill wheel，包括可选 INT8 评分库。两套配置均使用原生 Decode Attention，关闭可选 relay。默认配置使用原生 Indexer。可选 INT8、TopK 的独立校验由 [check_gpu.sh](check_gpu.sh) 执行。
- AIME 2026 通过 Chat Completions，`reasoning_effort=max`，每题一次，DSPARK 3+1 自然接受。性能测试均为 DSPARK 3+1，`match-expected` 模拟接受长度 3.25。
- 短输入 1,024，BS 16、32、64、128、256，每档 3 轮。长输入 64,000、75,000、128,000，各 2、4、6 请求/秒，每点 384 个正式请求，真实 PD 和 P-only 使用按页对齐的 90% 共享前缀。每个长度开始时各端清一次缓存。PD、D-only 生成 1,024 token，P-only 仅生成首 token。
- 64K 固定 BS 只启动 D，每 rank BS 1、2、4、8，各 1 轮预热和 3 轮正式测量。P-only 比较逻辑输入吞吐，固定 BS 比较稳态输出吞吐，其余为输出吞吐。历史对照取自 [DS41F-2406.csv](../DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221/DS41F-2406.csv)，不混入 100K 补测或 950DT 对照。
- `check_kernels.py` 检查本轮调度进程的动态库映射。联合复测还核对每个进程的 Score4 成功分发记录，可能发生在计算图捕获时。这些记录无法统计每层命中率。短题可能低于 CP8 融合 MoE 阈值。性能和精度的使用范围见[本轮结果](RESULTS.md)。
