# DS41F C600U 36 节点 2406 复测

本目录收录 36 节点 2406 容器的 DS41F 性能与精度结果，以及 Base 性能和 AIME 测试脚本。融合分支的实测数据、参数和补丁用于结果复核。脚本仅启动 Base。

| 内容 | 入口 |
| --- | --- |
| Base 与融合分支的性能、精度和异常分析 | [完整报告](DS41F-2406.md) · [46 点 CSV](DS41F-2406.csv) · [离线图表](view.html) |
| Base 与历史 2404 对照 | [Base 报告](S1_COMPARISON.md) · [Base 数据](base/S1_COMPARISON.csv) |
| 主矩阵、64K 固定 BS 与 AIME | [Base 入口](benchkit/base.sh) · [运行环境](benchkit/stage.sh) · [AIME 入口](aime2406/run-aime.sh) |
| 100K 独立 Decode 与 950DT | [DP8 图](950DT/DP8/DP8-vs-950DT.png) · [DP16 图，含 BS 128](950DT/DP16/DP16-vs-950DT.png) · [数据](950DT/comparison.csv) · [Base 复测](950DT/scripts/README.md) |

以下配置和命令对应 Base 主矩阵、64K 固定 BS 与 AIME。100K 的输入、图上限和显存比例见单独的复测说明。

Base 服务源码锁定在 codex/sglang-36-2406-25b72205c3 的 0215776cc0ae03e258f342a5e5b6e17706de0bc9。客户端来自 codex/v1.0.0-s1-prefill-megamoe-20261221 的 663ae5f4a84d90afc34aa08d459e4c997cf6b615 同名目录。历史数据取该版本 S1_COMPARISON.csv 各项 Base 列及 S1_COMPARISON.md 的 64K 固定 BS 表。未包含融合算子测试脚本。

C600U 每张物理卡有 2 个 die，每个 die 对应 1 个逻辑 GPU。独立 Decode 的 DP8 和 DP16 分别使用 4 张和 8 张物理卡。950DT 对照表按相同每 rank BS 比较每物理卡吞吐。

## 测试条件

| 项目 | AIME 2026 | Base 性能 |
|---|---|---|
| 模型 | Flash-1214 | Flash-1017 |
| DSPARK | 3+1，自然接受 | 3+1，match-expected，期望接受长度 3.25 |
| 服务 | 2P1D，Chat，reasoning_effort=max | 主矩阵 2P1D，固定每 rank BS 只启动 D |
| P | TP8/CP8，两实例共享 Engram，Radix 开，HiCache 关 | 同左 |
| D | TP16/EP16/attention-DP16，静态显存比例 0.65 | 短文本 0.72、512 请求、graph BS 32，长文本与固定 BS 0.85、128 请求、graph BS 8 |

P 每个实例的 chunked_prefill_size 和 max_prefill_tokens 均为 32768，设置 PYTORCH_ALLOC_CONF=expandable_segments:True 及 SGLANG_KV_CACHE_NON_EXPANDABLE=1。D 清除这两项及旧名 PYTORCH_CUDA_ALLOC_CONF。P、D 均启用 MX_ENABLE_DEEP_GEMM_OPS=1、overlap、FP8 KV、INT8 索引和 W128。P 排除 mtp.0 至 mtp.2 的整个 attn，D 只排除三层 attn.wkv。沿用原始场景的请求策略，启用 D 快速输入打包，CP8 的额外等待和多长度启动预热保留为可选项。

2406 的 MACA 运行库使用 /opt/maca 和 /opt/maca/tools/cu-bridge/lib。MXSHMEM_IB_DISABLE_DMABUF=0 用于 DeepEP 的 RDMA 注册。AIME 使用容器原生 DeepEP，D 的 MACA_EXT_DIRECT_DISPATCH=0。Base 使用 MXMesh，P、D 均按来源 site.env 设置 MACA_EXT_DIRECT_DISPATCH=1。D 端保持 --moe-a2a-backend=deepep，兼容入口由 MXMesh 提供。每个 D rank 的调度容量为 128 tokens，短文本最大图 BS 为 32，验证宽度为 4。Base 各阶段启动前检查路径和 Buffer 类型。stage.sh 从锁定版本导出 Python 源码，补入本镜像的 Rust 扩展，编译输入打包扩展，并生成镜像版本和文件摘要。启动时核对快照。

## 运行

在 36 节点 2406 容器中，确认 32 个逻辑 GPU（16 张物理卡）空闲，使用部署目录所在文件系统有空间的短路径。下面的命令从本目录执行，依赖该节点已有权重、评测工具、跨任务锁文件及网卡配置。Base 和 AIME 串行执行，分别保存服务、客户端和 GPU 清理记录。

```bash
set -eu
whl=/workspace/mxmesh-1.0.0+git6fc8e09torch2.10-cp310-cp310-linux_x86_64.whl
echo "299aee3ecb4412fe9e9d22b92f941891dcfce2fafcc1878cb103a562a78fa4a1  $whl" | sha256sum -c -
export MXMESH_DIR=/workspace/mxmesh-6fc8e09-py310
if ! test -d "$MXMESH_DIR"; then
    /opt/conda/bin/python3 -m pip install --no-index --no-deps --target "$MXMESH_DIR" "$whl"
fi
work=$(mktemp -d /workspace/test_1223/ab23/rep-XXXXXX)
bash benchkit/stage.sh "$work"
cp -a aime2406/node36_chat aime2406/run-aime.sh aime2406/source-commit "$work/"
ln -s /workspace/test_1223/ab23/aime_chat "$work/aime_chat"
mkdir "$work/results"
bash "$work/run-aime.sh"
bash benchkit/base.sh "$work/runtime" "$work/base" all
```

AIME 只跑 1 轮，每题 1 次，30 道题，原始数据和评分工具来自 ab23/aime_chat，结果写入 score/verified-summary.json。服务配置、权重、数据摘要和三端参数先经过校验。Base 总是检查服务实际配置，短文本、长文本及固定 BS 分阶段启停，每次清理只处理本次 manager 启动的子进程。

## 性能数据

- 主矩阵有 15 个短文本点和 27 个长文本点。每个输入长度开始时对三端各清一次缓存。短文本输入 1024，BS 16、32、64、128、256，各测 3 轮。长文本输入 64000、75000、128000，每秒 2、4、6 个请求，每点 384 个正式请求，PD 和 P-only 使用按页对齐的共享前缀。PD、D-only 固定输出 1024，P-only 只返回首 token。
- 64K D-only 每 rank BS 为 1、2、4、8，固定 16 个 rank，每档 1 轮预热和 3 轮正式测试。3.25 为模拟期望，保留每轮 verify 次数和实测接受长度。
- 历史 Base 为 16K 分块、DSPARK 5+1、模拟接受 4、P 开 HiCache。硬件环境、代码和配置的变化同时存在，比较仅反映整套部署。
- 复算时在原始输出目录保留客户端的事件和并发日志，依次运行 benchkit/donly_client/summarize_fixed_bs.py、benchkit/bench/s1_report.py 和 benchkit/compare.py，第一个脚本传入输出目录下的 fixed 目录，后两个传入整个输出目录。
