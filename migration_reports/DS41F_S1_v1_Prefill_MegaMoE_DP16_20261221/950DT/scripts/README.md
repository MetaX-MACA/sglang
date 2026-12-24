# DS41F 100K 独立 Decode 的 Base 复测

[完整报告](../../DS41F-2406.md) · [本次逐点结果](../comparison.csv) · [服务参数和显存记录](../evidence/services.json)

本目录保留 Base 的 100K 发压、服务配置校验和汇总工具。输入 100,000 tokens，输出 1,024，DSPARK 3+1，模拟接受长度 3.25。运行前按[主目录说明](../../README.md)在 36 节点 2406 容器准备 MXMesh，确认设备空闲。从报告根目录执行以下命令。复用主矩阵中相同的环境、管理器和客户端文件，结果写入新的工作目录。

```bash
set -eu
export MXMESH_DIR=/workspace/mxmesh-6fc8e09-py310
work=$(mktemp -d /workspace/test_1223/ab23/rep-XXXXXX)
bash benchkit/stage.sh "$work"
mkdir "$work/cmp950"
cp -a 950DT/scripts/kit "$work/cmp950/"
kit="$work/cmp950/kit"
cp benchkit/activate.sh benchkit/manager.py benchkit/profile.json "$kit/"
mkdir "$kit/client"
cp benchkit/donly_client/fixed_bs.py benchkit/donly_client/pd_concurrency.py "$kit/client/"
cp 950DT/scripts/summarize950.py "$work/"
bash "$kit/series.sh"
cat "$work/cmp950/status"
(cd "$work/cmp950" && python3 -B ../summarize950.py)
```

[队列](kit/series.sh)依次运行 DP16 BS 8、16、32、64，DP8 BS 8、16、32，以及单独的 DP8 BS 64。每次部署都检查空闲状态并在退出后检查 GPU 进程。队列会记录各组退出码，实际状态以 status、各组 run.log 和各轮 summary.json 为准。本次 DP8 BS 64 预热完成 512 条请求，峰值并发 256，未计入正式结果。

DP16 BS 128 属于单独的容量测试。本次 Base 在首次捕获 target verify 图时显存不足，未得到吞吐值。需要复核该限制时，可在同一工作目录下执行下列命令。该命令不在上面的常规队列内。

```bash
bash "$kit/run.sh" base 16 128 0.80 128
```

[汇总脚本](summarize950.py)逐请求核对输入摘要、路由和输出长度，按各 rank 的并发采样复算稳态速度。原始 trace 留在测试节点，报告附[逐轮数据](../evidence/rounds.csv)、[逐请求窗口增量](../evidence/requests.csv)和[并发采样](../evidence/concurrency.csv)。rep=0 为预热，正式轮取三轮均值。950DT 使用[图上参考值](../reference.csv)，BS 128 可用 [读图脚本](../DP16/read950_bs128.py)复核。

## C600U 统计口径

C600U 每张物理卡有 2 个 die，每个 die 对应一个逻辑 GPU，本次测试每个逻辑 GPU 对应一个 attention-DP rank。`dp` 是逻辑 GPU 数，`physical_cards` 等于 dp / 2。`bs` 和 `bs_per_rank` 都是每 rank 的目标并发，`requests_per_card` 是两倍的 BS。`system_tps` 除以物理卡数得到 `card_tps`，除以 dp 得到 `logical_gpu_tps`，除以稳态总并发得到 `user_tps`。未形成稳态的配置不填吞吐。

`comparison.csv` 内的 `ref_card`、`ref_user`、`pct_950dt_card` 和 `pct_950dt_user` 按每 rank BS 对齐。占比以百分数表示。950DT 按每卡一个 rank 计，其速度与吞吐分别取图上的两轴读数。原始历史文件中 tok_s_gpu 表示每个逻辑 GPU 的吞吐，汇总对比表内的历史每卡数值已换算到物理卡。
