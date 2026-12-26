# DeepSeek V4.1 Flash · C600U 插件 0.3.3+s1.v1

本包提供 CP8 Prefill 与可选的 Decode Indexer 两个独立入口。完整构建、2P1D 部署、
AIME 和性能结果见[MACA 3.11 复测说明](../../migration_reports/DS41F_Fused_Kernel/README.md)。
设备校验见[算子测试](../../test/c600u_ep16/README.md)。

## 构建

在新镜像的仓库根目录中执行。以下命令会用镜像中的 MACA 和 cu-bridge
从源码编译 Prefill 设备库和 INT8 评分库，将包安装到新目录。不要复用旧 wheel 的二进制文件。

```bash
pkg=python/ds41_c600u_prefill_plugin
(cd "$pkg" && sha256sum -c plugin.sha256)
out=$(mktemp -d)
python3 -B "$pkg/build-wheel.py" --build-int8-score --out "$out/wheel"
python3 -B -m pip install --no-index --no-deps --no-compile --target "$out/plugin" "$out"/wheel/*.whl
export PYTHONPATH="$out/plugin:$PWD/python"
source "$pkg/enable-prefill.sh"
```

在已经分配的空闲卡上可以用 `python3 "$pkg/verify-hooks.py" scheduler` 和
`python3 "$pkg/verify-hooks.py" server` 检查插件注册。部分 MACA 依赖在
import 时就查询设备架构。Prefill 进程只选择 `ds41_c600u_prefill`。
2406 融合测试脚本会为 Decode 进程单独选择 `ds41_c600u_indexer`。

## Decode Indexer

本包通过 S1 的 `sglang.srt.plugins` 注册独立入口 `ds41_c600u_indexer`。
新算子、适配代码和 JIT 头文件统一放在 `ds41_c600u_prefill/indexer/`。
不修改、覆盖或在启动时重写 `python/sglang` 中的实现和签名。

- `build-wheel.py --build-int8-score` 将 INT8 评分库编译到 wheel 的
  `indexer/` 子目录。TopK 的两个 JIT 头文件随默认 wheel 发布。
- 2406 融合测试默认同时启用 INT8 Score4 和 Top-K。手动部署时，确保 D 进程
  能导入已安装的 wheel，并设置 `SGLANG_PLUGINS=ds41_c600u_indexer`、
  `SGLANG_DSV4_INDEX_CACHE_TYPE=int8`、`SGLANG_TOPK_V2_MODE=1`、
  `DS41_S1_INT8_SCORE=1` 和 `DS41_S1_INDEX_TOPK=1`。
  切换配置前重启对应的进程，避免沿用先前捕获的计算图。
- 评分路径只接管 MACA INT8 验证请求中满足布局条件的行。FullTopK 和
  SparseTable 共用同一个验证范围，包括分块调用。多个位置可以共享读页，
  每行仍按自身的有效长度和物理页表计算。其余调用由 S1 原函数处理。
- TopK 在 MACA 的 mode 1 下复用 S1 的调度和页表转换，特化 FP32
  分页筛选和稀疏 BF16 小行筛选。确定性请求和其他模式保留 S1 实现。
- `indexer/native.json` 记录各组依赖的原生源码摘要。启动只检查选中的组。
  更换框架版本后先核对接口和索引语义，再更新摘要，重新构建和验证。

## Prefill 执行范围

- S1 继续管理残差、mHC、KV 工作区、index plan、CP 行分片和归约。
  插件安装时先验证 8 个原生模块的源码，再注册 17 个方法替换和 2 个包装。
  目标文件发生变化时需要先核对接口和语义，再重新生成摘要。
- Attention 按当前 CP 分片的行数及可用的 KV 布局选择分组 FlashMLA、
  短输入索引和后半段局部注意力。使用 S1 的共享 KV 工作区与压缩 KV。
  插件为 C600U 的 TP8、交错 CP8、FP8 KV
  Prefill 增加入口，限定常规 extend、每卡 200–6144 行，保留原生已启用的路径。
  第 0–20 层分组 FlashMLA 支持每卡最多 6144 个物理查询行（CP8 对应 48K
  chunk）。有效行数不超过 2048 时沿用原分派。超过 2048 时，640 键走
  宽行掩码核，128 键按滑窗条件选择规则或变长路径。物理行数超限或布局
  不匹配时走原生实现。插件不修改调度器的 chunk 参数。
  使用 48K 时设置 `--chunked-prefill-size=49152 --max-prefill-tokens=49152`。
  需为前向临时张量预留显存，按实际并发和上下文长度配置 KV 池。
  汇编编译输出校验覆盖可执行段。适配多个链接器时仅允许已知的非加载
  `.comment` 标识差异。驱动加载原始 ELF。
- MoE 路径使用 TP8、交错 CP8、EP1、DP1、W128 和 Mega-mHC。每卡行数为 8
  的倍数时，第 0–20 层从 320 行开始，第 21–39 层从 512 行开始，上限
  6144 行。还需满足 `moe/service.py::eligible` 的权重、路由和运行条件。
  6144 对应 48K chunk 的代码上限，实际可用值取决于内存和模型配置。
- 满足条件时按专家拆分 W13，让主段投影与尾段传输重叠，执行 W2、
  跨卡写回和有序归约。共享专家的输出在消费它的主流上分配，辅助流等待后执行 GEMM，主流在合并前等待辅助流完成。短输入按需恢复本地权重布局。局部 FFN 图按实际
  遇到的形状创建，检查权重指针、设备、类型、流和可用内存。图内投影
  仅接收支持的尺度布局。S1 的分层 W4A8 尺度保持原生计算。
- 空闲时可以在一个有限时间窗口内拼接短请求。默认首个窗口 5 ms、后续间隔
  2 ms，总窗口上限 12 ms。已有上一批、达到 chunk 预算、优先级或多模态
  请求等条件会跳过等待。设置 `DS41_CP8_IDLE_JOIN_MS=0` 关闭拼接等待。
  `DS41_CP8_LOCAL_REPLAY=0` 关闭局部图重放。
- `DS41_PREFILL_AUDIT=1` 与 `FLASHMLA_DIAGNOSTICS=1` 同时设置才启用
  诊断。性能测量中保持两者关闭。启动预热和算子错误仍保留必要日志。

Prefill 入口针对固定权重、单机八卡互访、串行前向的 P-only 场景。权重热更换、
多流并发前向、端到端 PD 传输和整模型精度需要独立验证。模拟请求只适合
测量单段吞吐和延迟。
