# C600-U 融合算子测试

在仓库根目录运行。构建和 2P1D 参数见[复测说明](../../migration_reports/DS41F_Fused_Kernel/README.md)。

## CPU 单元测试

```bash
source migration_reports/DS41F_S1_v1_Prefill_MegaMoE_DP16_20261221/benchkit/activate.sh
MACA_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 \
  python3 -B -m unittest discover -s test/c600u_ep16 -p 'test_*.py' -v
```

测试覆盖 CP8 分块、预热和请求合批、框架源码摘要、DSPARK 草稿加载、INT8 因果长度、图回放选择、输入 ID 转换、EP16 分桶、转发编译选项和 2406 启动配置。输入转换用例会临时编译 CPython 扩展。

## 设备数值校验

```bash
kit=migration_reports/DS41F_Fused_Kernel
work=$(mktemp -d /workspace/fk-XXXXXX)
bash "$kit/build.sh" "$work"
bash "$kit/check_gpu.sh" "$work/runtime" "$work/check" all
```

- `single` 使用逻辑 GPU 0，校验插件挂接、CP8 FlashMLA 采样结果与 FP32 参考、INT8 Score4 和 Top-K 的图回放。两个 Indexer 测试进程均同时开启两项插件开关。构建时如提供匹配的 `DECODE_ISA_ARCHIVE`，还会校验可选 Decode FlashMLA。
- `ep16` 使用部署配置的 16 个 Decode rank。加载第 20 层，在每 rank BS 1、2、4、8、16、32、64、128 下检查目标验证与单 token 路径。验证使用 4 行/请求。CPU W4A8 参考使用相同门控输入比对 128 个 rank 输出。
- `all` 依次执行以上两组。原始张量、回放记录和设备状态只写入工作目录。请和服务分时运行。

[融合实现](../../python/sglang/srt/layers/moe/c600u_ep16/)按全局行数选择核，最大每 rank 512 行。只有开启 `DS41_C600U_EP16=1` 且满足 `policy.supports_decode` 的主模型才会调用。草稿模型沿用原生通信路径。
