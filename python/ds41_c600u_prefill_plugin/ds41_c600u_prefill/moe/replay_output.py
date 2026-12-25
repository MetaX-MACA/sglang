"""S1 CP8 local graph output, before row transport performs reduce-scatter."""


def local_rows(output):
    from sglang.srt.models.deepseek_common.moe_transport import MoeFinalize
    from sglang.srt.models.deepseek_v2 import MoEOutput

    # leave_output_sum returns deferred routed/shared pieces. Match
    # MoeTransport.prepare_output for mlp_reduce_scatter=True. The transport
    # receives a Tensor on replay and still performs the one CP reduction.
    if isinstance(output, MoEOutput):
        return MoeFinalize(output).complete(reduce=False)
    return output
