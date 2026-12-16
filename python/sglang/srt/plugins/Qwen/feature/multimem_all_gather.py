"""Select the existing TP fallback before multicast topology detection."""

from sglang.srt.environ import envs
from sglang.srt.plugins.hook_registry import HookType

_GATHERER = (
    "sglang.srt.distributed.device_communicators.triton_symm_mem_ag.MultimemAllGatherer"
)


def disable_multimem(*args, **kwargs):
    if kwargs.get("enabled", True) and envs.SGLANG_DISABLE_MULTIMEM_ALL_GATHER.get():
        kwargs["enabled"] = False
        return args, kwargs


def hooks():
    return ((f"{_GATHERER}.__init__", disable_multimem, HookType.BEFORE),)
