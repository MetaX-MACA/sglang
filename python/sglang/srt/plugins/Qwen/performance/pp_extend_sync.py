"""Synchronize extend launches in the regular pipeline-parallel loop."""

from contextvars import ContextVar

from sglang.srt.plugins.hook_registry import HookType

_active_pp_scheduler = ContextVar("qwen_active_pp_scheduler", default=None)
_TARGET = "sglang.srt.managers.scheduler_pp_mixin.SchedulerPPMixin"


def around_pp_loop(original, self, *args, **kwargs):
    token = _active_pp_scheduler.set(self)
    try:
        return original(self, *args, **kwargs)
    finally:
        _active_pp_scheduler.reset(token)


def synchronize_extend_launch(
    result, self, mb_id, cur_batch, pp_proxy_tensors, mb_metadata, last_rank_comm_queue
):
    # _pp_launch_batch is shared with PD loops. Preserve the original patch's
    # scope: only launches from this scheduler's regular event_loop_pp.
    if _active_pp_scheduler.get() is self and cur_batch.forward_mode.is_extend():
        _, launch_event = result
        launch_event.synchronize()


def hooks():
    return (
        (f"{_TARGET}.event_loop_pp", around_pp_loop, HookType.AROUND),
        (
            f"{_TARGET}._pp_launch_batch",
            synchronize_extend_launch,
            HookType.AFTER,
        ),
    )
