"""Optional process-local CP8 Prefill hooks, registered by the selected plugin.

Keep the framework importable without a Prefill wheel. The projection handler
is only active during a bound local FFN warmup/capture transaction.
"""


def enabled():
    return projection is not None


projection = None
prewarm = None
join_requests = None
warmup_lengths = None
late_attention = None
can_skip_tail = None
