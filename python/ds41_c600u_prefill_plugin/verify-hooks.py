"""Run in the approved C600U image with the frozen native SGLang on PYTHONPATH."""

import argparse
from importlib import import_module
from importlib.metadata import entry_points
from importlib.resources import files
import inspect
import json
from pkgutil import resolve_name


ENTRY = "ds41_c600u_prefill"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry_process", choices=("server", "scheduler"))
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    names = {entry.name for entry in entry_points(group="sglang.srt.plugins")}
    assert ENTRY in names, "The Prefill wheel entry point was not installed"
    payload = json.loads(
        files(ENTRY).joinpath("payload.json").read_text(encoding="utf-8")
    )
    targets = [
        f"{module}.{name}"
        for module, record in payload.items()
        for name in record["targets"]
    ]
    boundary = {
        "server": "sglang.launch_server",
        "scheduler": "sglang.srt.managers.scheduler",
    }
    import_module(boundary[args.entry_process])
    from sglang.srt.plugins import load_plugins
    from ds41_c600u_prefill.attn.attention_prefill import around_hooks

    attention = dict(around_hooks())

    before = (
        {target: resolve_name(target) for target in [*targets, *attention]}
        if args.native
        else {}
    )
    from sglang.srt.layers.quantization import fp8

    original_reblock = getattr(fp8, "_fp8_128_enabled", None)
    has_reblock = hasattr(fp8.Fp8LinearMethod, "_convert_to_block_128")
    load_plugins()
    assert has_reblock and fp8._fp8_128_enabled is original_reblock
    assert original_reblock("model.layers.0.attn.wqkv_a")
    replacements = {}
    for target in targets:
        implementation = resolve_name(target)
        if args.native:
            assert implementation is before[target], target
        else:
            replacement = inspect.getclosurevars(implementation).nonlocals["hook"]
            assert inspect.unwrap(replacement).__code__.co_filename.startswith(
                f"<{ENTRY}:"
            ), target
            replacements[target] = replacement
    if not args.native:
        for target, hook in attention.items():
            assert (
                inspect.getclosurevars(resolve_name(target)).nonlocals["hook"] is hook
            ), target
        from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager

        manager = "sglang.srt.disaggregation.mooncake.conn.MooncakeKVManager"
        constructor = replacements[f"{manager}.__init__"]
        send = replacements[f"{manager}._send_kvcache_generic"]
        assert (
            inspect.getclosurevars(constructor).nonlocals["__class__"]
            is MooncakeKVManager
        )
        assert "stage_device_kv" in inspect.signature(send).parameters
    elif any(resolve_name(target) is not before[target] for target in attention):
        raise AssertionError("Disabled Prefill plugin changed an Attention hook")
    mode = "disabled" if args.native else "enabled"
    print(
        f"{args.entry_process}: verified {len(targets) + len(attention)} Prefill hook targets ({mode})"
    )


if __name__ == "__main__":
    main()
