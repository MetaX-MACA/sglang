"""SGLang 0.5.21 DSV4.1 version and ABI evidence for the opt-in P adapter."""

from functools import lru_cache
from pathlib import Path
from importlib import metadata, util
import hashlib, json

VERSION = "0.5.21+detached.1eabb92dcb.maca3.10.0.21.dsv41"
FILES = {
    "srt/models/deepseek_v4.py": "d2318d9c97971e1c6f17f74f80a250563dc7ca17236cf57daa03c2fa5b6eabd1",
    "srt/mem_cache/deepseek_v4_memory_pool.py": "ebf649eacfe08667afaabc7959e82c89f1bc5b1eecdb79c624bbcee1f5578746",
    "srt/environ.py": "b0ba2c447ef016a711872281b4501bd9a40935e0053ba4c1a5a983ffe125c613",
    "srt/configs/deepseek_v41.py": "23ffdb2c0201b449963f83dca9b9783decceb57f5a1ab5bf49bbae77faddf63e",
    "_version.py": "bf10df8709d6b3e57a2b3a20f44b0f33088e97f5433e642904bd86e24f412c0c",
    "srt/layers/attention/deepseek_v4_backend.py": "8973e3020c1567314a91b4155719138303e2c8ed8c1ec9b9a4285a75fc18248c",
    "srt/layers/attention/dsv4/sparse_prefill_utils.py": "369522ca2e5d1a1a9cdcf3edc5edd0dd19a2f00ab77aa01251716ec25d4896dc",
    "srt/layers/cp/interleave.py": "6ab7cdc3a8ad8f6ba5c04c6c1d878f5f2bf9f786070146e332d3ab25ab0292fb",
}


def prove():
    root = Path(util.find_spec("sglang").origin).resolve().parent
    files = {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in FILES}
    version = metadata.version("sglang")
    if files != FILES or version != VERSION:
        raise RuntimeError("SGLang version or original source mismatch")
    return dict(
        root=str(root),
        version=version,
        sha256=files,
        sgl_kernel=metadata.version("sglang-kernel"),
    )


@lru_cache(None)
def matches_runtime():
    import sglang

    return sglang.__version__ == VERSION


if __name__ == "__main__":
    print(json.dumps(prove(), sort_keys=True, indent=2))
