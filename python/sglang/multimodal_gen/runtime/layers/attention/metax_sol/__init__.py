"""MiniMax-H3 K8/response16/local16 SOL attention."""

# Also read via runpy by the source build hook before sglang is installed.
REQUIRED_EXTENSIONS = (
    "online.so",
    "sol_attn_fp8.so",
    "select_proxy.so",
    "anchor_proxy.so",
    "quantization/sol_attn_fp8.so",
)
