"""MetaX norm custom-op regressions, independent of a server/model launch.

Run: python3 test/srt/test_metax_norm_graph.py -v
GPU cases require the MetaX torch/FlashInfer/SGLang environment. Missing torch,
CUDA-compatible GPU, or a non-MetaX platform is an explicit skip; errors importing
layernorm on a MetaX GPU or compiling/capturing its ops must fail the tests.
"""

import ast
from pathlib import Path
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


LAYERNORM = (
    Path(__file__).resolve().parents[2]
    / "python/sglang/srt/layers/layernorm.py"
)
OP_NAMES = ("gemma_rmsnorm", "gemma_fused_add_rmsnorm", "rmsnorm")


class TestMetaxNormRegistration(unittest.TestCase):
    """Keep basic contract checks runnable even on a torch-free management node."""

    def test_custom_op_mutation_declarations(self):
        tree = ast.parse(LAYERNORM.read_text())
        found = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef) or node.name not in OP_NAMES:
                continue
            for decorator in node.decorator_list:
                if not isinstance(decorator, ast.Call):
                    continue
                if ast.unparse(decorator.func) != "torch.library.custom_op":
                    continue
                self.assertEqual(
                    ast.literal_eval(decorator.args[0]), f"sglang::maca_{node.name}"
                )
                mutation = next(
                    kw.value for kw in decorator.keywords if kw.arg == "mutates_args"
                )
                found[node.name] = ast.literal_eval(mutation)
        self.assertEqual(
            found,
            {
                "gemma_rmsnorm": (),
                "gemma_fused_add_rmsnorm": ("input", "residual"),
                "rmsnorm": (),
            },
        )

    def test_internal_calls_use_the_wrapped_api(self):
        tree = ast.parse(LAYERNORM.read_text())
        names = set(OP_NAMES) | {"sgl_rmsnorm"}
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in names
        ]
        self.assertTrue(calls)
        for call in calls:
            with self.subTest(line=call.lineno, name=call.func.id):
                # These are internal adapters, not replacements for the entire
                # public FlashInfer API (including out/enable_pdl).
                self.assertEqual(call.keywords, [])
                expected = 4 if call.func.id == "gemma_fused_add_rmsnorm" else 3
                self.assertEqual(len(call.args), expected)


class TestMetaxNormGraph(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch is None:
            raise unittest.SkipTest("torch is not installed")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA-compatible GPU is not available")

        from sglang.srt.utils.common import is_maca

        if not is_maca():
            raise unittest.SkipTest("requires MetaX FlashInfer kernels")

        # Do not hide broken registration/imports behind a skip on the target.
        from sglang.srt.layers import layernorm

        cls.norm = layernorm

    def assert_outputs_close(self, actual, expected, dtype):
        tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-3
        torch.testing.assert_close(
            actual, expected, rtol=tolerance, atol=tolerance
        )

    def check_op(self, name):
        op = getattr(self.norm, name)
        native = getattr(self.norm, f"_maca_{name}")
        fused = name == "gemma_fused_add_rmsnorm"
        eps = 1e-5

        def apply(input, residual, weight):
            if fused:
                op(input, residual, weight, eps)
                return input, residual
            return op(input, weight, eps)

        def reference(input, residual, weight):
            if fused:
                result = native(input, residual, weight, eps)
                self.assertIsNone(result)
                return input, residual
            return native(input, weight, eps)

        for dtype in (torch.bfloat16, torch.float16):
            for shape in ((1, 128), (17, 4096)):
                with self.subTest(op=name, dtype=dtype, shape=shape):
                    x = torch.randn(shape, device="cuda", dtype=dtype)
                    residual = torch.randn_like(x)
                    weight = torch.randn(shape[-1], device="cuda", dtype=dtype)
                    original_weight = weight.clone()
                    expected = reference(x.clone(), residual.clone(), weight)

                    eager_x, eager_residual = x.clone(), residual.clone()
                    eager = apply(eager_x, eager_residual, weight)
                    self.assert_outputs_close(eager, expected, dtype)
                    if fused:
                        self.assertIs(eager[0], eager_x)
                        self.assertIs(eager[1], eager_residual)
                        self.assert_outputs_close(eager_residual, x + residual, dtype)
                    else:
                        self.assert_outputs_close(eager_x, x, dtype)
                        self.assert_outputs_close(eager_residual, residual, dtype)
                        self.assertNotEqual(eager.data_ptr(), eager_x.data_ptr())

                    # Default Inductor backend: no eager backend or graph-break
                    # fallback can make this pass in place of a real compile.
                    # Each op/dtype/shape is an independent case, not a test
                    # of Dynamo's per-code-object recompilation budget.
                    torch.compiler.reset()
                    compiled = torch.compile(apply, backend="inductor", fullgraph=True)
                    static_x, static_residual = x.clone(), residual.clone()
                    actual = compiled(static_x, static_residual, weight)
                    self.assert_outputs_close(actual, expected, dtype)
                    if fused:
                        self.assert_outputs_close(static_x, expected[0], dtype)
                        self.assert_outputs_close(static_residual, expected[1], dtype)
                    else:
                        self.assert_outputs_close(static_x, x, dtype)
                        self.assert_outputs_close(static_residual, residual, dtype)

                    # Complete compilation/JIT and warm up on a side stream
                    # before capture. Reset both mutated inputs every time.
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            static_x.copy_(x)
                            static_residual.copy_(residual)
                            compiled(static_x, static_residual, weight)
                    torch.cuda.current_stream().wait_stream(stream)
                    static_x.copy_(x)
                    static_residual.copy_(residual)
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        graph_output = compiled(static_x, static_residual, weight)

                    # Different values at stable addresses detect stale capture
                    # outputs as well as missing input/residual mutations.
                    for _ in range(2):
                        next_x = torch.randn_like(x)
                        next_residual = torch.randn_like(residual)
                        expected = reference(
                            next_x.clone(), next_residual.clone(), weight
                        )
                        static_x.copy_(next_x)
                        static_residual.copy_(next_residual)
                        graph.replay()
                        torch.cuda.synchronize()
                        self.assert_outputs_close(graph_output, expected, dtype)
                        if fused:
                            self.assert_outputs_close(static_x, expected[0], dtype)
                            self.assert_outputs_close(
                                static_residual, expected[1], dtype
                            )
                        else:
                            self.assert_outputs_close(static_x, next_x, dtype)
                            self.assert_outputs_close(
                                static_residual, next_residual, dtype
                            )
                    torch.testing.assert_close(weight, original_weight, rtol=0, atol=0)

    def test_gemma_rmsnorm(self):
        self.check_op("gemma_rmsnorm")

    def test_gemma_fused_add_rmsnorm(self):
        self.check_op("gemma_fused_add_rmsnorm")

    def test_rmsnorm(self):
        self.check_op("rmsnorm")

    def test_fake_tensor_and_mutation_schema(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            x = torch.empty((17, 128), device="cuda", dtype=torch.bfloat16)
            residual = torch.empty_like(x)
            weight = torch.empty(128, device="cuda", dtype=x.dtype)
            for name in ("gemma_rmsnorm", "rmsnorm"):
                output = getattr(self.norm, name)(x, weight)
                self.assertEqual(output.shape, x.shape)
                self.assertEqual(output.dtype, x.dtype)
                self.assertEqual(output.device, x.device)
            self.assertIsNone(
                self.norm.gemma_fused_add_rmsnorm(x, residual, weight)
            )

        schema = torch.ops.sglang.maca_gemma_fused_add_rmsnorm.default._schema
        mutations = {
            arg.name for arg in schema.arguments
            if arg.alias_info is not None and arg.alias_info.is_write
        }
        self.assertEqual(mutations, {"input", "residual"})
        self.assertEqual(len(schema.returns), 0)


if __name__ == "__main__":
    unittest.main()
