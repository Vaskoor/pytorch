# Owner(s): ["module: inductor"]

from unittest import mock

import torch
from torch._inductor import ir
from torch._inductor.decomposition import _foreach_lerp_scalar
from torch._inductor.graph import GraphLowering
from torch._inductor.lowering import lowerings, promote_constants
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


def _reinterpret_debug_bounds_enabled() -> bool:
    """True when _reinterpret_tensor was built without NDEBUG."""
    base = torch.arange(1, dtype=torch.int64)
    try:
        torch.ops.inductor._reinterpret_tensor(base, [1], [1], 1)
    except RuntimeError as e:
        return "_reinterpret_tensor" in str(e)
    return False


class TestInductorOps(TestCase):
    def test_reinterpret_tensor_in_bounds(self):
        base = torch.arange(8, dtype=torch.int64)
        view = torch.ops.inductor._reinterpret_tensor(base, [8], [1], 0)
        self.assertEqual(view, base)

        second = torch.ops.inductor._reinterpret_tensor(base, [1], [1], 1)
        self.assertEqual(second.item(), 1)

    def test_reinterpret_tensor_rejects_oob_offset_debug_only(self):
        if not _reinterpret_debug_bounds_enabled():
            self.skipTest("bounds checks are debug-build only")
        base = torch.arange(8, dtype=torch.int64)
        # storage_offset 0 + increment 8 starts past the last valid element.
        with self.assertRaisesRegex(RuntimeError, "_reinterpret_tensor.*out of bounds"):
            torch.ops.inductor._reinterpret_tensor(base, [1], [1], 8)

    def test_reinterpret_tensor_allows_empty_storage_before_swap(self):
        # CUDAGraph / _swap_data_ptr_: storage is resized to 0, then data is
        # swapped in. Views may be reinterpreted while empty.
        x = torch.randn(4, 4)
        y = torch.randn(4, 4)
        y_data = y.clone()
        x_storage = x.untyped_storage()
        y_storage = y.untyped_storage()
        x_storage.resize_(0)
        view = torch.ops.inductor._reinterpret_tensor(x, [2, 4], [4, 1], 4)
        x_storage._swap_data_ptr_(y_storage)
        self.assertEqual(view, y_data[1:3])


@instantiate_parametrized_tests
@mock.patch("torch._subclasses.fake_tensor._avoid_device_init", return_value=True)
class TestScalarConstants(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("device_type", ("cpu", "cuda", "mps"))
    @parametrize("op", ("promotion", "scalar_tensor"))
    @parametrize(
        "dtype, expected",
        ((torch.float16, 0.0999755859375), (torch.bfloat16, 0.10009765625)),
        name_fn=lambda dtype, expected: str(dtype).removeprefix("torch."),
    )
    def test_round_scalar_constant(
        self, _avoid_device_init, device_type, op, dtype, expected
    ):
        device = torch.device(device_type)
        shape_env = ShapeEnv()
        graph = GraphLowering(
            torch.fx.symbolic_trace(torch.nn.Identity()), shape_env=shape_env
        )
        with V.set_graph_handler(graph), FakeTensorMode(shape_env=shape_env), device:
            expected_device = torch.empty(()).device
            if op == "promotion":
                tensor = ir.TensorBox.create(
                    ir.InputBuffer(
                        name="x", layout=ir.FixedLayout(expected_device, dtype, [])
                    )
                )
                _, expanded = promote_constants(
                    (tensor, 0.1), override_return_dtype=torch.bool
                )
                self.assertIsInstance(expanded, ir.ExpandView)
                scalar = expanded.data
                self.assertIsInstance(scalar, ir.Constant)
                value = scalar.value
            else:
                scalar = lowerings[torch.ops.aten.scalar_tensor.default](
                    0.1, dtype=dtype
                )
                handler = mock.Mock()
                with V.set_ops_handler(handler):
                    scalar.make_loader()([])
                value, lowered_dtype = handler.constant.call_args.args
                self.assertEqual(lowered_dtype, dtype)

        self.assertIsInstance(value, float)
        self.assertEqual(value, expected, atol=0, rtol=0)
        self.assertEqual(scalar.get_dtype(), dtype)
        self.assertEqual(scalar.get_device(), expected_device)

    @parametrize("device_type", ("cpu", "cuda", "mps"))
    def test_foreach_lerp_scalar_weight(self, _avoid_device_init, device_type):
        device = torch.device(device_type)
        with FakeTensorMode(shape_env=ShapeEnv()), device:
            start = torch.empty(3, dtype=torch.float16)
            end = torch.empty_like(start)
            (output,) = _foreach_lerp_scalar([start], [end], 0.75)
        self.assertEqual(output.device, start.device)
        self.assertEqual(output.dtype, start.dtype)
        self.assertEqual(output.shape, start.shape)


if __name__ == "__main__":
    run_tests()
