import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import call, patch

from football_vision import hardware


class TensorTests(unittest.TestCase):
    def test_cpu_computation(self) -> None:
        hardware.check_tensor("cpu")

    def test_incorrect_result_fails(self) -> None:
        with patch("torch.Tensor.item", return_value=0):
            with self.assertRaises(RuntimeError):
                hardware.check_tensor("cpu")


class HardwareTests(unittest.TestCase):
    def setUp(self) -> None:
        self.errors = self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(redirect_stdout(StringIO()))
        self.tensor = self.enterContext(patch.object(hardware, "check_tensor"))
        self.cuda = self.enterContext(patch.object(hardware.torch, "cuda"))
        self.cuda.is_available.return_value = True
        self.cuda.device_count.return_value = 1
        self.cuda.get_device_properties.return_value = SimpleNamespace(
            name="Mock GPU", total_memory=2**30
        )
        self.enterContext(patch("torch.version.cuda", "12.6"))

    def test_cpu_only_exit_codes(self) -> None:
        self.cuda.is_available.return_value = False
        with patch("torch.version.cuda", None):
            self.assertEqual(hardware.verify(), 0)
            self.assertEqual(hardware.verify(require_cuda=True), 1)
        self.assertEqual(self.tensor.call_args_list, [call("cpu")] * 2)
        self.cuda.device_count.assert_not_called()

    def test_multiple_devices(self) -> None:
        self.cuda.device_count.return_value = 2
        self.assertEqual(hardware.verify(True, "12.6"), 0)
        self.assertEqual(
            self.cuda.get_device_properties.call_args_list, [call(0), call(1)]
        )
        self.assertEqual(
            self.tensor.call_args_list,
            [call("cpu"), call("cuda:0"), call("cuda:1")],
        )

    def test_zero_devices(self) -> None:
        self.cuda.device_count.return_value = 0
        self.assertEqual(hardware.verify(), 1)
        self.tensor.assert_called_once_with("cpu")
        self.assertIn("no devices", self.errors.getvalue())

    def test_unsupported_python(self) -> None:
        with patch("sys.version_info", (3, 12, 0)):
            self.assertEqual(hardware.verify(), 1)
        self.assertIn("Python 3.11", self.errors.getvalue())
        self.tensor.assert_not_called()

    def test_build_mismatch(self) -> None:
        for build in (None, "12.6"):
            with self.subTest(build=build), patch("torch.version.cuda", build):
                self.assertEqual(hardware.verify(expected_cuda="12.4"), 1)
        self.assertIn("Expected CUDA build 12.4", self.errors.getvalue())

    def test_build_without_device(self) -> None:
        self.cuda.is_available.return_value = False
        self.assertEqual(hardware.verify(expected_cuda="12.6"), 0)

    def test_cpu_failure(self) -> None:
        self.tensor.side_effect = RuntimeError("bad result")
        self.assertEqual(hardware.verify(), 1)
        self.assertIn("CPU tensor failed: bad result", self.errors.getvalue())
        self.cuda.is_available.assert_not_called()

    def test_cuda_failure(self) -> None:
        self.tensor.side_effect = [None, RuntimeError("bad result")]
        self.assertEqual(hardware.verify(), 1)
        self.assertIn("cuda:0 tensor failed: bad result", self.errors.getvalue())

    def test_properties_failure(self) -> None:
        self.cuda.get_device_properties.side_effect = AssertionError("offline")
        self.assertEqual(hardware.verify(), 1)
        self.assertIn("cuda:0 properties failed: offline", self.errors.getvalue())

    def test_cli(self) -> None:
        for flags, required, build in (
            ([], False, None),
            (["--require-cuda", "--expected-cuda", "12.6"], True, "12.6"),
        ):
            with (
                self.subTest(flags=flags),
                patch("sys.argv", ["hardware", *flags]),
                patch.object(hardware, "verify", return_value=1) as verify,
            ):
                self.assertEqual(hardware.main(), 1)
                verify.assert_called_once_with(
                    require_cuda=required, expected_cuda=build
                )
