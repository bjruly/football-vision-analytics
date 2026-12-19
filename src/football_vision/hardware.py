"""Check the local PyTorch runtime without loading a model."""

import argparse
import platform
import sys

import torch


def check_tensor(device: str) -> None:
    """Copy the result back to the host to catch asynchronous GPU errors."""
    values = torch.tensor([2.0, 3.0], device=device)
    if values.square().sum().item() != 13.0:
        raise RuntimeError(f"Unexpected tensor result on {device}")


def verify(
    require_cuda: bool = False, expected_cuda: str | None = None
) -> int:
    print(f"Python {platform.python_version()} ({sys.executable})")
    print(f"PyTorch {torch.__version__}, CUDA build {torch.version.cuda}")
    if sys.version_info[:2] != (3, 11):
        print("Python 3.11 required", file=sys.stderr)
        return 1
    if expected_cuda is not None and torch.version.cuda != expected_cuda:
        print(
            f"Expected CUDA build {expected_cuda}, found {torch.version.cuda}",
            file=sys.stderr,
        )
        return 1

    stage = "CPU tensor"
    try:
        check_tensor("cpu")
        print("CPU tensor OK")
        stage = "CUDA discovery"
        if not torch.cuda.is_available():
            print("CUDA unavailable")
            return 1 if require_cuda else 0
        count = torch.cuda.device_count()
        if count < 1:
            raise RuntimeError("CUDA available but no devices detected")
        for index in range(count):
            device = f"cuda:{index}"
            stage = f"{device} properties"
            props = torch.cuda.get_device_properties(index)
            memory = props.total_memory / 2**20
            print(f"{device} {props.name} ({memory:.0f} MiB)")
            stage = f"{device} tensor"
            check_tensor(device)
            print(f"{device} tensor OK")
    except (RuntimeError, AssertionError, OSError, ValueError, MemoryError) as exc:
        print(f"{stage} failed: {exc}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Fail if no CUDA device is available",
    )
    parser.add_argument(
        "--expected-cuda",
        help="Check the PyTorch CUDA build (e.g. 12.4), independent of device access",
    )
    args = parser.parse_args()
    return verify(require_cuda=args.require_cuda, expected_cuda=args.expected_cuda)


if __name__ == "__main__":
    raise SystemExit(main())
