"""Deterministic PyTorch/CUDA runner configuration for CorticalLoop verification."""
import os

# Must be set before any CUDA/cuBLAS context initialization for deterministic GEMMs.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import pytest  # noqa: E402
import torch  # noqa: E402


def configure_determinism() -> None:
    """[Command] Enforce deterministic fp32 execution across CPU and CUDA backends."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def pytest_configure(config) -> None:
    configure_determinism()


@pytest.fixture(autouse=True)
def _enforce_deterministic_runner():
    configure_determinism()
    yield
