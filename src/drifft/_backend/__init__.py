"""Private optimized and dense reference transition implementations."""

# pattern: Functional Core
from ._accuracy import BackendErrorReport, ErrorComponent
from ._base import AbstractTransitionBackend
from .banded import Banded
from .corrected_toeplitz import CorrectedToeplitz
from .dense import Dense
from .fft import FFT
from .jacobi import Jacobi
from .nufft import NUFFT

__all__ = [
    "AbstractTransitionBackend",
    "BackendErrorReport",
    "Banded",
    "CorrectedToeplitz",
    "ErrorComponent",
    "Dense",
    "FFT",
    "NUFFT",
    "Jacobi",
]
