"""Shared ctypes stage handles and exact BF16 host representation."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

U16 = np.ctypeslib.ndpointer(dtype=np.uint16, flags="C_CONTIGUOUS")
F32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
I32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")


class Stage:
    def __init__(
        self,
        library: Path,
        stem: str,
        create_types: list,
        run_types: list,
        device: int,
        *create_args,
        create_symbol: str | None = None,
    ):
        self.native = ctypes.CDLL(str(library.resolve(strict=True)))
        self.stem = stem
        self.handle = ctypes.c_void_p()
        self.error = ctypes.create_string_buffer(2048)
        create = getattr(self.native, create_symbol or f"pi05_{stem}_create")
        create.argtypes = [
            ctypes.c_int,
            *create_types,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        create.restype = ctypes.c_int
        run = getattr(self.native, f"pi05_{stem}_run")
        run.argtypes = [ctypes.c_void_p, *run_types, ctypes.c_void_p, ctypes.c_size_t]
        run.restype = ctypes.c_int
        destroy = getattr(self.native, f"pi05_{stem}_destroy")
        destroy.argtypes = [ctypes.c_void_p]
        status = create(
            device, *create_args, ctypes.byref(self.handle), self.error, len(self.error)
        )
        if status:
            raise RuntimeError(f"{stem} create: {status} {self.error.value.decode()}")

    def run(self, *args):
        self.error.value = b""
        status = getattr(self.native, f"pi05_{self.stem}_run")(
            self.handle, *args, self.error, len(self.error)
        )
        if status:
            raise RuntimeError(f"{self.stem} run: {status} {self.error.value.decode()}")

    def close(self):
        if self.handle.value:
            getattr(self.native, f"pi05_{self.stem}_destroy")(self.handle)
            self.handle = ctypes.c_void_p()


def bits(tensor):
    return np.ascontiguousarray(
        tensor.detach().contiguous().view(__import__("torch").int16).cpu().numpy().view(np.uint16)
    )
