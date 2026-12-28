"""Capture DM1 hardware inside the direct engine process when writing its replay.

After applying the engine's environment and selecting devices, call
`hardware = collect_hardware(range(tp))` once. Write `row["hardware"] = hardware`
on each new direct-engine result. Pass CUDA ordinals in TP rank order if
they do not start at zero. Never infer the identity of a historical run.
"""

import ctypes
import hashlib
import os
from pathlib import Path

from dexinf.models.dm1.parity import ROUTING_KEYS


def _host_hash():
    for path in (
        "/sys/class/dmi/id/product_uuid",
        "/etc/machine-id",
        "/proc/sys/kernel/random/boot_id",
    ):
        try:
            text = Path(path).read_text(encoding="ascii").strip().lower().replace("-", "")
        except (OSError, UnicodeError):
            continue
        if len(text) == 32 and all(c in "0123456789abcdef" for c in text) and len(set(text)) > 1:
            return hashlib.sha256(bytes.fromhex(text)).hexdigest()
    raise ValueError("Cannot determine a stable DM1 host identity")


def _gpu_hashes(ordinals):
    # Query the CUDA driver's view of the actual logical ordinals, including remapping.
    cuda = ctypes.CDLL("libcuda.so.1")
    if cuda.cuInit(0):
        raise RuntimeError("Cannot initialize the CUDA driver")
    hashes = []
    for ordinal in ordinals:
        device = ctypes.c_int()
        uuid = (ctypes.c_ubyte * 16)()
        if cuda.cuDeviceGet(ctypes.byref(device), ordinal) or cuda.cuDeviceGetUuid_v2(
            ctypes.byref(uuid), device
        ):
            raise RuntimeError("Cannot resolve a DM1 GPU UUID")
        hashes.append(hashlib.sha256(bytes(uuid)).hexdigest())
    return hashes


def _thread_policy():
    # Read the task policy itself. A particular memory mapping may override it.
    mode = ctypes.c_int()
    nodes = (ctypes.c_uint64 * 64)()
    query = ctypes.CDLL("libnuma.so.1", use_errno=True).get_mempolicy
    query.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_ulong,
        ctypes.c_void_p,
        ctypes.c_ulong,
    ]
    if query(ctypes.byref(mode), nodes, 4096, None, 0):
        raise OSError(ctypes.get_errno(), "Cannot query worker NUMA policy")
    return mode.value.to_bytes(4, "little", signed=True) + b"".join(
        node.to_bytes(8, "little") for node in nodes
    )


def _config_digest(path):
    if not path.is_file():
        raise ValueError("Expected a regular NCCL file")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.digest()


def _routing_hash():
    routing = hashlib.sha256()
    status = Path("/proc/thread-self/status").read_bytes().splitlines()
    for key in (b"Cpus_allowed_list:", b"Mems_allowed_list:"):
        value = next((line[len(key) :].strip() for line in status if line.startswith(key)), None)
        if not value:
            raise ValueError("Missing worker affinity")
        routing.update(key + value + b"\0")
    routing.update(_thread_policy())
    defaults = [(b"system", Path("/etc/nccl.conf"))]
    if "NCCL_CONF_FILE" not in os.environ and "HOME" in os.environ:
        defaults.append((b"user", Path(os.environ["HOME"]) / ".nccl.conf"))
    for tag, path in defaults:
        try:
            path.stat()
        except FileNotFoundError:
            continue
        routing.update(tag + b"\0" + _config_digest(path))
    for key in ROUTING_KEYS:
        if key not in os.environ:
            continue
        value = os.environb[key.encode()]
        routing.update(key.encode() + b"=" + value + b"\0")
        if key in ("NCCL_TOPO_FILE", "NCCL_CONF_FILE") and value:
            routing.update(_config_digest(Path(os.fsdecode(value))))
    return routing.hexdigest()


def collect_hardware(ordinals):
    """Return a redacted identity from the engine environment in TP rank order."""
    # Pinned FLA kernels can change FP32 actions. Such experiments remain
    # useful for diagnosis but cannot attest a default-engine replay.
    if os.environ.get("FLA_CACHE_MODE", "disabled") != "disabled":
        raise ValueError("Custom FLA kernel selections are diagnostic only")
    ordinals = list(ordinals)
    if not ordinals or any(type(i) is not int or not 0 <= i < 2**31 for i in ordinals):
        raise ValueError("Expected CUDA device ordinals in TP rank order")
    devices = _gpu_hashes(ordinals)
    if len(set(devices)) != len(devices):
        raise ValueError("Expected distinct DM1 GPUs")
    return {
        "host_sha256": _host_hash(),
        "gpu_uuid_sha256": devices,
        "routing_sha256": _routing_hash(),
    }
