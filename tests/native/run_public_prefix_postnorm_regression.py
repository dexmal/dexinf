"""Same-input GPU injection, actual embedded AOT vs public Gemma3 arithmetic."""

import argparse
import subprocess
import ctypes
import datetime
import hashlib
import inspect
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[2])
parser.add_argument(
    "--parity",
    type=Path,
    required=True,
    help="Three original880/full896/long907 observer/native directories",
)
parser.add_argument("--bundle", type=Path, required=True)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
ROOT = args.out.resolve()
ROOT.mkdir(parents=True, exist_ok=False)
PARITY, BUNDLE, SOURCE = args.parity.resolve(), args.bundle.resolve(), args.source.resolve()
wrapper = ROOT / "wrapper.cu"
wrapper.write_text(r"""
#include "dm05_public_prefix_postnorm.h"
extern "C" int postnorm_launch(const void* a,const void* h,const void* p,const void* q,
    void* r,void* m,int rows,int mode,void* stream) {
  if (mode != 3) return (int)cudaErrorInvalidValue;
  return (int)dm05::PublicPrefixPostAttentionNorm(a,h,p,q,r,m,(std::size_t)rows,(cudaStream_t)stream);
}
""")
production = SOURCE / "runtime/native/dm05"
commands = []
for name, files in [
    ("postnorm", [production / "src/dm05_public_prefix_postnorm.cu", wrapper]),
    ("ablation", [SOURCE / "tests/native/public_prefix_postnorm_ablation.cu"]),
]:
    command = [
        "/usr/local/cuda/bin/nvcc",
        "-std=c++17",
        "-O3",
        "-shared",
        "-Xcompiler=-fPIC",
        "--fmad=false",
        "--ftz=false",
        "-arch=sm_89",
        "-lineinfo",
        "-I" + str(production / "include"),
        *map(str, files),
        "-o",
        str(ROOT / (name + ".so")),
    ]
    commands.append(command)
    subprocess.run(command, check=True)
aot_files = [
    str(p)
    for bucket in (576, 704, 768, 896, 1024)
    for p in sorted(
        (SOURCE / f"runtime/kernels/dm05/generated/sm89/dm05_bundle_v1/b{bucket}").glob(
            "dm05_prefix_attn_postnorm_residual_prenorm*.c"
        )
    )
]
assert len(aot_files) == 10
command = [
    "gcc",
    "-O2",
    "-shared",
    "-fPIC",
    "-include",
    "stdlib.h",
    "-I/usr/local/cuda/include",
    *aot_files,
    "-L/usr/local/cuda/lib64/stubs",
    "-lcuda",
    "-o",
    str(ROOT / "aot.so"),
]
commands.append(command)
subprocess.run(command, check=True)
H = 2560
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
torch.set_grad_enabled(False)
torch.manual_seed(20260915)
assert torch.cuda.device_count() == 1, "Assign exactly one GPU"
torch.cuda.init()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bytes_of(t):
    return t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


def record(path):
    data = path.read_bytes()
    return {"sha256": sha(data), "size_bytes": len(data)}


def tensor(data, shape):
    return torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(shape).cuda()


def compare(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    diff = (a.float() - b.float()).abs()
    return {
        "elements": a.numel(),
        "bit_mismatches": int((a.view(torch.int16) != b.view(torch.int16)).sum()),
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "finite": finite,
    }


def exact(a, b):
    r = compare(a, b)
    assert r["finite"] and r["bit_mismatches"] == 0, r
    return r


def dump(name, t):
    path = OUT / (name + ".bf16")
    path.write_bytes(bytes_of(t))
    return record(path)


manifest_bytes = (BUNDLE / "manifest.json").read_bytes()
manifest = json.loads(manifest_bytes)
side = json.loads((BUNDLE / "runtime/weights.json").read_text())
records = {t["name"]: t for t in side["tensors"]}
norm_records = {}
norms = []
with (
    (BUNDLE / "runtime/weights.dm05w").open("rb") as pack,
    safe_open(
        str(args.checkpoint / "model.safetensors"), framework="pt", device="cpu"
    ) as checkpoint,
):
    for layer in range(34):
        pair = []
        for name in ("post_attention_norm", "pre_feedforward_norm"):
            key = f"language.layers.{layer}.{name}.weight"
            item = records[key]
            assert item["dtype"] == "BF16" and item["shape"] == [H] and item["bytes"] == H * 2
            pack.seek(item["offset"])
            data = pack.read(item["bytes"])
            assert sha(data) == item["sha256"]
            assert bytes_of(checkpoint.get_tensor(item["sources"][0])) == data
            norm_records[key] = {
                "sha256": sha(data),
                "source": item["sources"][0],
                "offset": item["offset"],
            }
            pair.append(tensor(data, [H]))
        norms.append(pair)

post_module = Gemma3RMSNorm(H, eps=1e-6).cuda().bfloat16()
pre_module = Gemma3RMSNorm(H, eps=1e-6).cuda().bfloat16()


def oracle(a, h, p, q):
    post_module.weight.copy_(p)
    pre_module.weight.copy_(q)
    residual = h + post_module(a)
    return residual, pre_module(residual)


lib = ctypes.CDLL(str(ROOT / "postnorm.so"))
launch = lib.postnorm_launch
launch.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
launch.restype = ctypes.c_int


def custom(a, h, p, q, r, m, mode=3):
    rc = launch(
        a.data_ptr(),
        h.data_ptr(),
        p.data_ptr(),
        q.data_ptr(),
        r.data_ptr(),
        m.data_ptr(),
        a.shape[0],
        mode,
        torch.cuda.current_stream().cuda_stream,
    )
    assert rc == 0, rc


ablation = ctypes.CDLL(str(ROOT / "ablation.so"))
ablation.postnorm_launch.argtypes = launch.argtypes
ablation.postnorm_launch.restype = launch.restype


def ablate(a, h, p, q, r, m, mode):
    rc = ablation.postnorm_launch(
        a.data_ptr(),
        h.data_ptr(),
        p.data_ptr(),
        q.data_ptr(),
        r.data_ptr(),
        m.data_ptr(),
        a.shape[0],
        mode,
        torch.cuda.current_stream().cuda_stream,
    )
    assert rc == 0, rc


aot = ctypes.CDLL(str(ROOT / "aot.so"))
aot_funcs = {}
for bucket in (576, 704, 768, 896, 1024):
    fn = getattr(aot, f"dm05_prefix_attn_postnorm_residual_prenorm_b{bucket}_default")
    fn.argtypes = [ctypes.c_void_p] * 7
    fn.restype = ctypes.c_int
    aot_funcs[bucket] = fn


def original(a, h, p, q, r, m):
    rc = aot_funcs[a.shape[0]](
        torch.cuda.current_stream().cuda_stream,
        a.data_ptr(),
        h.data_ptr(),
        p.data_ptr(),
        q.data_ptr(),
        r.data_ptr(),
        m.data_ptr(),
    )
    assert rc == 0, rc


results = {
    "kind": "prefix_post_attention_same_input_cuda_probe",
    "schema_version": 1,
    "created_at_utc8": datetime.datetime.now(
        datetime.timezone(datetime.timedelta(hours=8))
    ).isoformat(),
    "torch": torch.__version__,
    "torch_git": torch.version.git_version,
    "cuda": torch.version.cuda,
    "device": torch.cuda.get_device_name(0),
    "source_commit": subprocess.check_output(
        ["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True
    ).strip()
    if (SOURCE / ".git").exists()
    else "snapshot_see_source_hashes",
    "canonical_bundle_manifest": record(BUNDLE / "manifest.json"),
    "pack_record": {
        "sha256": side["pack_sha256"],
        "bytes": side["pack_bytes"],
        "scope": "existing sidecar identity; only all 68 norm tensors re-read and SHA/source-byte compared here",
    },
    "norm_weight_identity": norm_records,
    "oracle_source": {
        "class": inspect.getsource(Gemma3RMSNorm),
        "file": record(Path(inspect.getfile(Gemma3RMSNorm))),
    },
    "production_source": {
        str(p.relative_to(SOURCE)): record(p)
        for p in [
            production / "src/dm05_public_prefix_postnorm.cu",
            production / "include/dm05_public_prefix_postnorm.h",
            SOURCE / "tests/native/public_prefix_postnorm_ablation.cu",
            Path(__file__).resolve(),
        ]
    },
    "built_libraries": {
        name: record(ROOT / name) for name in ("postnorm.so", "ablation.so", "aot.so")
    },
    "build_commands": commands,
    "embedded_aot_sources": {
        str(p.relative_to(SOURCE)): record(p)
        for bucket in (576, 704, 768, 896, 1024)
        for p in (SOURCE / f"runtime/kernels/dm05/generated/sm89/dm05_bundle_v1/b{bucket}").glob(
            "dm05_prefix_attn_postnorm_residual_prenorm*.c"
        )
    },
    "cases": {},
    "random_regression": [],
    "scope": "actual production operator and actual embedded AOT injection; not full-model validation",
    "full_model_rerun": False,
}

for case, length, bucket in [
    ("original880", 880, 896),
    ("full896", 896, 896),
    ("long907", 907, 1024),
]:
    ref = PARITY / case / "reference/case-000/boundaries"
    native = PARITY / case / "native-dump"
    ref_meta = json.loads((ref / "boundaries.json").read_text())["tensors"]
    data_record = {}

    def read_ref(name):
        file = ref / (name + ".bf16")
        data = file.read_bytes()
        entry = ref_meta[name]
        assert sha(data) == entry["sha256"] and len(data) == entry["size_bytes"]
        data_record["reference/" + name] = record(file)
        return tensor(data, [length, H])

    def read_native(name):
        file = native / (name + ".bf16")
        data_record["native/" + name] = record(file)
        return tensor(file.read_bytes(), [bucket, H])

    a = read_native("prefix_layer_0_attention_projection")
    h = read_native("prefix_layer_0_input")
    ref_a, ref_h = read_ref("prefix_layer_0_attention_projection"), read_ref("prefix_layer_0_input")
    nr, nm = (
        read_native("prefix_layer_0_post_attention_residual"),
        read_native("prefix_layer_0_mlp_input"),
    )
    rr, rm = (
        read_ref("prefix_layer_0_post_attention_residual"),
        read_ref("prefix_layer_0_mlp_input"),
    )
    c = {
        "length": length,
        "bucket": bucket,
        "input_identity": data_record,
        "same_attention_projection": exact(a[:length], ref_a),
        "same_hidden": exact(h[:length], ref_h),
    }
    p, q = norms[0]
    expected_r, expected_m = oracle(a, h, p, q)
    c["actual_Gemma3_vs_observer"] = {
        "residual": exact(expected_r[:length], rr),
        "mlp_input": exact(expected_m[:length], rm),
    }
    ar, am = torch.empty_like(a), torch.empty_like(a)
    original(a, h, p, q, ar, am)
    torch.cuda.synchronize()
    c["actual_AOT_vs_native"] = {"residual": exact(ar, nr), "mlp_input": exact(am, nm)}
    c["original_failure_vs_oracle"] = {
        "residual": compare(ar[:length], rr),
        "mlp_input": compare(am[:length], rm),
    }
    dump(case + "-original-aot-residual", ar)
    dump(case + "-original-aot-mlp", am)
    c["cast_ablations_same_warp_reduction"] = {}
    for mode in range(4):
        r, m = torch.empty_like(a), torch.empty_like(a)
        ablate(a, h, p, q, r, m, mode)
        torch.cuda.synchronize()
        c["cast_ablations_same_warp_reduction"][str(mode)] = {
            "round_post_before_add": bool(mode & 1),
            "use_rounded_residual_in_square_sum": bool(mode & 2),
            "residual_vs_oracle": compare(r[:length], rr),
            "mlp_vs_oracle": compare(m[:length], rm),
            "residual_vs_original_aot": compare(r, ar),
            "mlp_vs_original_aot": compare(m, am),
        }
        if mode == 3:
            ar_corrected, am_corrected = r.clone(), m.clone()
            custom(a, h, p, q, r, m)
            torch.cuda.synchronize()
            exact(r, ar_corrected)
            exact(m, am_corrected)
            exact(r, expected_r)
            exact(m, expected_m)
            c["corrected_output"] = {
                "residual": dump(case + "-corrected-residual", r),
                "mlp_input": dump(case + "-corrected-mlp", m),
            }
    # Capture actual pointer launches; inputs are changed in place after capture.
    stream = torch.cuda.Stream()
    r, m = torch.empty_like(a), torch.empty_like(a)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        custom(a, h, p, q, r, m)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        custom(a, h, p, q, r, m)
    checks = []
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        checks.append({"residual": exact(r, expected_r), "mlp_input": exact(m, expected_m)})
    a.copy_(torch.roll(a, 1, 0))
    h.copy_(torch.roll(h, 2, 0))
    updated_r, updated_m = oracle(a, h, p, q)
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        checks.append({"residual": exact(r, updated_r), "mlp_input": exact(m, updated_m)})
    c["graph_replays_original_then_updated_same_buffers"] = checks
    results["cases"][case] = c
    (OUT / "result-partial.json").write_text(json.dumps(results, indent=2) + "\n")
    print(case, c["original_failure_vs_oracle"], "corrected+Graph exact", flush=True)

for bucket in (576, 704, 768, 896, 1024):
    a = torch.randn((bucket, H), device="cuda", dtype=torch.bfloat16) * 8
    h = torch.randn_like(a) * 16
    # Empty/padding rows remain finite and exactly equal to the same-row oracle.
    a[-4:] = 0
    h[-4:] = 0
    r, m = torch.empty_like(a), torch.empty_like(a)
    count = 0
    for layer, (p, q) in enumerate(norms):
        expected_r, expected_m = oracle(a, h, p, q)
        custom(a, h, p, q, r, m)
        torch.cuda.synchronize()
        exact(r, expected_r)
        exact(m, expected_m)
        count += r.numel() + m.numel()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        custom(a, h, p, q, r, m)
    graph_count = 0
    for update in range(2):
        if update:
            a.mul_(0.5)
            h.add_(1)
            expected_r, expected_m = oracle(a, h, p, q)
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            exact(r, expected_r)
            exact(m, expected_m)
            graph_count += r.numel() + m.numel()
    results["random_regression"].append(
        {
            "bucket": bucket,
            "actual_norm_layer_pairs": 34,
            "direct_elements": count,
            "graph_original_then_changed_input_elements": graph_count,
            "bit_mismatches": 0,
        }
    )
    print("random", bucket, "all 34 actual norm pairs exact", flush=True)

# All supported buckets exercise independent output guard elements.
results["output_guards"] = []
for rows in (576, 704, 768, 896, 1024):
    a = torch.randn((rows, H), device="cuda", dtype=torch.bfloat16)
    h = torch.randn_like(a)
    p, q = norms[0]
    r_storage = torch.full((rows * H + 2,), -123, device="cuda", dtype=torch.bfloat16)
    m_storage = torch.full_like(r_storage, -123)
    r = r_storage[1:-1].view(rows, H)
    m = m_storage[1:-1].view(rows, H)
    expected_r, expected_m = oracle(a, h, p, q)
    custom(a, h, p, q, r, m)
    torch.cuda.synchronize()
    exact(r, expected_r)
    exact(m, expected_m)
    assert bool((r_storage[[0, -1]] == -123).all() and (m_storage[[0, -1]] == -123).all())
    results["output_guards"].append({"rows": rows, "bit_mismatches": 0, "guards_unchanged": True})
# API rejection is checked before enqueue: all six buffers remain untouched.
a = torch.ones((576, H), device="cuda", dtype=torch.bfloat16)
h = a.clone()
p, q = norms[0]
r = torch.full_like(a, -123)
m = torch.full_like(a, -123)
ptrs = [a.data_ptr(), h.data_ptr(), p.data_ptr(), q.data_ptr(), r.data_ptr(), m.data_ptr()]
invalid = []
for i in range(6):
    bad = ptrs.copy()
    bad[i] = 0
    invalid.append((bad, 576, 3))
invalid.extend([(ptrs, 0, 3), (ptrs, 1025, 3), (ptrs, -1, 3), (ptrs, 576, 0)])
invalid.extend((ptrs, rows, 3) for rows in (1, 7, 35, 575, 577, 880, 907))
for output, input_index, offset in [(4, 0, 0), (4, 0, 2), (5, 4, 0), (5, 4, 2), (4, 2, 0)]:
    bad = ptrs.copy()
    bad[output] = bad[input_index] + offset
    invalid.append((bad, 576, 3))
bad = ptrs.copy()
bad[2] += 1
invalid.append((bad, 576, 3))
before = [x.clone() for x in (a, h, p, q, r, m)]
for pointers, rows, mode in invalid:
    assert launch(*pointers, rows, mode, torch.cuda.current_stream().cuda_stream) != 0
    torch.cuda.synchronize()
    for x, y in zip((a, h, p, q, r, m), before):
        exact(x, y)
results["invalid_calls_rejected_without_write"] = len(invalid)
results["status"] = "passed_same_input_operator_only"
results["completed_at_utc8"] = datetime.datetime.now(
    datetime.timezone(datetime.timedelta(hours=8))
).isoformat()
(OUT / "result.json").write_text(json.dumps(results, indent=2) + "\n")
print("PASS", flush=True)
