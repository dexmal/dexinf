"""Production public suffix attention: real inputs, shared-workspace Graphs, guards.

The three actual observations retain their original oracle. Synthetic boundary
shapes use the pinned efficient SDPA backend explicitly; they are operator tests,
not claims of end-to-end public LIBERO/SnapFlow parity.
"""

import argparse
import ctypes as C
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def record(path):
    payload = path.read_bytes()
    return {"sha256": hashlib.sha256(payload).hexdigest(), "size_bytes": len(payload)}


def exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    mismatches = int(
        (actual.contiguous().view(torch.int16) != expected.contiguous().view(torch.int16)).sum()
    )
    delta = (actual.float() - expected.float()).abs()
    result = {
        "elements": actual.numel(),
        "bit_mismatches": mismatches,
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
    }
    assert mismatches == 0, result
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--parity", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_grad_enabled(False)
    torch.manual_seed(20260916)
    assert torch.cuda.device_count() == 1
    source = args.source / "runtime/native/dm05"
    wrapper = args.out / "wrapper.cu"
    wrapper.write_text("""#include "dm05_public_attention.h"
extern "C" int configure() { return (int)dm05::ConfigurePublicPrefixAttention(); }
extern "C" size_t size(int role, size_t b, size_t s) {
 if(role==0) return dm05::PublicSuffixAttentionKeyValueBytes(b,s);
 if(role==1) return dm05::PublicSuffixAttentionBiasBytes(b,s);
 return dm05::PublicSuffixAttentionAccumulationBytes(b,s);
}
extern "C" int run(void* stream, size_t b, size_t length, size_t s,
 const uint16_t* q, const uint16_t* pk, const uint16_t* pv,
 const uint16_t* sk, const uint16_t* sv, const int8_t* visible,
 uint16_t* ck, uint16_t* cv, uint16_t* bias, uint16_t* y, float* acc) {
 return (int)dm05::LaunchPublicSuffixAttention((cudaStream_t)stream,b,length,s,
 q,pk,pv,sk,sv,visible,ck,cv,bias,y,acc);
}
""")
    library = args.out / "production.so"
    command = [
        "/usr/local/cuda/bin/nvcc",
        "-std=c++17",
        "-O3",
        "--expt-relaxed-constexpr",
        "-arch=sm_86",
        "-shared",
        "-Xcompiler=-fPIC",
        "-I" + str(source / "include"),
        "-I" + str(source / "third_party/public_attention/include"),
        str(source / "src/dm05_public_attention.cu"),
        str(wrapper),
        "-o",
        str(library),
    ]
    subprocess.run(command, check=True)
    lib = C.CDLL(str(library))
    configure, launch, size = lib.configure, lib.run, lib.size
    configure.argtypes, configure.restype = [], C.c_int
    launch.argtypes, launch.restype = (
        [C.c_void_p] + [C.c_size_t] * 3 + [C.c_void_p] * 11,
        C.c_int,
    )
    size.argtypes, size.restype = [C.c_int, C.c_size_t, C.c_size_t], C.c_size_t
    assert configure() == 0
    stream = torch.cuda.Stream()
    torch.cuda.set_stream(stream)
    # Exactly one maximum workspace, shared by every captured shape below.
    sizes = [size(0, 1024, 50), size(0, 1024, 50), size(1, 1024, 50), size(2, 1024, 50)]
    scratch = [torch.empty(n, dtype=torch.uint8, device="cuda") for n in sizes]
    assert sizes == [2199552, 2199552, 108000, 409600]
    for b, s in [(0, 50), (575, 50), (1025, 50), (896, 0), (896, 11), (896, 51)]:
        assert all(size(role, b, s) == 0 for role in range(3))
    results = {
        "created_at_utc8": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "production": {
            str(p.relative_to(args.source)): record(p)
            for p in [
                source / "src/dm05_public_attention.cu",
                source / "include/dm05_public_attention.h",
            ]
        },
        "compile_command": command,
        "test_script": record(Path(__file__)),
        "scratch_bytes": sizes,
        "total_workspace_bytes": sum(sizes),
        "cases": {},
        "scope": "same-input operator/Graph/shape tests; actual reference unchanged; no full-model PASS",
    }
    cases = []

    def read(path, shape):
        return (
            torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.bfloat16)
            .reshape(shape)
            .cuda()
        )

    def make_case(name, b, length, s, q, pk, pv, sk, sv, visible, expected=None, records=None):
        y = torch.empty((1, s, 8, 256), dtype=torch.bfloat16, device="cuda")
        tensors = [
            q,
            pk,
            pv,
            sk,
            sv,
            visible,
            scratch[0],
            scratch[1],
            scratch[2],
            y,
            scratch[3],
        ]
        pointers = [t.data_ptr() for t in tensors]

        def run():
            status = launch(stream.cuda_stream, b, length, s, *pointers)
            assert status == 0, status

        def oracle():
            k = torch.cat((pk[:, :, :length], sk), 2).repeat_interleave(2, 1).contiguous()
            v = torch.cat((pv[:, :, :length], sv), 2).repeat_interleave(2, 1).contiguous()
            mask = torch.ones((1, 1, s, length + s), dtype=torch.bool, device="cuda")
            mask[:, :, :, :length] = visible[:length].bool()[None, None, None, :]
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                value = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=0.0625)
            return value.transpose(1, 2).contiguous()

        actual_oracle = oracle()
        observer = exact(actual_oracle, expected) if expected is not None else None
        run()
        stream.synchronize()
        direct = exact(y, actual_oracle)
        compact_k = (
            scratch[0][: (length + s) * 4 * 256 * 2]
            .view(torch.bfloat16)
            .reshape(1, 4, length + s, 256)
        )
        compact_v = (
            scratch[1][: (length + s) * 4 * 256 * 2]
            .view(torch.bfloat16)
            .reshape(1, 4, length + s, 256)
        )
        exact(compact_k, torch.cat((pk[:, :, :length], sk), 2))
        exact(compact_v, torch.cat((pv[:, :, :length], sv), 2))
        stride = (length + s + 7) // 8 * 8
        bias = scratch[2][: s * stride * 2].view(torch.bfloat16).reshape(s, stride)
        expected_bias = torch.zeros_like(bias)
        expected_bias[:, :length] = torch.where(visible[:length].bool(), 0.0, float("-inf"))
        assert torch.equal(bias, expected_bias)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        item = {
            "name": name,
            "bucket": b,
            "prefix_length": length,
            "suffix": s,
            "direct": direct,
            "actual_observer": observer,
            "bias_stride": stride,
            "input_records": records,
            "graph_replays": [],
        }
        results["cases"][name] = item
        cases.append((item, tensors, pointers, oracle, graph))
        print(name, "direct exact", flush=True)

    for name, length, b in [
        ("original880", 880, 896),
        ("full896", 896, 896),
        ("long907", 907, 1024),
    ]:
        case = args.parity / name
        native, reference = case / "native-dump", case / "reference/case-000"
        boundaries = reference / "boundaries"
        files = [
            native / "suffix_layer_0_query.bf16",
            native / "prefix_key_0.bf16",
            native / "prefix_value_0.bf16",
            native / "suffix_layer_0_key.bf16",
            native / "suffix_layer_0_value.bf16",
        ]
        tensors = [
            read(p, shape)
            for p, shape in zip(
                files,
                [
                    (1, 8, 50, 256),
                    (1, 4, b, 256),
                    (1, 4, b, 256),
                    (1, 4, 50, 256),
                    (1, 4, 50, 256),
                ],
            )
        ]
        visible = torch.zeros(b, dtype=torch.int8, device="cuda")
        ids = np.load(reference / "input_ids.npy").reshape(-1)
        mask = np.load(reference / "attention_mask.npy").reshape(-1)
        visible[:length] = torch.from_numpy(((ids != 0) & (mask != 0)).astype(np.int8)).cuda()
        observer_file = boundaries / "suffix_layer_0_attention.bf16"
        make_case(
            name,
            b,
            length,
            50,
            *tensors,
            visible,
            read(observer_file, (1, 50, 8, 256)),
            {str(p): record(p) for p in files + [observer_file]},
        )
    lower = 1
    for b in (576, 704, 768, 896, 1024):
        for length in (lower, b - 1, b):
            for s in (10, 50):
                q = torch.randn((1, 8, s, 256), device="cuda", dtype=torch.bfloat16)
                pk, pv = [
                    torch.randn((1, 4, b, 256), device="cuda", dtype=torch.bfloat16)
                    for _ in range(2)
                ]
                sk, sv = [
                    torch.randn((1, 4, s, 256), device="cuda", dtype=torch.bfloat16)
                    for _ in range(2)
                ]
                visible = (torch.arange(b, device="cuda") % 7 != 0).to(torch.int8)
                make_case(
                    f"b{b}-length{length}-s{s}",
                    b,
                    length,
                    s,
                    q,
                    pk,
                    pv,
                    sk,
                    sv,
                    visible,
                )
        lower = b + 1
    # Capture all shapes first, then switch in both directions. All variants
    # use the exact same four workspace addresses, like the production session.
    for replay in range(3):
        for item, tensors, pointers, oracle, graph in reversed(cases) if replay % 2 == 0 else cases:
            if replay == 2:
                for tensor in tensors[:5]:
                    tensor.mul_(0.5)
                tensors[5].zero_()  # suffix remains visible; prefix all masked
            expected = oracle()
            for tensor in scratch:
                tensor.fill_(7)
            tensors[9].fill_(7)
            graph.replay()
            stream.synchronize()
            item["graph_replays"].append(exact(tensors[9], expected))
        print("all shared-workspace graphs exact, replay", replay, flush=True)
    # Each invalid call must reject before writing ANY actual input/workspace.
    item, tensors, pointers, oracle, graph = cases[0]
    b, length, s = item["bucket"], item["prefix_length"], item["suffix"]
    guards = []
    snapshots = [tensor.clone() for tensor in tensors]

    def invalid(label, bb=b, ll=length, ss=s, pp=None):
        status = launch(stream.cuda_stream, bb, ll, ss, *(pointers if pp is None else pp))
        assert status != 0, label
        stream.synchronize()
        assert all(torch.equal(t, old) for t, old in zip(tensors, snapshots)), label
        guards.append({"case": label, "status": status, "all_actual_buffers_unchanged": True})

    for bb, ll, ss in [
        (575, length, s),
        (1025, length, s),
        (b, 0, s),
        (b, b + 1, s),
        (b, length, 0),
        (b, length, 11),
        (b, length, 51),
    ]:
        invalid(f"shape-{bb}-{ll}-{ss}", bb, ll, ss)
    for i in range(11):
        pp = pointers.copy()
        pp[i] = None
        invalid(f"null-{i}", pp=pp)
        if i != 5:
            pp = pointers.copy()
            pp[i] += 2
            invalid(f"misaligned-{i}", pp=pp)
    for output in range(6, 11):
        for source_index in range(output):
            for offset in (0, 16):
                pp = pointers.copy()
                pp[output] = pp[source_index] + offset
                invalid(f"overlap-{output}-{source_index}-{offset}", pp=pp)
    results["invalid_inputs"] = guards
    results["completed_at_utc8"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
    (args.out / "result.json").write_text(json.dumps(results, indent=2) + "\n")
    print(
        "complete",
        len(cases),
        "cases,",
        len(guards),
        "guards; workspace",
        sum(sizes),
        flush=True,
    )


if __name__ == "__main__":
    main()
