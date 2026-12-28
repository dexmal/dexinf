"""Native CPU contracts: AOT loader device binding and fake-driver C++ tests.

No GPU, driver or inference is used. The C++ contract tests are built and run
only when cmake and the CUDA toolkit headers are available.
"""

import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import pytest

ROOT = Path(__file__).resolve().parents[2]
NATIVE_TOOLS = ROOT / "tools/scripts/native"
GENERATED = ROOT / "runtime/kernels/dm05/generated"
BOUND = b"    CUdevice dev;\n    CUDA_CHECK(cuCtxGetDevice(&dev));\n"

# The loader part of Triton's CUDA AOT template (triton/tools/extra/cuda/compile.c).
TRITON_LOADER = """#include <cuda.h>
#define CUBIN_NAME {name}_cubin
CUmodule {name}_mod = NULL;
CUfunction {name}_func = NULL;
unsigned char CUBIN_NAME[4] = {{ 0x7f, 0x45, 0x4c, 0x46 }};

void load_{name}() {{
    int dev = 0;
    void *bin = (void *)&CUBIN_NAME;
    int shared = 65536;
    CUDA_CHECK(cuModuleLoadData(&{name}_mod, bin));
    int shared_optin;
    CUDA_CHECK(cuDeviceGetAttribute(&shared_optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev));
}}
"""


def load(name):
    spec = importlib.util.spec_from_file_location(name, NATIVE_TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(module)
    return sys.modules[name]


@pytest.fixture
def aot():
    from dexinf.build.native_build import aot as builder

    return builder


def test_loader_binding_cli_from_another_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            str(NATIVE_TOOLS / "bind_aot_loader_device.py"),
            "--help",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--write" in result.stdout


def test_binding_changes_only_the_device_query(aot):
    source = TRITON_LOADER.format(name="k").encode()
    bound = aot.bind_loader_to_current_device(source)
    assert bound == source.replace(b"    int dev = 0;\n", BOUND)
    assert aot.bind_loader_to_current_device(bound) == bound
    for broken in (
        source.replace(b"int dev = 0;", b"int dev = 1;"),
        source + TRITON_LOADER.format(name="k2").encode(),
        source.replace(b"    void *bin", b"    void *other"),
    ):
        with pytest.raises(RuntimeError):
            aot.bind_loader_to_current_device(broken)


def test_installed_triton_template_is_bound(aot):
    triton = pytest.importorskip("triton")
    template = Path(triton.__file__).parent / "tools/extra/cuda/compile.c"
    rendered = template.read_text().format_map(collections.defaultdict(lambda: "x")).encode()
    assert aot.is_triton_loader(rendered)
    bound = aot.bind_loader_to_current_device(rendered)
    assert b"int dev = 0;" not in bound and bound.count(BOUND) == 1


def test_compile_spec_binds_regenerated_loader(aot, tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "compile.py").write_text(
        textwrap.dedent(f"""
        import sys
        from pathlib import Path
        args = sys.argv
        out = Path(args[args.index("--out-path") + 1])
        name = args[args.index("--out-name") + 1]
        out.with_name(out.name + ".abc_0d1d.c").write_text({TRITON_LOADER!r}.format(name=name))
        out.with_name(out.name + ".abc_0d1d.h").write_text("void load_" + name + "();\\n")
    """)
    )
    (tools / "link.py").write_text(
        textwrap.dedent("""
        import sys
        from pathlib import Path
        out = Path(sys.argv[sys.argv.index("--out") + 1])
        out.with_suffix(".c").write_text("/* linked */\\n")
        out.with_suffix(".h").write_text("/* linked */\\n")
    """)
    )
    spec = aot.KernelSpec("_kernel", "dm05_probe", "*bf16:16,10", (1, 1, 1), 4, 3)
    destination = tmp_path / "bundle"
    record = aot.compile_spec(
        spec,
        destination,
        tools / "compile.py",
        tools / "link.py",
        {"oracle": tmp_path / "kernels.py"},
    )
    loader = (destination / "dm05_probe.abc_0d1d.c").read_bytes()
    assert b"int dev = 0;" not in loader and loader.count(BOUND) == 1
    assert record["generated_source"] == "dm05_probe_linked.c"


def test_checked_in_loaders_are_bound_and_manifest_hashes_hold(monkeypatch):
    monkeypatch.syspath_prepend(str(NATIVE_TOOLS))
    tool = load("bind_aot_loader_device")
    loaders = tool.triton_loaders([GENERATED])
    assert len(loaders) == 85
    for path in loaders:
        source = path.read_bytes()
        assert tool.bind_loader_to_current_device(source) == source
        assert source.count(BOUND) == 1 and b"int dev = 0;" not in source
    manifest = json.loads((GENERATED / "sm89/dm05_bundle_v1/manifest.json").read_text())
    checked = 0
    for bucket, records in manifest["buckets"].items():
        for record in records:
            for key in ("generated_source", "generated_header", "generated_cubin"):
                if f"{key}_sha256" in record:
                    path = GENERATED / f"sm89/dm05_bundle_v1/b{bucket}" / record[key]
                    assert hashlib.sha256(path.read_bytes()).hexdigest() == record[f"{key}_sha256"]
                    checked += 1
    assert checked == 15


def test_common_cublaslt_inputs_follow_the_selected_checkout(tmp_path):
    sys.path.insert(0, str(ROOT))
    try:
        spec = importlib.util.spec_from_file_location(
            "bf16_regression", ROOT / "tests/native/run_bf16_reduction_regression.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT))
    frozen = tmp_path / "frozen/runtime/native/dm05"
    (frozen / "include").mkdir(parents=True)
    (frozen / "include/dm05_cublaslt.h").write_text("class CublasLtContext {};\n")
    (frozen.parent / "common/cuda/src").mkdir(parents=True)  # must not be borrowed
    assert module.common_cublaslt_inputs(frozen) == ([], [], [])
    current = ROOT / "runtime/native/dm05"
    flags, sources, records = module.common_cublaslt_inputs(current)
    owner = current.parent / "common/cuda"
    assert flags == ["-I" + str(owner / "include")]
    assert sources[0] == str(owner / "src/cublaslt_handle.cpp") and sources[-1] == "-lcuda"
    assert all(path.is_file() and owner in path.parents for path in records)
    assert owner / "include/dexinf/cuda/context.h" in records


def test_fake_driver_contract_tests(tmp_path):
    cuda = Path("/usr/local/cuda/include")
    if shutil.which("cmake") is None or not (cuda / "cublasLt.h").is_file():
        pytest.skip("cmake or CUDA toolkit headers unavailable")
    build = tmp_path / "build"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(ROOT / "runtime/native"),
            "-B",
            str(build),
            "-DDEXINF_NATIVE_CONTRACT_TESTS=ON",
            "-DDM05_BUILD_TESTS=OFF",
            "-DCUDAToolkit_ROOT=/usr/local/cuda",
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(["cmake", "--build", str(build), "-j8"], check=True, capture_output=True)
    result = subprocess.run(
        ["ctest", "--output-on-failure"], cwd=build, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "100% tests passed, 0 tests failed out of 2" in result.stdout
