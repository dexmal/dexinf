"""Collect notices for dependencies compiled into the DM1 native runtime."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


NOTICE_NAME = re.compile(r"^(?:licen[cs]e|notice|copying|copyright|unlicense)(?:[._-]|$)", re.I)

PYTHON_NOTICES = (
    Path("fla_core-0.5.2.dist-info/licenses/LICENSE"),
    Path("triton-3.6.0.dist-info/licenses/LICENSE"),
)
NLOHMANN_NOTICE = Path("nlohmann-json3-dev/copyright")
CRATE_INVENTORY = Path("rust/crate-inventory.json")


def cargo_metadata(workspace, cargo):
    result = subprocess.check_output(
        [
            cargo,
            "metadata",
            "--locked",
            "--format-version=1",
            "--filter-platform",
            "x86_64-unknown-linux-gnu",
            "--features",
            "dexinf-runtime/dm1",
        ],
        cwd=workspace,
        text=True,
    )
    return json.loads(result)


def linked_packages(metadata):
    packages = {package["id"]: package for package in metadata["packages"]}
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    (runtime,) = (
        package
        for package in packages.values()
        if package["name"] == "dexinf-runtime" and package["id"] in metadata["workspace_members"]
    )
    pending = [runtime["id"]]
    visited = set()
    while pending:
        package_id = pending.pop()
        if package_id in visited:
            continue
        visited.add(package_id)
        package = packages[package_id]
        targets = package["targets"]
        if all("proc-macro" not in target["kind"] for target in targets):
            if package["source"] is not None:
                yield package
            for dependency in nodes[package_id]["deps"]:
                if any(kind["kind"] is None for kind in dependency["dep_kinds"]):
                    pending.append(dependency["pkg"])


def crate_notices(package):
    root = Path(package["manifest_path"]).parent
    files = {path for path in root.rglob("*") if path.is_file() and NOTICE_NAME.match(path.name)}
    if package["license_file"]:
        files.add(root / package["license_file"])
    if not files:
        raise ValueError(f"No bundled license notice in {package['name']} {package['version']}")
    return sorted(files)


def copy_notice(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    destination.chmod(0o644)


def stage_notices(metadata, site_packages, nlohmann_notice, output):
    output.mkdir()
    crates = []
    for package in sorted(
        linked_packages(metadata), key=lambda item: (item["name"], item["version"])
    ):
        root = Path(package["manifest_path"]).parent
        name = f"{package['name']}-{package['version']}"
        for notice in crate_notices(package):
            copy_notice(notice, output / "rust" / name / notice.relative_to(root))
        crates.append(
            {"name": package["name"], "version": package["version"], "license": package["license"]}
        )
    if not crates:
        raise ValueError("The release Cargo dependency graph contains no third-party crates")
    (output / CRATE_INVENTORY).write_text(json.dumps(crates, indent=2) + "\n")
    for relative in PYTHON_NOTICES:
        copy_notice(site_packages / relative, output / relative)
    copy_notice(nlohmann_notice, output / NLOHMANN_NOTICE)


def install_context(source, output):
    """Install only the inventory and license notices emitted by stage_notices."""
    files = set()
    for path in source.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Expected a plain notice file or directory: {path}")
        if path.is_file():
            files.add(path.relative_to(source))

    required = {CRATE_INVENTORY, NLOHMANN_NOTICE, *PYTHON_NOTICES}
    if not required.issubset(files):
        raise ValueError("Incomplete runtime-notices context")
    crates = json.loads((source / CRATE_INVENTORY).read_text(encoding="utf-8"))
    if not isinstance(crates, list) or not crates:
        raise ValueError("Expected a nonempty crate inventory")
    expected = set()
    for crate in crates:
        if (
            not isinstance(crate, dict)
            or crate.keys() != {"name", "version", "license"}
            or not all(isinstance(crate[key], str) and crate[key] for key in ("name", "version"))
            or not (crate["license"] is None or isinstance(crate["license"], str))
        ):
            raise ValueError("Invalid crate inventory entry")
        expected.add(f"{crate['name']}-{crate['version']}")

    found = set()
    for relative in files - required:
        parts = relative.parts
        if (
            len(parts) < 3
            or parts[0] != "rust"
            or parts[1] not in expected
            or not NOTICE_NAME.match(relative.name)
        ):
            raise ValueError(f"Unexpected file in runtime-notices context: {relative}")
        found.add(parts[1])
    if found != expected:
        raise ValueError("Missing license notices for crates in the inventory")
    output.mkdir(parents=True)
    try:
        for relative in sorted(files):
            path = source / relative
            if "\x00" in path.read_text(encoding="utf-8"):
                raise ValueError(f"Expected a UTF-8 license or notice: {relative}")
            copy_notice(path, output / relative)
    except BaseException:
        shutil.rmtree(output)
        raise


def main():
    if sys.argv[1:2] == ["--install-context"]:
        parser = argparse.ArgumentParser(description=install_context.__doc__)
        parser.add_argument("context", type=Path)
        parser.add_argument("output", type=Path)
        args = parser.parse_args(sys.argv[2:])
        install_context(args.context, args.output)
        return

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use --install-context CONTEXT OUTPUT to install prepared notices.",
    )
    parser.add_argument("workspace", type=Path)
    parser.add_argument("site_packages", type=Path)
    parser.add_argument("nlohmann_notice", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cargo", default="cargo")
    args = parser.parse_args()
    metadata = cargo_metadata(args.workspace, args.cargo)
    stage_notices(metadata, args.site_packages, args.nlohmann_notice, args.output)


if __name__ == "__main__":
    main()
