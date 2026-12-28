#!/usr/bin/env python3
"""Stage runtime profiles from execution bundles or a prepared Docker context."""

import argparse
import codecs
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat


FAMILIES = {"dm1", "dm05", "pi05"}
EXECUTABLE = "runtime/bin/dexinf"
DM1_LIBRARY = "runtime/lib/libdexinf_dm1.so"
SHA256 = re.compile(r"[0-9a-f]{64}")
COMPONENT = re.compile(r"[A-Za-z0-9_+.-]+")
TARGET = re.compile(r"[a-z0-9][a-z0-9_-]*/[a-z0-9][a-z0-9_-]*")
SHARED_LIBRARY = re.compile(r"lib[A-Za-z0-9_.+-]+\.so(?:\.[0-9]+)*")
PROFILE_NOTICE = "Model assets and execution approval remain with the source bundle."


def unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON key: {key}")
        value[key] = item
    return value


def path_parts(relative):
    parts = PurePosixPath(relative).parts
    if (
        not parts
        or relative != "/".join(parts)
        or any(part in {".", ".."} or not COMPONENT.fullmatch(part) for part in parts)
    ):
        raise ValueError(f"Invalid bundle path: {relative}")
    return parts


@contextmanager
def open_bundle_file(bundle, relative):
    """Read a regular file without following symlinks anywhere in the path."""
    parts = path_parts(relative)
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    with ExitStack() as stack:
        parent = os.open(bundle.anchor, flags)
        stack.callback(os.close, parent)
        for part in (*bundle.parts[1:], *parts[:-1]):
            parent = os.open(part, flags, dir_fd=parent)
            stack.callback(os.close, parent)
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise ValueError(f"Expected a regular file: {bundle / relative}")
            yield source


def is_notice(parts):
    name = parts[-1].upper()
    if len(parts) != 1 and parts[0] != "licenses":
        return False
    if name in {"LICENSE", "NOTICE", "COPYING"}:
        return True
    if name in {"README.IJG", "SENTENCEPIECE_LICENSE", "PROVIDER-METADATA.JSON"}:
        return len(parts) > 1
    stem, extension = os.path.splitext(name)
    return extension in {".TXT", ".MD", ".RST"} and (
        stem.startswith(("LICENSE", "NOTICE", "COPYING"))
        or stem.endswith(("-LICENSE", "_LICENSE", "-NOTICE", "_NOTICE"))
    )


def is_runtime_file(relative, parts):
    if relative.startswith("runtime/bin/") and relative != EXECUTABLE:
        raise ValueError(f"Unexpected runtime binary: {relative}")
    if parts[:2] != ("runtime", "lib"):
        return relative == EXECUTABLE
    if len(parts) != 3 or not SHARED_LIBRARY.fullmatch(parts[-1]):
        raise ValueError(f"Expected a shared library in runtime/lib: {relative}")
    return True


def file_identity(record, path):
    digest = record.get("sha256") if isinstance(record, dict) else None
    size = record.get("size_bytes") if isinstance(record, dict) else None
    if (
        not isinstance(digest, str)
        or not SHA256.fullmatch(digest)
        or type(size) is not int
        or size < 1
    ):
        raise ValueError(f"Invalid file identity for {path}")
    return digest, size


def select_bundle(bundle):
    with open_bundle_file(bundle, "manifest.json") as source:
        manifest_bytes = source.read()
    manifest = json.loads(manifest_bytes, object_pairs_hook=unique_object)
    if not isinstance(manifest, dict) or (
        type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 2
        or manifest.get("kind") != "execution_bundle"
    ):
        raise ValueError(f"Expected a schema 2 execution bundle: {bundle}")
    family = manifest.get("family")
    runtime = manifest.get("runtime")
    target = manifest.get("target")
    target_name = target.get("name") if isinstance(target, dict) else None
    records = manifest.get("files")
    if (
        not isinstance(family, str)
        or family not in FAMILIES
        or not isinstance(target_name, str)
        or not TARGET.fullmatch(target_name)
        or not isinstance(runtime, dict)
        or runtime.get("executable") != EXECUTABLE
        or not isinstance(records, dict)
        or EXECUTABLE not in records
    ):
        raise ValueError(f"Unsupported runtime profile manifest: {bundle}")

    selected = {}
    runtime_files = {}
    for relative, record in records.items():
        parts = path_parts(relative)
        runtime_file = is_runtime_file(relative, parts)
        if not runtime_file and not is_notice(parts):
            continue
        identity = file_identity(record, bundle / relative)
        selected[relative] = identity
        if runtime_file:
            runtime_files[relative] = identity
    return {
        "family": family,
        "target": target_name,
        "source_manifest": hashlib.sha256(manifest_bytes).hexdigest(),
        "runtime": runtime_files,
        "selected": selected,
    }


def verify_stream(stream, path, identity):
    digest, size = identity
    actual = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        actual.update(chunk)
    if stream.tell() != size or actual.hexdigest() != digest:
        raise ValueError(f"File differs from its manifest record: {path}")


def collect_profiles(bundles):
    profiles = {}
    for bundle in bundles:
        selection = select_bundle(bundle)
        family = selection["family"]
        binary_sha = selection["runtime"][EXECUTABLE][0]
        key = (family, binary_sha)
        profile = profiles.setdefault(
            key,
            {"runtime": selection["runtime"], "targets": set(), "manifests": set(), "files": {}},
        )
        if profile["runtime"] != selection["runtime"]:
            raise ValueError(f"Conflicting runtime providers for {family}/{binary_sha}")
        profile["targets"].add(selection["target"])
        profile["manifests"].add(selection["source_manifest"])
        for relative, identity in selection["selected"].items():
            old_identity, first_bundle = profile["files"].setdefault(relative, (identity, bundle))
            if old_identity != identity:
                raise ValueError(
                    f"Conflicting file identities for {family}/{binary_sha}/{relative}"
                )
            if first_bundle != bundle:
                with open_bundle_file(bundle, relative) as source:
                    verify_stream(source, bundle / relative, identity)
    return profiles


def check_context_tree(directory, declared):
    directories = {parent for path in declared for parent in PurePosixPath(path).parents}
    for parent in sorted(directories, key=lambda p: len(p.parts)):
        for entry in (directory / parent).iterdir():
            relative = PurePosixPath(parent / entry.name)
            mode = entry.lstat().st_mode
            if not (
                (stat.S_ISDIR(mode) and relative in directories)
                or (stat.S_ISREG(mode) and relative.as_posix() in declared)
            ):
                raise ValueError(f"Unexpected runtime profile entry: {entry}")


def matches_list(values, pattern):
    return (
        isinstance(values, list)
        and bool(values)
        and all(isinstance(value, str) and pattern.fullmatch(value) for value in values)
    )


def read_context_profile(directory, family):
    digest = directory.name
    if not SHA256.fullmatch(digest) or not stat.S_ISDIR(directory.lstat().st_mode):
        raise ValueError(f"Expected a profile directory named by executable SHA-256: {directory}")
    with open_bundle_file(directory, "profile.json") as source:
        metadata = json.load(source, object_pairs_hook=unique_object)
    fields = {
        "schema_version",
        "family",
        "executable_sha256",
        "targets",
        "source_manifest_sha256s",
        "files",
        "notice",
    }
    if (
        not isinstance(metadata, dict)
        or metadata.keys() != fields
        or type(metadata["schema_version"]) is not int
        or metadata["schema_version"] != 1
        or metadata["family"] != family
        or metadata["executable_sha256"] != digest
        or metadata["notice"] != PROFILE_NOTICE
        or not matches_list(metadata["targets"], TARGET)
        or not matches_list(metadata["source_manifest_sha256s"], SHA256)
        or not isinstance(metadata["files"], dict)
        or EXECUTABLE not in metadata["files"]
    ):
        raise ValueError(f"Invalid runtime profile metadata: {directory / 'profile.json'}")
    files = {}
    for relative, record in metadata["files"].items():
        parts = path_parts(relative)
        if not is_runtime_file(relative, parts) and not is_notice(parts):
            raise ValueError(f"Unexpected runtime profile file: {directory / relative}")
        identity = file_identity(record, directory / relative)
        if record.keys() != {"sha256", "size_bytes"}:
            raise ValueError(f"Unexpected runtime profile file attributes: {directory / relative}")
        files[relative] = (identity, directory)
    if files[EXECUTABLE][0][0] != digest:
        raise ValueError(f"Executable digest differs from runtime profile directory: {directory}")
    check_context_tree(directory, {"profile.json", *files})
    return {
        "targets": metadata["targets"],
        "manifests": metadata["source_manifest_sha256s"],
        "files": files,
    }


def collect_context(directory, *, dm1_only=False):
    if (
        ".." in directory.parts
        or directory.resolve(strict=True) != directory
        or not directory.is_dir()
    ):
        raise ValueError("Runtime profiles context must be a real directory without symlinks")
    profiles = {}
    for entry in directory.iterdir():
        if entry.name == "LICENSE" and stat.S_ISREG(entry.lstat().st_mode):
            continue
        if entry.name not in FAMILIES or not stat.S_ISDIR(entry.lstat().st_mode):
            raise ValueError(f"Unexpected runtime profiles context entry: {entry}")
        if dm1_only and entry.name != "dm1":
            raise ValueError(f"Public runtime supports only DM1 profiles: {entry}")
        children = sorted(entry.iterdir())
        if not children:
            raise ValueError(f"Empty runtime profile family: {entry}")
        for profile in children:
            data = read_context_profile(profile, entry.name)
            if dm1_only:
                for relative in data["files"]:
                    if relative.startswith("runtime/lib/") and relative != DM1_LIBRARY:
                        raise ValueError(
                            f"Unexpected shared library in a public DM1 profile: {relative}"
                        )
            profiles[(entry.name, profile.name)] = data
    return profiles


def verify_context_format(stream, relative):
    if is_runtime_file(relative, path_parts(relative)):
        header = stream.read(20)
        allowed_type = (2, 3) if relative == EXECUTABLE else (3,)
        if (
            len(header) != 20
            or header[:7] != b"\x7fELF\x02\x01\x01"
            or int.from_bytes(header[16:18], "little") not in allowed_type
        ):
            raise ValueError(f"Expected a native ELF runtime file: {relative}")
    else:
        text = codecs.getreader("utf-8")(stream)
        if any("\x00" in chunk for chunk in iter(lambda: text.read(65536), "")):
            raise ValueError(f"Expected a UTF-8 license or notice: {relative}")


def stage_file(bundle, relative, destination, identity, *, check_format=False):
    _, size = identity
    with open_bundle_file(bundle, relative) as source:
        if os.fstat(source.fileno()).st_size != size:
            raise ValueError(f"Source size differs from manifest: {bundle / relative}")
        if check_format:
            verify_context_format(source, relative)
            source.seek(0)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as staged:
            shutil.copyfileobj(source, staged, length=1024 * 1024)
    with destination.open("rb") as staged:
        verify_stream(staged, destination, identity)
    destination.chmod(0o755 if relative == EXECUTABLE else 0o644)


def stage_profiles(output, profiles, *, context=None):
    # Claim a fresh directory without replacing an earlier context. Create metadata
    # after the contents have passed the recorded hashes.
    output.mkdir(mode=0o700)
    try:
        if context is not None and (context / "LICENSE").is_file():
            with open_bundle_file(context, "LICENSE") as source:
                verify_context_format(source, "LICENSE")
                source.seek(0)
                with (output / "LICENSE").open("xb") as staged:
                    shutil.copyfileobj(source, staged)
        for (family, binary_sha), profile in sorted(profiles.items()):
            directory = output / family / binary_sha
            inventory = {}
            for relative, (identity, bundle) in sorted(profile["files"].items()):
                stage_file(
                    bundle,
                    relative,
                    directory / relative,
                    identity,
                    check_format=context is not None,
                )
                inventory[relative] = {"sha256": identity[0], "size_bytes": identity[1]}
            metadata = {
                "schema_version": 1,
                "family": family,
                "executable_sha256": binary_sha,
                "targets": sorted(profile["targets"]),
                "source_manifest_sha256s": sorted(profile["manifests"]),
                "files": inventory,
                "notice": PROFILE_NOTICE,
            }
            with (directory / "profile.json").open("x", encoding="utf-8") as stream:
                json.dump(metadata, stream, indent=2, sort_keys=True)
                stream.write("\n")
        output.chmod(0o755)
    except BaseException:
        shutil.rmtree(output)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New build-context directory")
    parser.add_argument(
        "--validate-context", type=Path, help="Prepared runtime profiles context to validate"
    )
    parser.add_argument(
        "bundles", type=Path, nargs="*", help="Completed schema 2 execution bundle directories"
    )
    parser.add_argument(
        "--dm1-only", action="store_true", help="Validate public DM1 runtime profiles"
    )
    args = parser.parse_args()
    if (args.validate_context is not None) == bool(args.bundles):
        parser.error("Provide execution bundle directories or --validate-context")
    if args.dm1_only and args.validate_context is None:
        parser.error("--dm1-only requires --validate-context")
    try:
        bundles = [bundle.absolute() for bundle in args.bundles]
        if any(".." in bundle.parts for bundle in bundles):
            raise ValueError("Bundle paths must not contain parent directory components")
        output = args.out.absolute()
        if ".." in output.parts or output.parent.resolve(strict=True) != output.parent:
            raise ValueError("Output parent must be a real directory without symlinks")
        context = args.validate_context.absolute() if args.validate_context else None
        profiles = (
            collect_context(context, dm1_only=args.dm1_only)
            if context is not None
            else collect_profiles(bundles)
        )
        stage_profiles(output, profiles, context=context)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    for family, binary_sha in sorted(profiles):
        print(output / family / binary_sha)


if __name__ == "__main__":
    main()
