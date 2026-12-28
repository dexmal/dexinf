"""Update the builder stages in the combined Dockerfile from Dockerfile.build."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RUNTIME_STAGE = "FROM scratch AS runtime-profiles\n"
HEADER = (
    "# Builder stages are generated from Dockerfile.build.\n"
    "# Run python tools/docker/builder/sync_dockerfile.py after changing them.\n"
    "# Optional named BuildKit context: --build-context runtime-profiles=/path/to/profiles\n"
)


def combined_dockerfile():
    builder = (ROOT / "Dockerfile.build").read_text()
    # Both standalone files have a runtime-deps stage. Preserve the combined
    # Dockerfile's existing target names when embedding the builder.
    builder = builder.replace(" AS runtime-deps\n", " AS builder-deps\n")
    builder = builder.replace("--from=runtime-deps ", "--from=builder-deps ")
    _, runtime = (ROOT / "Dockerfile").read_text().split(RUNTIME_STAGE, 1)
    return HEADER + builder.rstrip() + "\n\n" + RUNTIME_STAGE + runtime


if __name__ == "__main__":
    (ROOT / "Dockerfile").write_text(combined_dockerfile())
