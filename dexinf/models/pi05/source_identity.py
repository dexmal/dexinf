"""Files bound to PI0.5 offline build and diagnostic source receipts."""

from pathlib import Path

from dexinf.artifacts import hash_file

ROOT = Path(__file__).resolve().parents[3]
SOURCE_FILES = tuple(
    sorted(
        {
            *(str(path.relative_to(ROOT)) for path in (ROOT / "dexinf").rglob("*.py")),
            *(str(path.relative_to(ROOT)) for path in (ROOT / "tools/scripts").glob("pi05_*.py")),
            "dexinf/targets.json",
            "tools/__init__.py",
            "tools/scripts/__init__.py",
        }
    )
)


def source_hashes() -> dict[str, str]:
    return {name: hash_file(ROOT / name) for name in SOURCE_FILES}
