"""Write or verify SHA-256 sums for a staged artifact repository."""

import argparse
import hashlib
from pathlib import Path


def sums(folder, manifest):
    result = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink: {path}")
        if path.is_file() and path != manifest:
            relative = path.relative_to(folder)
            if relative.parts[0] != ".git":
                with path.open("rb") as source:
                    result[relative.as_posix()] = hashlib.file_digest(source, "sha256").hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    manifest = args.folder / "SHA256SUMS.txt"
    actual = sums(args.folder, manifest)
    if args.write:
        if not actual:
            raise ValueError("Refusing to hash an empty stage")
        manifest.write_text("".join(f"{digest}  {name}\n" for name, digest in actual.items()))
    else:
        expected = {}
        for line in manifest.read_text().splitlines():
            digest, name = line.split("  ", 1)
            if name in expected:
                raise ValueError(f"Duplicate manifest entry: {name}")
            expected[name] = digest
        # The Hub may append this transport metadata on first upload.
        if ".gitattributes" not in expected:
            actual.pop(".gitattributes", None)
        if expected != actual:
            mismatch = sorted(name for name in actual.keys() | expected.keys() if actual.get(name) != expected.get(name))
            raise ValueError(f"Checksum mismatch: {mismatch}")
    print(f"SHA-256 verified: {len(actual)} files" if not args.write else f"SHA-256 recorded: {len(actual)} files")


if __name__ == "__main__":
    main()
