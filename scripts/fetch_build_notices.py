#!/usr/bin/env python3
"""Install pinned notices for separately supplied runtime dependencies."""

import argparse
from pathlib import Path
import urllib.request

from fetch_acceptance_fleurs import acquire


ORIGIN = "https://raw.githubusercontent.com"
NOTICES = {
    "packaging/macos/ollama-LICENSE.txt": (
        "ollama/ollama/2476d5ead197abe04629651028f83d48dc75d2b2/LICENSE",
        "5934ed2ce0d15154bcdb9c85203210abac0da4314af34081e36df4599f90b226",
        1058,
    ),
    "packaging/model-notices/common/3dspeaker-upstream-Apache-2.0.txt": (
        "modelscope/3D-Speaker/065629c313eaf1a01c65c640c46d77e61e9607b4/LICENSE",
        "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        11357,
    ),
}


def fetch(relative):
    source, _, _ = NOTICES[relative]
    return urllib.request.urlopen(f"{ORIGIN}/{source}", timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_root", type=Path, help="Separate existing build checkout")
    root = parser.parse_args().build_root.resolve(strict=True)
    if not root.is_dir():
        parser.error("build checkout must be a directory")
    for relative, (_, digest, size) in NOTICES.items():
        target = root / relative
        if target.parent.resolve() != target.parent:
            parser.error("notice destination must not traverse a symlink")
        acquire(target, relative, digest, size, fetch=fetch)
        print(f"Verified build notice: {relative}")


if __name__ == "__main__":
    main()
