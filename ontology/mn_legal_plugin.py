#!/usr/bin/env python3
"""ontology-anything Protocol 1 plugin for Mongolian legislative texts (0 MNT)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ONTOLOGY_DIR = str(Path(__file__).resolve().parent)
if _ONTOLOGY_DIR not in sys.path:
    sys.path.insert(0, _ONTOLOGY_DIR)

from statutory_extractor import extract_for_plugin_chunks  # noqa: E402


def main() -> None:
    req = json.load(sys.stdin)
    out = extract_for_plugin_chunks(req)
    print(
        f"mn_legal_statutory: {len(out.get('entities', []))} entities, {len(out.get('relations', []))} relations",
        file=sys.stderr,
    )
    json.dump(out, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main()
