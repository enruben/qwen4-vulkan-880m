#!/usr/bin/env python3
"""Print the absolute file offset of GGUF tensors, one per line, and check their type.

  gguf_offsets.py FILE.gguf NAME[:TYPE]...      e.g. token_embd.weight:IQ4_NL
"""
import sys

from gguf import GGUFReader


def main() -> int:
    r = GGUFReader(sys.argv[1])
    ts = {t.name: t for t in r.tensors}
    for spec in sys.argv[2:]:
        name, _, typ = spec.partition(":")
        if name not in ts:
            sys.exit(f"{sys.argv[1]}: no tensor {name}")
        t = ts[name]
        if typ and t.tensor_type.name != typ:
            sys.exit(f"{name} is {t.tensor_type.name}, expected {typ}")
        print(int(t.data_offset))
    return 0


if __name__ == "__main__":
    sys.exit(main())
