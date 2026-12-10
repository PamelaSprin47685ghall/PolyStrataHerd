"""Load initial Wiki pages locally without exposing an administration endpoint."""
import argparse
import os
from pathlib import Path

from .loop import Call, encode, execute, strict_arguments
from .store import Store


def load_pages(store, memory_id, source):
    if not memory_id.strip() or len(memory_id) > 200:
        raise ValueError("invalid memory ID")
    if type(source) is not dict:
        raise ValueError("expected an object mapping page titles to Markdown strings")
    initial = store.read(memory_id)
    staged = dict(initial.pages)
    for title, body in source.items():
        validation = execute(staged, Call("import", "wiki__create", encode({"title": title, "body": body})))
        if not validation["ok"]:
            raise ValueError(validation["error"])
    store.commit(memory_id, initial, staged)
    return len(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--memory-id", required=True)
    parser.add_argument("pages", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        # Same size bound as the store, before allocating or decoding the payload.
        with args.pages.open("rb") as f:
            raw = f.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError("input file exceeds 2 MiB")
        n = load_pages(Store(args.db), args.memory_id, strict_arguments(raw))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Wiki import failed: {exc}\n")
    print(f"Imported {n} pages.")


if __name__ == "__main__":
    main()
