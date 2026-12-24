"""Research fixtures use the same raw tape decoder as the live writer."""
from wiki_memory.qsa_raw_tape import read_tape, HEADER, MAGIC

__all__ = ["read_tape", "HEADER", "MAGIC"]
