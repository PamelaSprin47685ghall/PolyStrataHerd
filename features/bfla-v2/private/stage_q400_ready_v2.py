"""Create only a separately hashed READY-capable q400 observer source."""
import argparse
import hashlib
from pathlib import Path

from stage_q400_entry_v2 import generate, V1

BASE_V2_SHA = "588f861a4ad2653e32d3a7cb0095ada20e1d48fa8a9f2a9a7edb4363f4b56fdf"
NAME = "stage3_q400_replay_v2_ready_main.cpp"


def generate_ready(raw):
    if hashlib.sha256(raw).hexdigest()!=BASE_V2_SHA:
        raise ValueError("V2 baseline transformed source changed")
    updated=raw.decode("utf-8")
    before_replay=('#ifndef HERD_BFLA_Q400_CONTROL\n'
                   '    install_exclusive();\n    Session session(*q,sidecar);')
    for src,dst in (
        ('#include "stage3_q400_entry_v2.hpp"',
         '#include "stage3_q400_ready.hpp"\n#include "stage3_q400_entry_v2.hpp"'),
        (before_replay,
         '    if (!std::cout) throw std::runtime_error("q400 READY log is not flushed");\n'
         '    (void)herd::bfla_v2::stage3::q400_ready::pause_if_requested();\n'+before_replay),
    ):
        if updated.count(src)!=1:
            raise ValueError("q400 READY insertion not unique")
        updated=updated.replace(src,dst,1)
    return updated.encode("utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    try:
        if a.output.name!=NAME:
            raise ValueError("wrong distinct q400 READY source name")
        data=generate_ready(generate(V1.read_bytes()))
        with a.output.open("xb") as f:
            f.write(data)
    except (ValueError,OSError) as e:
        p.exit(2,f"q400 READY staging refused: {e}\n")


if __name__=="__main__":
    main()
