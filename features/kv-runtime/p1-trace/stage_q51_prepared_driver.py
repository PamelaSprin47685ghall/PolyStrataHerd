"""Stage the exact optional q51 live-projection linker-wrap driver."""
import argparse
import hashlib
from pathlib import Path

from stage_q51_lineage import ORIGINAL_SHA, replace_one


def stage(original, output):
    data=original.read_bytes()
    if hashlib.sha256(data).hexdigest()!=ORIGINAL_SHA:
        raise ValueError("q51 original source SHA mismatch")
    txt=data.decode("ascii")
    txt=replace_one(txt,'#include "native_saw_q51_bridge.hpp"',
                    '#include "native_saw_q51_bridge.hpp"\n#include "native_saw_q51_lin_wrapper.hpp"')
    txt=replace_one(txt,"void replay(const char* output,bool shadow) {",
                    "void replay(const char* output,bool shadow,bool prepared,bool reject) {")
    txt=replace_one(txt,"        std::optional<NativeSawQ51Bridge> observer;",
                    "        std::optional<NativeSawQ51Bridge> observer;\n"
                    "        std::optional<Q51NativeProjectionScope> private_projection;")
    txt=replace_one(txt,"            active=&*observer;",
                    "            active=&*observer;\n"
                    "            if (prepared) private_projection.emplace(*observer,reject);")
    txt=replace_one(txt,"                receipt=observer->eval(phase,ids,n,logits);",
                    "                receipt=observer->eval(phase,ids,n,logits);\n"
                    "                if (private_projection) private_projection->observe_accepted(receipt);")
    txt=replace_one(txt,"        // Native-only arm proves its exact windows remained pristine.",
                    "        if (private_projection) {\n"
                    '            if (!private_projection->completed()) fatal("SAW missing prepared accepted projection\\n");\n'
                    '            private_projection->write_sealed_sidecar(output);\n'
                    '            std::cout << "SAW_Q51_PREPARED_SIDECAR_V1 bytes=108072\\n";\n'
                    '            std::cout << "SAW_Q51_PREPARED_PROJECTION_V1 route="\n'
                    '                      << (private_projection->used_candidate() ? "candidate"\n'
                    '                          : reject ? "native-forced-reject" : "native-retired-failure")\n'
                    '                      << " pos=51 heads=16 accepted=52\\n";\n'
                    '            if (!std::cout.good()) fatal("SAW prepared stdout failure\\n");\n'
                    "        }\n"
                    "        // Native-only arm proves its exact windows remained pristine.")
    txt=replace_one(txt,'    if (argc!=3 || (mode!="--out" && mode!="--native-out") || !safe_path(argv[2]))',
                    '    const bool reject=mode=="--prepared-fallback-out";\n'
                    '    const bool prepared=reject || mode=="--prepared-out";\n'
                    '    if (argc!=3 || (!prepared && mode!="--out" && mode!="--native-out") || !safe_path(argv[2]))')
    txt=replace_one(txt,'require --preflight-only, --out FRESH_FILE, or --native-out FRESH_FILE',
                    'require --preflight-only or --out/--native-out/--prepared-out/--prepared-fallback-out FRESH_FILE')
    txt=replace_one(txt,'    replay(argv[2],mode=="--out");',
                    '    replay(argv[2],mode!="--native-out",prepared,reject);')
    with output.open("x",encoding="ascii",newline="\n") as f:
        f.write(txt)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archived_original",type=Path)
    p.add_argument("new_tu",type=Path)
    a=p.parse_args()
    try:
        stage(a.archived_original,a.new_tu)
    except (OSError,ValueError) as exc:
        p.exit(1,f"SAW prepared driver stage refused: {exc}\n")


if __name__=="__main__":
    main()
