"""Build-time source staging only; never executes or installs a candidate."""
import argparse
import hashlib
from pathlib import Path

V1_PIN = "18f86afda2ff92be79173d6057ce0aba5003424ae0e44422ab73de365ad734bf"
V1 = Path(__file__).resolve().with_name("stage3_q400_replay_main.cpp")
V2_BASENAME = "stage3_q400_replay_v2_main.cpp"


def generate(raw):
    if hashlib.sha256(raw).hexdigest() != V1_PIN:
        raise ValueError("unexpected V1 q400 source; re-review transformation")
    src = raw.decode("utf-8")
    replacements = (
        ('#include "native_long_input.hpp"',
         '#include "stage3_q400_entry_v2.hpp"\n#include "stage3_q400_heads_v2.hpp"\n'
         '#ifdef HERD_BFLA_Q400_CONTROL\n#error Private q400 V2 observer only\n#endif\n'
         '#include "native_long_input.hpp"'),
        ('    explicit Session(Q& q):engine(q),replay(&q,q.st_) {}',
         '    herd::bfla_v2::stage3::q400_entry_v2::Sidecar& sidecar;\n'
         '    explicit Session(Q& q,herd::bfla_v2::stage3::q400_entry_v2::Sidecar& s)\n'
         '        :engine(q),replay(&q,q.st_),sidecar(s) {}'),
        ('            const auto& r=*report;',
         '            const auto& r=*report;\n'
         '            sidecar.retain(herd::bfla_v2::stage3::q400_heads_v2::serialize(r));'),
        ('    if (argc!=9 || std::string_view(argv[1])!="--model" || std::string_view(argv[3])!="--prompt" ||\n'
         '        std::string_view(argv[5])!="--forced" || std::string_view(argv[7])!="--out")\n'
         '        throw std::invalid_argument("expected --model FILE --prompt EXPOSED8160.csv --forced FORCED32.csv --out FRESH");',
         '    herd::bfla_v2::stage3::q400_entry_v2::require_argv(argc,argv);'),
        ('    preflight_env();\n    const auto prompt=',
         '    preflight_env();\n    herd::bfla_v2::stage3::q400_entry_v2::Sidecar sidecar;\n    const auto prompt='),
        ('    Session session(*q);','    Session session(*q,sidecar);'),
        ('    if (pos!=prompt_count || samples!=33 || engine->pos()!=8192 || std::fclose(out.release()))\n'
         '        throw std::runtime_error("incomplete original replay");',
         '    if (pos!=prompt_count || samples!=33 || engine->pos()!=8192)\n'
         '        throw std::runtime_error("incomplete original replay");\n'
         '    sidecar.close_original_and_publish(out.release());'),
        (' << std::endl;\n    return 0;\n} catch',
         ' << std::endl;\n    if (!std::cout) throw std::runtime_error("cannot close q400 V2 transcript");\n'
         '    return 0;\n} catch'),
    )
    for old,new in replacements:
        if src.count(old) != 1:
            raise ValueError("fixed q400 V2 transform anchor not unique")
        src = src.replace(old,new,1)
    return src.encode("utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    try:
        if a.output.name != V2_BASENAME:
            raise ValueError("wrong fixed V2 generated basename")
        data = generate(V1.read_bytes())
        with a.output.open("xb") as f:
            f.write(data)
    except (ValueError, OSError) as e:
        p.exit(2, f"q400 V2 staging rejected: {e}\n")


if __name__ == "__main__":
    main()
