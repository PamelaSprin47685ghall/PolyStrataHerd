"""Stage the distinct q400 V2 detached WO arm; never amend the verified observer."""
import argparse
import hashlib
from pathlib import Path

from stage_q400_entry_v2 import generate, V1
from stage_q400_ready_v2 import generate_ready

ROOT = Path(__file__).resolve().parent
DRIVER = "stage3_q400_replacement_v2_main.cpp"
PINS = {
    "stage3_actual_sparse_shadow.hpp": "a25e94006d02f301744b66c0e0ea1fc52ae113791326eda7e7a5605e4d284a31",
    "qwen35_actual_sparse_capture.cpp": "1e1b1abe0990b5b3e43d805c50a6d080a5d4a76781f17d5a7a62caf7badf7cdd",
    "qwen35_actual_sparse_capture.hpp": "21fd105c44c5511b6dda1cd1b1e8839caf46d9a99b6e54336c4fbb74283bdc88",
    "stage3_q400_entry_v2.hpp": "b4d6d19a90e68a3c470f2bf61be8dd3f691bedb81290866798c0fe46569ba250",
    "stage3_q400_heads_v2.hpp": "65aeb26c1e81fe456512325a9cadae0bf98dd3770b7dd998eb0d9e58e3bdf12a",
    DRIVER: "778e6b83f3d0af8e709b76042598c97e0aa15bd7a5a1caf9d31175db50401ee1",
}


def edit(src, *patches):
    for old, new in patches:
        if src.count(old) != 1:
            raise ValueError("not an exact unique replacement splice: " + old.splitlines()[0])
        src = src.replace(old, new, 1)
    return src


def stage():
    files = {k: (ROOT/k).read_bytes() for k in PINS if k != DRIVER}
    files[DRIVER] = generate_ready(generate(V1.read_bytes()))
    for k, buf in files.items():
        if hashlib.sha256(buf).hexdigest() != PINS[k]:
            raise ValueError("unpinned q400 arm input: " + k)
    files = {k: v.decode("utf-8") for k,v in files.items()}
    files["stage3_actual_sparse_shadow.hpp"] = edit(files["stage3_actual_sparse_shadow.hpp"],
        ("    void before_gate(const GateCapture& g) {\n        if (state_",
         "    const PreGate& before_gate(const GateCapture& g) {\n        if (state_"),
        ("        state_=State::observed;\n", "        state_=State::observed;\n        return report_.kept;\n"),
        ("    void before_gate(const GateCapture& g) {\n        if (!sample_",
         "    const PreGate& before_gate(const GateCapture& g) {\n        if (!sample_"),
        ("        sample_->before_gate(g);", "        return sample_->before_gate(g);"))
    files["qwen35_actual_sparse_capture.hpp"] = edit(files["qwen35_actual_sparse_capture.hpp"],
        ("void original_gate(const pregate::Gate&,Replay&,const std::function<void()>&);",
         "void original_gate(const pregate::Gate&,Replay&,const std::function<void()>&,\n"
         "                       const std::function<void(const PreGate&)>&);"))
    files["qwen35_actual_sparse_capture.cpp"] = edit(files["qwen35_actual_sparse_capture.cpp"],
        ("void NativeCapture::original_gate(const pregate::Gate& gate,Replay& replay,const std::function<void()>& forward) {",
         "void NativeCapture::original_gate(const pregate::Gate& gate,Replay& replay,const std::function<void()>& forward,\n"
         "                                  const std::function<void(const PreGate&)>& stage_kept) {"),
        ("        replay.before_gate({", "        stage_kept(replay.before_gate({"),
        ("q,host.view(visible),dense});", "q,host.view(visible),dense}));"))
    files["stage3_q400_entry_v2.hpp"] = edit(files["stage3_q400_entry_v2.hpp"],
        ("observer.logits.bin", "replacement.logits.bin"), ("observer.heads.json", "replacement.heads.json"))
    files["stage3_q400_heads_v2.hpp"] = edit(files["stage3_q400_heads_v2.hpp"],
        ("original-dense-shadow-only", "private-detached-q400-wo"))
    files[DRIVER] = edit(files[DRIVER],
        ('#include "qwen35_actual_sparse_capture.hpp"',
         '#include "qwen35_actual_sparse_capture.hpp"\n#include "stage3_q400_native_projection.hpp"\n'
         '#ifdef HERD_BFLA_Q400_CONTROL\n#error this arm is replacement only\n#endif'),
        ("    std::optional<trial::NativeCapture> scope;",
         "    std::optional<trial::NativeCapture> scope;\n"
         "    std::optional<q400_native_projection::Scope> projection;\n"
         "    unsigned projected=0;"),
        ("                scope.emplace(*q,b,il,begin,rows);",
         "            {\n                scope.emplace(*q,b,il,begin,rows);\n"
         "                projection.emplace(*q,b,true);\n            }"),
        ("            if (scope) { scope->finish(); scope.reset(); }",
         "            if (scope) {\n                scope->finish();\n"
         "                projection->finish();\n"
         "                projection.reset(); scope.reset(); ++projected;\n            }"),
        ("        if (scope) return scope->selected_store(*q,b,begin,rows,replay,native);",
         "        if (scope) {\n            scope->selected_store(*q,b,begin,rows,replay,native);\n"
         "            projection->stored();\n            return;\n        }"),
        ("        scope->original_gate({out,g,dim,r,step,one,stream},replay,forward);",
         "        const pregate::Gate gate{out,g,dim,r,step,one,stream};\n"
         "        scope->original_gate(gate,replay,[&]{projection->stock_gate(gate);},\n"
         "            [&](const PreGate& kept){\n"
         "                if (!handoff_host::finite(kept)) throw std::logic_error(\"nonfinite exact kept row\");\n"
         "                projection->stage_kept(kept);\n            });"),
        ("            ++accepted;", "            ++accepted;\n"
         "            if (projected!=1) throw std::logic_error(\"wrong exact accepted projection count\");\n"
         "            const auto& kept=report->shadow.kept;\n"
         "            static_assert(sizeof(float)==4 && std::endian::native==std::endian::little);\n"
         "            std::cout<<\"BFLA_Q400_REPLACEMENT projected=1 row=16 offset_f32=65536 kept_le_f32_sha=\"\n"
         "                <<sha256({reinterpret_cast<const char*>(kept.data()),kept.size()*sizeof(float)})<<std::endl;"),
        ("#include <cstdio>", "#include <bit>\n#include <cstdio>"))
    return files


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    files=stage()
    if args.directory.is_symlink() or not args.directory.is_dir() or any(args.directory.iterdir()):
        parser.error("need fresh empty private staging directory")
    for k,v in files.items():
        with (args.directory/k).open("xb") as file:
            file.write(v.encode("utf-8"))


if __name__=="__main__":
    main()
