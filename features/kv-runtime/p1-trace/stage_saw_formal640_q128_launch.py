#!/usr/bin/env python3
"""Freeze a cap640 candidate CLI without changing either earlier artifact."""
import pathlib
import sys
import tempfile

import stage_saw_formal640_q128_lineage as lineage

cut = lineage.cut


def main():
    archive, dest = map(pathlib.Path, sys.argv[1:])
    with tempfile.TemporaryDirectory() as staging:
        original = sys.argv
        try:
            sys.argv = [original[0], str(archive), staging]
            lineage.main()
        finally:
            sys.argv = original
        stage = pathlib.Path(staging)
        h = (stage / "native_saw_formal640_glue.hpp").read_bytes()
        c = (stage / "glue.cpp").read_bytes()
        d = (stage / "main.cpp").read_text()
    d = cut(d, "constexpr unsigned experts=9500, vocab=248320;",
            '''constexpr unsigned experts=9500, vocab=248320;
constexpr auto resident_cap=NativeSawCapture::formal_single_resident_limit;
static_assert(resident_cap==640);
constexpr std::string_view candidate_mode="--candidate-out", native_mode="--native-out";
constexpr const char* usage="require --preflight-only, --candidate-out FRESH_FILE, or --native-out FRESH_FILE";''')
    d = cut(d, "o.max_context=640", "o.max_context=resident_cap")
    d = cut(d, "void run(int argc,char** argv) {", '''void run(int argc,char** argv) {
    if (argc==2 && std::string_view(argv[1])=="--help") {
        std::cout << usage << '\\n';
        return;
    }''')
    d = cut(d, '" prompt=128 singleton=1 expected_rows=1 resident_cap=512 max_append=128 experts=9500 hooks=0 model=0 gpu=0\\n";',
            '''" prompt=128 singleton=1 expected_rows=1 resident_cap=" << resident_cap
                  << " max_append=128 experts=9500 hooks=0 model=0 gpu=0 launch=" << candidate_mode << '\\n';''')
    d = cut(d, '(mode!="--out" && mode!="--native-out")', '(mode!=candidate_mode && mode!=native_mode)')
    d = cut(d, 'throw std::runtime_error("require --preflight-only, --out FRESH_FILE, or --native-out FRESH_FILE");',
            'throw std::runtime_error(usage);')
    d = cut(d, 'mode=="--out"', 'mode==candidate_mode')
    for name, data in (("native_saw_formal640_glue.hpp",h),("glue.cpp",c),("main.cpp",d.encode())):
        with (dest / name).open("xb") as f:
            f.write(data)


if __name__ == "__main__":
    main()
