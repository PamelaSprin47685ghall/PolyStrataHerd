"""Stage one explicitly opt-in codec driver from the pinned native trial template."""
from hashlib import sha256
from pathlib import Path
import sys

SOURCE = Path(__file__).with_name("p19_native_trial_main.cpp")
SOURCE_PIN = "1d1e44584d01aa6a4071a0d2671b783584de187e2217d813bffa1ba90b2f8e6b"


def transform(src):
    def edit(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError("pinned canonical driver template anchor missing")
        src = src.replace(old, new, 1)

    def section(start, end, new):
        if src.count(start) != 1 or src.count(end) != 1:
            raise ValueError(f"pinned canonical driver template section missing {start!r} -> {end!r}")
        edit(src[src.index(start):src.index(end)], new)

    edit('#include "p19_native_trial.hpp"', '#include "p19_codec_activation.hpp"')
    section("constexpr std::array<std::string_view,4> StaticPins{", "static_assert",
            "constexpr auto M=S::lengths[S::start_matrix],Row=S::lengths[S::gated];\n")
    section("std::vector<float> static_weights(", "void write_all(", r'''
template<class T>
std::vector<T> bound_input(const char* number,std::size_t file_cells,std::size_t use_cells) {
    unsigned descriptor=0;
    require(uint_canonical(number,descriptor)&&descriptor>=3&&
        descriptor<=static_cast<unsigned>(std::numeric_limits<int>::max()),"expected pinned inherited input FD");
    const File f(static_cast<int>(descriptor));
    struct stat a{},b{};
    require(read_stat(f.fd,a)&&S_ISREG(a.st_mode)&&a.st_nlink==1&&use_cells<=file_cells&&
        a.st_size==static_cast<off_t>(file_cells*sizeof(T)),"unexpected canonical input size or descriptor");
    std::vector<T> data(use_cells);
    auto* out=reinterpret_cast<char*>(data.data());
    const auto bytes=use_cells*sizeof(T);
    for (std::size_t at=0;at<bytes;) {
        const auto n=::pread(f.fd,out+at,bytes-at,static_cast<off_t>(at));
        if(n<0&&errno==EINTR) continue;
        require(n>0,"canonical control read failed");
        at+=static_cast<std::size_t>(n);
    }
    require(read_stat(f.fd,b)&&same_stat(a,b),"canonical control changed during read");
    return data;
}
''')
    section('    require(argc==9', '    fixed_env();', r'''
    require(argc==13 && std::string_view(argv[1])=="--model-fd" &&
        std::string_view(argv[3])=="--prefix" && std::string_view(argv[5])=="--native-fd" &&
        std::string_view(argv[7])=="--decoded-fd" && std::string_view(argv[9])=="--prediction-fd" &&
        std::string_view(argv[11])=="--out","private activation requires exact ordered arguments");
''')
    edit('    const auto weights=static_weights(argv[6]);', r'''
    const auto native=bound_input<float>(argv[6],2248960,S::offset(S::count));
    const auto decoded=bound_input<float>(argv[8],M,M);
    const auto prediction=bound_input<double>(argv[10],2*Row,2*Row);
''')
    edit('::lstat(argv[8]', '::lstat(argv[12]')
    section('    restore_admission::Pin experiment{};', '    require(read_stat(model.fd,after)', r'''
    const auto report=P19CodecActivation::run_once(*q,
        {native,decoded,std::span(prediction.data()+Row,Row),tokens.ids[19]});
''')
    edit('::open(argv[8]', '::open(argv[12]')
    section('    write_all(out.fd,report.physical->native->packed);', '\n}\n}\n', r'''
    write_all(out.fd,report.canonical_past);
    write_all(out.fd,report.canonical_matrix);
    write_all(out.fd,report.active_row);
    require(::fsync(out.fd)==0,"cannot seal private activation evidence bytes");
    require(std::printf("LEAP_P19_CANONICAL_CODEC_DONE scope=isolated_fail_stop prefix=0:19 singleton=19:20 past=24576 matrix=524288 row=4096 stock_Wo=once events=%zu,%zu,%zu\n",
        static_cast<std::size_t>(report.events[0]),static_cast<std::size_t>(report.events[1]),
        static_cast<std::size_t>(report.events[2]))>0 && std::fflush(stdout)==0,
        "cannot publish private activation terminal receipt");''')
    return src


def stage(dest):
    raw = SOURCE.read_bytes()
    if sha256(raw).hexdigest()!=SOURCE_PIN:
        raise ValueError("pinned native trial template changed")
    source=transform(raw.decode("ascii"))
    output = dest / "p19_codec_activation_main.cpp"
    with output.open("x", encoding="ascii") as f:
        f.write(source)
    return output


if __name__ == "__main__":
    if len(sys.argv)!=2:
        sys.exit("usage: stage_p19_codec_activation.py FRESH_PRIVATE_DIR")
    try:
        print(stage(Path(sys.argv[1])))
    except (OSError,ValueError) as exc:
        sys.exit(str(exc))
