#!/usr/bin/env python3
"""Emit a private codec-only TU while preserving the pinned full-precision driver."""
from hashlib import sha256
from pathlib import Path
import sys

SOURCE = Path(__file__).with_name("native_frozen_gdn_transplant.cpp")
SOURCE_PIN = "25aa99f27307938171503ece05626d5fd7951d1629e8fa9f5c0e6263bc306c77"
CONTROL_PIN = "06cde1e6a2cd2290f25b937ef1a5eaf95d0de390c58fdee8fb29575192050437"


def transform(src):
    anchor = "\nint main(int argc,char** argv) {"
    if src.count(anchor) != 1:
        raise ValueError("unexpected full-precision driver main anchor")
    # No modification in any end-to-end device code. Its exact imported
    # readback is against the candidate p19 composite constructed below.
    return src.split(anchor)[0] + r'''
int main(int argc,char** argv) {
    try {
        constexpr std::string_view ControlPin="CONTROL_PIN";
        const bool pre=argc==8 && std::string_view(argv[1])=="--preflight-codec";
        const bool run=argc==9 && std::string_view(argv[1])=="--standalone-stock-gdn-codec";
        if((!pre && !run) || std::string_view(argv[2])!="358637bd")
            throw std::invalid_argument("usage: {--preflight-codec|--standalone-stock-gdn-codec} 358637bd FROZEN_PACK RETAINED_OUTPUT EXACT_CONTROL DECODED_MATRIX DECODED_SHA256 [FRESH_OUTPUT]");
        const std::string_view matrix_pin(argv[7]);
        if(matrix_pin.size()!=64 || matrix_pin==MatrixPin ||
           std::all_of(matrix_pin.begin(),matrix_pin.end(),[](char c){return c=='0';}) ||
           matrix_pin.find_first_not_of("0123456789abcdef")!=std::string_view::npos)
            throw std::invalid_argument("expected nonzero separately verified decoded SHA256, not original B.s");
        if(run) {
            struct stat old{};
            if(::lstat(argv[8],&old)==0 || errno!=ENOENT)
                throw std::invalid_argument("codec continuation output is not fresh");
        }
        const auto in=load(argv[3],Total,PackPin);
        const auto retained=load(argv[4],Retained,RetainedPin);
        const auto exact=load(argv[5],Values,ControlPin);
        const auto* source=retained.data()+P19;
        if(sha(source,P)!=PastPin || sha(source+P,M)!=MatrixPin ||
           std::memcmp(source,exact.data(),bytes(Pair)) ||
           std::memcmp(retained.data()+Retained-(Values-Pair),exact.data()+Pair,bytes(Values-Pair)))
            throw std::invalid_argument("wrong retained p19 pair or exact detached control");
        causal(source,in,Start);
        causal(exact.data()+Pair,in,N);
        const auto matrix=load(argv[6],M,matrix_pin);
        std::vector<float> start(Pair);
        std::memcpy(start.data(),source,bytes(P));
        std::memcpy(start.data()+P,matrix.data(),bytes(M));
        if(sha(start.data(),P)!=PastPin || sha(start.data()+P,M)!=matrix_pin)
            throw std::runtime_error("codec candidate source composite mismatch");
        if(pre) {
            if(std::printf("LEAP_STOCK_GDN_CODEC_PREFLIGHT_OK original_past=exact matrix_sha256=%s phase=host_before_hip\n",argv[7])<0 || std::fflush(stdout))
                throw std::runtime_error("codec preflight receipt write failed");
            return 0;
        }
        const auto out=transplant(in,start.data());
        if(sha(out.data(),P)!=PastPin || sha(out.data()+P,M)!=matrix_pin)
            throw std::runtime_error("candidate p19 readback pin mismatch");
        save(argv[8],out);
        if(std::printf("LEAP_STOCK_GDN_CODEC_DONE pci=0000:07:00.0 range=19:57 observable=post-rms-silu-gate-pre-wo poison=verified imported_past=original imported_matrix=decoded state=disjoint events=3 values=%zu decoded_sha256=%s\n",
                       out.size(),argv[7])<0 || std::fflush(stdout))
            throw std::runtime_error("codec completion receipt write failed");
        return 0;
    } catch(const std::exception& e) {
        std::fprintf(stderr,"Leap detached codec: %s\n",e.what());
        return 2;
    }
}
'''.replace("CONTROL_PIN", CONTROL_PIN)


def stage(dest, source=SOURCE):
    data=source.read_bytes()
    if sha256(data).hexdigest()!=SOURCE_PIN:
        raise ValueError("pinned full-precision driver changed")
    path=dest/"native_frozen_gdn_codec.cpp"
    payload=transform(data.decode()).encode()
    with path.open("xb") as f:
        f.write(payload)
    return path


if __name__=="__main__":
    if len(sys.argv)!=2:
        sys.exit("usage: stage_detached_codec_native.py FRESH_PRIVATE_DIRECTORY")
    try:
        print(stage(Path(sys.argv[1])))
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
