"""Create the warm balanced-only packed-vs-stock comparator, never launch."""
import hashlib
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE="d2921835ba69f727f955fc3824f189b0887230b5adb6fa01a47f748da760bb7d"
NAME="q8_packed_gemm_warm.cpp.hip"


def build():
    raw=(HERE/"q8_packed_gemm_compare.hip").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=BASE:
        raise ValueError("wrong fixed verified stock/packed source")
    s=raw.decode("ascii")
    start=s.index("float compare(const std::vector<float>&")
    stop=s.index("\n}\n\nint main",start)
    s=s[:start]+s[stop:]
    start=s.index('    if (mode!="--cpu-only"')
    stop=s.index('    need(!std::getenv',start)
    s=s[:start]+'''    if (mode!="--warm-balanced-device") return 2;
    Fixture f;
    std::vector<float> got(cells);
'''+s[stop:]
    start=s.index("    const auto stock_ns=clocked")
    stop=s.index("    return 0;\n} catch",start)
    s=s[:start]+'''    enum class Route { stock, all, kept };
    const char* names[]={"stock","packed_full","packed_kept"};
    const auto execute=[&](Route route) {
        // Each route starts with the same NaN-filled detached target.
        // Initialize and fence before timing, with no stale publication.
        ok(hipMemsetAsync(published.p,0xff,cells*sizeof(float),owner.s));
        ok(hipStreamSynchronize(owner.s));
        const auto time=clocked([&]{
            if (route==Route::stock) {
                strata::poly::attend_batch(owner.h,q.p,nullptr,nullptr,p::tile_begin,p::tile_rows,stock_score.p,
                    stock_score.n,stock_work.p,stock_output.p,b::width,b::q_heads,b::kv_heads,1.f/16,owner.s,
                    0,0,false,{k.p,ks.p},{v.p,vs.p},k_work.p,v_work.p,k_work.n);
                // Same pressure as the detached packed publication:
                // require completion of compute, then copy all output
                // into the same custody target and require completion.
                ok(hipStreamSynchronize(owner.s));
                ok(hipMemcpyAsync(published.p,stock_output.p,cells*sizeof(float),hipMemcpyDeviceToDevice,owner.s));
                ok(hipStreamSynchronize(owner.s));
            } else {
                need(p::publish_fixed(owner.h,owner.s,backing,q.p,route==Route::kept,ws,published.p),
                     "packed warm publication refused");
            }
        });
        // This checks full output custody only, outside the timer:
        // not an oracle rerun, quality comparison or retuning.
        published.download(got);
        need(std::all_of(got.begin(),got.end(),[](float x){return std::isfinite(x);}),
             "incomplete warm output publication");
        return time;
    };
    constexpr Route S=Route::stock,F=Route::all,K=Route::kept;
    const Route warmups[][3]={{S,F,K},{K,F,S}};
    const Route blocks[][3]={{S,F,K},{F,S,K},{F,K,S},{K,F,S},{K,S,F},{S,K,F}};
    for (const auto& block:warmups) for (auto route:block) (void)execute(route);
    std::cout<<"BFLA_PACKED_WARM_HEADER warmups_per_route=2 balanced_blocks=6 cells_per_publication="<<cells<<'\\n';
    for (unsigned i=0;i<6;++i) for (unsigned j=0;j<3;++j) {
        const auto route=blocks[i][j];
        const auto ns=execute(route);
        std::cout<<"BFLA_PACKED_WARM_SAMPLE block="<<i<<" order="<<j<<" route="<<names[static_cast<int>(route)]
                 <<" ns="<<ns<<'\\n';
    }
    std::cout<<"BFLA_PACKED_WARM_DONE samples=18 complete_custody=pass"<<'\\n';
'''+s[stop:]
    return s


if __name__=="__main__":
    out=Path(sys.argv[1])
    if out.name!=NAME:
        raise ValueError("wrong distinct warm source name")
    with out.open("x",encoding="ascii") as f:
        f.write(build())
