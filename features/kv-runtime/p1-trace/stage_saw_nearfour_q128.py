#!/usr/bin/env python3
"""Stage one private pre-work bypass from the reviewed exact fixed q128 main."""
import hashlib
import pathlib
import sys

PIN = "0745868b44349a1b4fd887a1e38922e86a91fa753457c25a8383b257a12cca6f"

def main():
    src,dst=map(pathlib.Path,sys.argv[1:])
    raw=src.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PIN:
        raise ValueError("exact prior main pin required")
    s=(raw.decode().replace("NativeSawFormal640","NativeSawNearfourQ128")
       .replace("verify_native_saw_formal640_qwen","verify_native_saw_nearfour_qwen")
       .replace("native_saw_formal640_glue.hpp","native_saw_nearfour_q128_glue.hpp")
       .replace("saw_staged512_workspace_bytes()","nearfour::workspace_bytes(129)")
       .replace("SAW_FORMAL640_","SAW_NEARFOUR_"))
    def cut(a,b):
        nonlocal s
        if s.count(a)!=1: raise ValueError(f"incorrect staging anchor: {a}")
        s=s.replace(a,b)
    cut("!pristine(t.original[0])", "!saw_prework_exact_link_site(t.original[0]) || !pristine(t.original[0])")
    cut("static_cast<float*>(candidate->ptr));", "static_cast<float*>(candidate->ptr),targets.original[0]);")
    cut("std::unique_ptr<NativeSawNearfourQ128::Accepted> singleton;",
        "std::optional<NativeSawNearfourQ128::Accepted> singleton;")
    for field in ("first","end","singleton_probed"):
        cut(f"observed->{field}",f"observed.{field}")
    a=s.index("        if (shadow) {\n            if (!singleton")
    b=s.index("        // Native-only arm",a)
    s=s[:a]+"""        if (shadow) {
            if (!singleton || singleton->first!=128 || singleton->end!=129 ||
                !singleton->singleton_probed)
                fatal("SAW NearFour missing q128 accepted route receipt\\n");
            std::cout << "SAW_NEARFOUR_ROUTE mask=" << singleton->mask << " kind="
                      << (singleton->mask==1023 ? "all_candidate" :
                          singleton->mask ? "mixed" : "all_stock") << '\\n' << std::flush;
        }
"""+s[b:]
    with dst.open("x") as f:
        f.write(s)

if __name__=="__main__":
    main()
