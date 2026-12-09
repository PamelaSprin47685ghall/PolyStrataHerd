#!/usr/bin/env python3
"""Wave 10 adversarial audit for MUSA single-stream fused SAW4 store_kv."""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[3]
SAW4_HPP = ROOT / "features/turboquant-kv/include/saw4_gpu.hpp"
SAW4_HIP = ROOT / "features/turboquant-kv/src/saw4.hip"
SEAMS_CUDA = ROOT / "features/turboquant-kv/src/seams_cuda.cpp"


def test_saw4_store_kv_contract():
    hpp = SAW4_HPP.read_text(encoding="utf-8")
    hip = SAW4_HIP.read_text(encoding="utf-8")
    seams = SEAMS_CUDA.read_text(encoding="utf-8")

    # 1. Header declaration under MUSA/HIP guard
    assert "void store_kv(" in hpp, "saw4_gpu.hpp missing store_kv declaration"

    # 2. Kernel & host launcher in saw4.hip
    assert "encode_kv_kernel" in hip, "saw4.hip missing encode_kv_kernel"
    m_kern = re.search(r"__global__\s+void\s+encode_kv_kernel\b.*?\n\}", hip, re.S)
    assert m_kern, "encode_kv_kernel body not found"
    kb = m_kern.group(0)
    assert "blockIdx.y" in kb or "blockIdx.z" in kb, "encode_kv_kernel must select K vs V via grid y/z"
    assert "HERD_GPU_TRAP()" in kb, "encode_kv_kernel must trap on negative target row"
    assert "at ? static_cast<int64_t>(*at) : pos" in kb, "encode_kv_kernel must honor both device *at and host pos"

    m_host = re.search(r"void store_kv\(.*?\n\}", hip, re.S)
    assert m_host, "store_kv host wrapper not found"
    hb = m_host.group(0)
    assert "kSawGroupDim" in hb and "kMaxGridX" in hb and "if (!rows) return;" in hb, (
        "store_kv must validate width alignment, grid overflow, and rows==0 early return"
    )
    assert "dim3(" in hb and ", 2)" in hb, "store_kv must launch 2-plane K/V grid in a single launch"

    # 3. seams_cuda.cpp::store calls store_kv strictly under __MUSA_BUILD__
    m_st = re.search(r"void store\(Cache c,.*?\n\}", seams, re.S)
    assert m_st, "seams_cuda.cpp::store not found"
    st = m_st.group(0)
    assert "#if defined(__MUSA_BUILD__)" in st and "herd::saw4::store_kv(" in st, (
        "seams_cuda.cpp::store must route single-stream SAW4 K+V to store_kv under __MUSA_BUILD__"
    )
    assert "herd::saw4::store_key(" in st and "herd::saw4::store_value(" in st, (
        "Non-MUSA CUDA path must retain store_key + store_value"
    )
    print("PASS: SAW4 MUSA single-stream fused store_kv contract & CUDA isolation audit")


if __name__ == "__main__":
    test_saw4_store_kv_contract()
    print("ALL WAVE10 MUSA SAW4 STORE_KV AUDITS PASSED")
