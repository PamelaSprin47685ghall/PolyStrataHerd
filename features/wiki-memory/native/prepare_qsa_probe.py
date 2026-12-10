"""Generate an experimental one-layer raw/pooled QSA capture, not a feature enable."""
import hashlib

PIN = "0932fa69c6e700c442a021a60bd06d22188d24c7af18798461a651942fd2e323"
ANCHOR = '''                      pos, first, n, rms_eps_, st_, at, baxes);
}'''
CAPTURE = r'''                      pos, first, n, rms_eps_, st_, at, baxes);
    // Private diagnostic build only. Capture the first QSA layer on a
    // short contiguous, text-only request without graph or batch execution.
    const char* probe = std::getenv("HERD_WIKI_QSA_PROBE");
    if (probe && (&B - blocks_.data()) == 3 && !at && !baxes && first == pos
        && pos >= 0 && n > 0 && pos + n <= 256) {
        const int64_t lo = pos / B.idx_block, hi = (pos + n) / B.idx_block;
        std::vector<float> raw((size_t) n * idx_dim_), weight(idx_dim_);
        std::vector<float> pool((size_t) (hi - lo) * idx_dim_);
        ck(cudaStreamSynchronize(cs(st_)), "wiki qsa probe sync");
        ck(cudaMemcpy(raw.data(), idx_kraw_, raw.size() * sizeof(float), cudaMemcpyDeviceToHost), "wiki qsa raw");
        ck(cudaMemcpy(weight.data(), fp(B.idx_k_norm), weight.size() * sizeof(float), cudaMemcpyDeviceToHost), "wiki qsa norm");
        if (!pool.empty())
            ck(cudaMemcpy(pool.data(), B.idx_pool + (size_t) lo * idx_dim_, pool.size() * sizeof(float),
                          cudaMemcpyDeviceToHost), "wiki qsa pool");
        std::ofstream out(probe, std::ios::binary | std::ios::app);
        if (!out) throw std::runtime_error("cannot open wiki QSA projection receipt");
        const int32_t header[] = {(int32_t) pos, n, idx_dim_, B.idx_block, n_rot_, (int32_t) lo, (int32_t) hi};
        const float hparams[] = {theta_scale_, rms_eps_};
        out.write((const char*) header, sizeof header);
        out.write((const char*) hparams, sizeof hparams);
        const auto append = [&](const std::vector<float>& values) {
            if (!values.empty()) out.write((const char*) values.data(), values.size() * sizeof(float));
        };
        append(raw); append(weight); append(pool);
        if (!out) throw std::runtime_error("cannot write wiki QSA projection receipt");
    }
}'''


def prepare_qsa(raw):
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("unrecognized upstream poly/qwen4.cpp")
    text = raw.decode("utf-8")
    if text.count(ANCHOR) != 1:
        raise ValueError("ambiguous Qwen4 indexer capture anchor")
    return text.replace("#include <cstring>", "#include <cstring>\n#include <fstream>", 1).replace(ANCHOR, CAPTURE, 1)

GDN_MMA = '''#ifdef STRATA_POLY_GDN_MMA
    if (!(gdn_mma_.enabled() && !recording_ &&'''
GDN_READ = r'''    const char* wiki_gdn = std::getenv("HERD_WIKI_GDN_PROBE");
    const bool wiki_trace = wiki_gdn && (&B - blocks_.data()) == 0
                            && !recording_ && n >= 4 && n <= 64 && s_dim_ <= 256;
    std::vector<float> wiki_initial;
    if (wiki_trace) {
        wiki_initial.resize((size_t) s_dim_ * s_dim_);
        ck(cudaStreamSynchronize(cs(st_)), "wiki gdn before sync");
        ck(cudaMemcpy(wiki_initial.data(), B.s, wiki_initial.size() * sizeof(float), cudaMemcpyDeviceToHost),
           "wiki gdn initial");
    }
#ifdef STRATA_POLY_GDN_MMA
    if (!(gdn_mma_.enabled() && !recording_ && !wiki_trace &&'''
GDN_OUTPUT = '''                     snap_bits_ ? snap_at_ + (B.s - state_) : nullptr, rec_n_, snap_bits_);
    lin(B.wo, gated_, ao_, n);'''
GDN_WRITE = r'''                     snap_bits_ ? snap_at_ + (B.s - state_) : nullptr, rec_n_, snap_bits_);
    if (wiki_trace) {
        const size_t width = (size_t) (2 * k_heads_ + v_heads_) * s_dim_;
        std::vector<float> projected((size_t) n * width);
        std::vector<float> decay((size_t) n * v_heads_), share((size_t) n * v_heads_);
        std::vector<float> ending(wiki_initial.size());
        ck(cudaStreamSynchronize(cs(st_)), "wiki gdn after sync");
        const auto read = [&](std::vector<float>& host, const float* dev) {
            ck(cudaMemcpy(host.data(), dev, host.size() * sizeof(float), cudaMemcpyDeviceToHost), "wiki gdn probe");
        };
        read(projected, qkv_); read(decay, alpha); read(share, beta); read(ending, B.s);
        std::ofstream out(wiki_gdn, std::ios::binary | std::ios::app);
        if (!out) throw std::runtime_error("cannot open wiki GDN projection receipt");
        const int32_t header[] = {n, s_dim_, k_heads_, v_heads_};
        out.write((const char*) header, sizeof header);
        const auto append = [&](const std::vector<float>& values) {
            out.write((const char*) values.data(), values.size() * sizeof(float));
        };
        append(wiki_initial); append(ending); append(projected); append(decay); append(share);
        if (!out) throw std::runtime_error("cannot write wiki GDN projection receipt");
    }
    lin(B.wo, gated_, ao_, n);'''


def prepare_qsa_gdn(raw):
    text = prepare_qsa(raw)
    for before, after in ((GDN_MMA, GDN_READ), (GDN_OUTPUT, GDN_WRITE)):
        if text.count(before) != 1:
            raise ValueError("ambiguous Qwen4 GDN capture anchor")
        text = text.replace(before, after, 1)
    return text
