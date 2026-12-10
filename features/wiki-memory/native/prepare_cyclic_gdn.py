"""Inject the isolated full-layer cyclic GDN diagnostic, not serving code."""
from prepare_unaligned import prepare_unaligned_driver, prepare_unaligned_qwen4, replace

INC = """#include <cerrno>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <spawn.h>
#include <sys/wait.h>
extern char **environ;

namespace {
void discard_wiki_exchange(const std::string& input, const std::string& output) {
    // Successful layer exchanges have no downstream readers. Keep only the
    // current layer on disk (or tmpfs); the host owns failure cleanup.
    const int input_status = std::remove(input.c_str());
    const int output_status = std::remove(output.c_str());
    if (input_status != 0 || output_status != 0)
        throw std::runtime_error("could not retire Wiki layer exchange");
}
}
"""

FUNCTION = """void Qwen4::gdn(Block& B, int n) {
"""
SETUP = r"""void Qwen4::gdn(Block& B, int n) {
    const char* wiki_cycle = pos_ == 0 ? std::getenv("HERD_WIKI_CYCLIC_GDN_DIR") : nullptr;
"""

FUSED = "    if (!rows_of_ && B.wqkv_gate.p && B.beta_alpha.p && s_dim_ == 128 && n < 16) {"
BEFORE = """    conv4_silu(proj, B.past, fp(B.conv), qkv_, conv_dim_, n, st_,
"""
BODY = r"""    if (wiki_cycle) {
        const auto layer = &B - blocks_.data();
        if (layer < 0 || layer >= n_layer_ || rows_of_ || recording_ || snap_bits_ ||
            n < 4 || n > 8192 || s_dim_ <= 0 || s_dim_ > 256 || conv_dim_ > 65536 ||
            v_heads_ <= 0 || v_heads_ > 256)
            throw std::runtime_error("cyclic GDN requires one fresh complete text-only layer window");
        const char* worker = std::getenv("HERD_WIKI_CYCLIC_GDN_WORKER");
        if (!worker || *worker != '/')
            throw std::runtime_error("cyclic GDN solver must be an absolute executable");
        const std::string stem = std::string(wiki_cycle) + "/layer-" + std::to_string(layer);
        const std::string input = stem + ".projected";
        const std::string output = stem + ".state";
        const std::string pages_path = std::string(wiki_cycle) + "/pages";
        std::ifstream pages_file(pages_path);
        std::vector<int> pages;
        int rows = 0, page;
        while (pages_file >> page) {
            if (page <= 0 || page > n - rows)
                throw std::runtime_error("invalid cyclic GDN page rows");
            pages.push_back(page);
            rows += page;
        }
        if (!pages_file.eof() || rows != n)
            throw std::runtime_error("cyclic GDN diagnostic must receive all declared pages in one call");
        ck(cudaStreamSynchronize(cs(st_)), "cyclic GDN projections fence");
        std::vector<float> q((size_t) n * conv_dim_), gates((size_t) n * v_heads_);
        std::vector<float> weights((size_t) conv_dim_ * 4);
        std::vector<float> head(v_heads_);
        auto copy_out = [&](auto& value, const float* dev) {
            ck(cudaMemcpy(value.data(), dev, value.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "cyclic GDN projection copy");
        };
        std::ofstream record(input, std::ios::binary | std::ios::trunc);
        const uint32_t header[] = {0x31444757, (uint32_t) n, (uint32_t) conv_dim_,
                                    (uint32_t) s_dim_, (uint32_t) k_heads_, (uint32_t) v_heads_};
        record.write((const char*) header, sizeof header);
        record.write((const char*) &rms_eps_, sizeof rms_eps_);
        auto write_project = [&](auto& vector, const float* from) {
            copy_out(vector, from);
            record.write((const char*) vector.data(), vector.size() * sizeof(float));
        };
        write_project(q, proj);
        write_project(weights, fp(B.conv));
        write_project(gates, alpha);
        write_project(gates, beta);
        write_project(head, fp(B.dt));
        write_project(head, fp(B.a));
        record.close();
        if (!record) throw std::runtime_error("cyclic GDN projection record not written");
        char* argv[] = {const_cast<char*>(worker), const_cast<char*>(input.c_str()),
                        const_cast<char*>(pages_path.c_str()), const_cast<char*>(output.c_str()), nullptr};
        pid_t child = 0;
        if (posix_spawn(&child, worker, nullptr, nullptr, argv, environ) != 0)
            throw std::runtime_error("cyclic GDN solver not started");
        int status = 0;
        pid_t waited;
        do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
        if (waited != child || !WIFEXITED(status) || WEXITSTATUS(status))
            throw std::runtime_error("cyclic GDN solver failed");
        std::vector<float> shared((size_t) v_heads_ * s_dim_ * s_dim_);
        std::ifstream in(output, std::ios::binary);
        if (!in.read((char*) shared.data(), shared.size()*sizeof(float)) ||
            in.peek() != std::char_traits<char>::eof() ||
            !std::all_of(shared.begin(), shared.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("invalid solved cyclic GDN state");
        in.close();
        discard_wiki_exchange(input, output);
        std::vector<float> conv((size_t) 3 * conv_dim_);
        for (int c = 0; c < conv_dim_; ++c)
            for (int j = 0; j < 3; ++j)
                conv[(size_t) c*3+j] = q[(size_t) (n-3+j)*conv_dim_+c];
        h2d(B.past, conv.data(), conv.size()*sizeof(float));
        conv4_silu(proj, B.past, fp(B.conv), qkv_, conv_dim_, n, st_, nullptr, 0, 0);
        // Every page starts from the same analytic equilibrium. Output
        // gating and normalization remain in the original CUDA kernel.
        int first = 0;
        for (auto count : pages) {
            h2d(B.s, shared.data(), shared.size()*sizeof(float));
            gdn_step_sigmoid(qkv_ + (size_t) first*conv_dim_, alpha + (size_t) first*v_heads_,
                             beta + (size_t) first*v_heads_, fp(B.dt), fp(B.a), B.s,
                             z + (size_t) first*d_inner_, fp(B.o_norm), gated_ + (size_t) first*d_inner_,
                             s_dim_, v_heads_, k_heads_, count, rms_eps_, st_, nullptr, 0, 0);
            first += count;
        }
        h2d(B.s, shared.data(), shared.size()*sizeof(float));
        ck(cudaStreamSynchronize(cs(st_)), "cyclic GDN state publication fence");
        lin(B.wo, gated_, ao_, n);
        std::fprintf(stderr, "strata-poly: wiki cyclic GDN layer=%td rows=%d pages=%zu\n", layer, n, pages.size());
        return;
    }
""" + BEFORE

def prepare_cyclic_qwen4(raw):
    text = prepare_unaligned_qwen4(raw)
    for old,new in ((FUNCTION, SETUP),(FUSED,FUSED.replace("if (!rows_of_", "if (!wiki_cycle && !rows_of_")),
                    (BEFORE,BODY),(PLE_PREV,PLE_WRAP),(PLE_CONV,PLE_SEED),(ATTN_BRANCH,ATTN_CYCLIC),(QSA_IDS,QSA_CAPTURE)):
        text = replace(text,old,new)
    return INC + text


# Periodic PLE: both the discrete n-gram and the dilated continuous history
# get past rows from the same complete ring. Ordinary decoding is unchanged.
PLE_PREV = """                if (pp < 0) return -1;
                if (pp >= pos_) return cur[(size_t) (pp - pos_)];"""
PLE_WRAP = r"""                if (pp < 0) {
                    if (pos_ == 0 && std::getenv("HERD_WIKI_CYCLIC_GDN_DIR"))
                        return cur[(size_t) ((pp % n + n) % n)];
                    return -1;
                }
                if (pp >= pos_) return cur[(size_t) (pp - pos_)];"""
PLE_CONV = """        q4_ple_conv_res(ple_conv_in_, ple_gated_, fp(B.ple_conv1d), B.ple_hist, r_, hc_dim_, ple_conv_k_, ple_dil_,
"""
PLE_SEED = r"""        if (pos_ == 0 && std::getenv("HERD_WIKI_CYCLIC_GDN_DIR")) {
            if (n < 4 || n > 8192 || ple_hist_len_ <= 0 || ple_hist_len_ > 16)
                throw std::runtime_error("invalid cyclic PLE layer window");
            ck(cudaStreamSynchronize(cs(st_)), "cyclic PLE input fence");
            std::vector<float> rows((size_t) n * hc_dim_), tail((size_t) hc_dim_ * ple_hist_len_);
            ck(cudaMemcpy(rows.data(), ple_conv_in_, rows.size()*sizeof(float), cudaMemcpyDeviceToHost),
               "cyclic PLE input");
            for (int c = 0; c < hc_dim_; ++c)
                for (int j = 0; j < ple_hist_len_; ++j) {
                    const int r = ((j-ple_hist_len_) % n + n) % n;
                    tail[(size_t) c*ple_hist_len_+j] = rows[(size_t) r*hc_dim_+c];
                }
            h2d(B.ple_hist, tail.data(), tail.size()*sizeof(float));
            ck(cudaStreamSynchronize(cs(st_)), "cyclic PLE history fence");
        }
""" + PLE_CONV


COMPLETE_ANCHOR = "        // The last token goes in alone,"
COMPLETE = r"""        if (std::getenv("HERD_WIKI_CYCLIC_COMPLETE")) {
            if (!prefill_only || r.resume != 0 || !pictures.at.empty() || between || !co_read.empty() ||
                n < 4 || n > 8192 || n > engine.max_read() ||
                !std::getenv("HERD_WIKI_CYCLIC_GDN_DIR") || !std::getenv("HERD_WIKI_CYCLIC_QSA_WORKER"))
                throw std::runtime_error("cyclic Wiki bootstrap requires a complete fresh native window");
            // Initialization produces no logits. The ordinary split before
            // the final token would leave the last row outside the ring.
            const std::function<bool(int, int)> turn = [&](int done, int of) {
                if (stop.load()) return false;
                on_progress(n * done / of, n, ms_since(t0), false);
                return true;
            };
            if (!engine.read(ids.data(), (int) n, nullptr, 0, &turn)) {
                engine.end_read();
                kept.drop();
                r.finish = "cancel";
                return r;
            }
            engine.end_read();
            kept.read(ids.data(), n);
            kept.prompt_was(n);
            on_progress(n, n, ms_since(t0), false);
            r.read = n;
            r.prompt_ms = ms_since(t0);
            r.finish = "stop";
            return r;
        }

""" + COMPLETE_ANCHOR


def prepare_cyclic_driver(raw):
    text = prepare_unaligned_driver(raw)
    old = 'if (std::getenv("HERD_WIKI_SPLICE_ROWS") || std::getenv("HERD_WIKI_APPLY_CHANGED_ROWS"))'
    text = replace(text, old, old.replace("if (", 'if (std::getenv("HERD_WIKI_CYCLIC_GDN_DIR") || ', 1))
    return replace(text, COMPLETE_ANCHOR, COMPLETE)


# This phase replaces only the attention readout during cyclic initialization.
# The same engine still stores its real geometry and uses the ordinary output
# gate/projection. Later request-side long-context retrieval is separate.
ATTN_BRANCH = "    if (use_qsa) {\n        head_norm_rope(idx_qraw_,"
ATTN_CYCLIC = r"""    if (const char* qsa_worker = pos == 0 && std::getenv("HERD_WIKI_CYCLIC_GDN_DIR")
                                     ? std::getenv("HERD_WIKI_CYCLIC_QSA_WORKER") : nullptr) {
        const char* dir = std::getenv("HERD_WIKI_CYCLIC_GDN_DIR");
        if (*qsa_worker != '/' || axes || at || first != pos || n < 4 || n > 8192 ||
            B.idx_block <= 0 || kv_ring() || basinkv_on())
            throw std::runtime_error("invalid cyclic text QSA window");
        const auto stem = std::string(dir) + "/attention-" + std::to_string(il);
        const auto input = stem + ".projected";
        const auto output = stem + ".readout";
        const auto pages_path = std::string(dir) + "/pages";
        ck(cudaStreamSynchronize(cs(st_)), "cyclic QSA input fence");
        std::ofstream record(input, std::ios::binary | std::ios::trunc);
        const uint32_t header[] = {0x32415157, (uint32_t) n, (uint32_t) head_dim_, (uint32_t) n_head_,
                                    (uint32_t) n_kv_, (uint32_t) n_rot_, (uint32_t) B.idx_block,
                                    use_qsa ? (uint32_t) idx_heads_ : 0u,
                                    use_qsa ? (uint32_t) idx_dim_ : 0u,
                                    (uint32_t) qsa_top_blocks(B.idx_block)};
        const float hparams[] = {theta_scale_, attn_scale_, rms_eps_};
        record.write((const char*) header, sizeof header);
        record.write((const char*) hparams, sizeof hparams);
        auto write_project = [&](const float* from, size_t count) {
            std::vector<float> value(count);
            ck(cudaMemcpy(value.data(), from, count*sizeof(float), cudaMemcpyDeviceToHost), "cyclic QSA projection");
            record.write((const char*) value.data(), value.size()*sizeof(float));
        };
        write_project(qg_, (size_t) n*n_head_*2*head_dim_);
        write_project(kraw_, (size_t) n*n_kv_*head_dim_);
        write_project(v_, (size_t) n*n_kv_*head_dim_);
        write_project(fp(B.q_norm), head_dim_);
        write_project(fp(B.k_norm), head_dim_);
        if (use_qsa) {
            write_project(idx_qraw_, (size_t) n*idx_heads_*idx_dim_);
            write_project(idx_kraw_, (size_t) n*idx_dim_);
            write_project(fp(B.idx_q_norm), idx_dim_);
            write_project(fp(B.idx_k_norm), idx_dim_);
        }
        record.close();
        if (!record) throw std::runtime_error("cyclic QSA projection record not written");
        char* argv[] = {const_cast<char*>(qsa_worker), const_cast<char*>(input.c_str()),
                        const_cast<char*>(pages_path.c_str()), const_cast<char*>(output.c_str()), nullptr};
        pid_t child = 0;
        if (posix_spawn(&child, qsa_worker, nullptr, nullptr, argv, environ) != 0)
            throw std::runtime_error("cyclic QSA worker not started");
        int status = 0;
        pid_t waited;
        do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
        if (waited != child || !WIFEXITED(status) || WEXITSTATUS(status))
            throw std::runtime_error("cyclic QSA worker failed");
        std::vector<float> readout((size_t) n*n_head_*head_dim_);
        std::ifstream in(output, std::ios::binary);
        if (!in.read((char*) readout.data(), readout.size()*sizeof(float)) ||
            in.peek() != std::char_traits<char>::eof() ||
            !std::all_of(readout.begin(), readout.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("invalid cyclic QSA output");
        in.close();
        discard_wiki_exchange(input, output);
        h2d(att_, readout.data(), readout.size()*sizeof(float));
        ck(cudaStreamSynchronize(cs(st_)), "cyclic QSA readout fence");
        std::fprintf(stderr, "strata-poly: wiki cyclic QSA layer=%d rows=%d\n", il, n);
    } else if (use_qsa) {
        head_norm_rope(idx_qraw_,"""


QSA_IDS = """            q4_qsa_attend(q_ + (size_t) off * hq, kc, vc, kq8, vq8, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
"""
QSA_CAPTURE = r"""            if (const char* path = std::getenv("HERD_WIKI_SPARSE_SELECTION")) {
                if (il == 3 && !at && max_blocks > top_blocks && m > 0 && m <= 128 &&
                    qsa_sel_cap_ > 0 && qsa_sel_cap_ <= 8192) {
                    ck(cudaStreamSynchronize(cs(st_)), "wiki sparse receipt fence");
                    std::vector<int32_t> ids((size_t) m*qsa_sel_cap_), counts(m);
                    ck(cudaMemcpy(ids.data(), qsa_sel_ids_, ids.size()*sizeof(int32_t), cudaMemcpyDeviceToHost),
                       "wiki sparse selected IDs");
                    ck(cudaMemcpy(counts.data(), qsa_sel_count_, counts.size()*sizeof(int32_t), cudaMemcpyDeviceToHost),
                       "wiki sparse selected counts");
                    std::ofstream out(path, std::ios::binary | std::ios::app);
                    for (int j = 0; j < m; ++j) {
                        const int32_t count = counts[j];
                        const int32_t position = (int32_t) (pos + off + j);
                        const int32_t complete = (position + 1)/B.idx_block;
                        if (complete <= top_blocks) continue;
                        if (count != top_blocks*B.idx_block + (position + 1)%B.idx_block ||
                            count > qsa_sel_cap_)
                            throw std::runtime_error("invalid native sparse QSA selection");
                        const int32_t header[] = {il, position, complete, top_blocks, count};
                        out.write((const char*) header, sizeof header);
                        out.write((const char*) (ids.data()+(size_t) j*qsa_sel_cap_),
                                  count*sizeof(int32_t));
                    }
                    if (!out) throw std::runtime_error("cannot persist sparse QSA selection receipt");
                }
            }
""" + QSA_IDS
