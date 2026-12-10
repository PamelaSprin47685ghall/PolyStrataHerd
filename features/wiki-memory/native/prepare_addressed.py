"""Diagnostic addressed attention using native Qwen projections and file rows."""
from prepare_cyclic_gdn import prepare_cyclic_driver, prepare_cyclic_qwen4, replace

DRIVER_GATE = '                const auto rows = wiki_probe_read(kv_path, ids.size()*engine.row_bytes());'
DRIVER_PATCH = r'''                const bool addressed = std::getenv("HERD_WIKI_ADDRESSED_DIR");
                const auto rows = addressed ? std::vector<uint8_t>{}
                                           : wiki_probe_read(kv_path, ids.size()*engine.row_bytes());'''
DRIVER_LOAD = '                engine.load_rows(rows.data(), 0, n, 0, n);'
DRIVER_ADDRESS = r'''                if (!addressed) engine.load_rows(rows.data(), 0, n, 0, n);'''

def prepare_addressed_driver(raw):
    text = prepare_cyclic_driver(raw)
    text = replace(text, DRIVER_GATE, DRIVER_PATCH)
    text = replace(text, DRIVER_LOAD, DRIVER_ADDRESS)
    barrier = 'if (std::getenv("HERD_WIKI_CYCLIC_GDN_DIR") ||'
    return replace(text, barrier, 'if (std::getenv("HERD_WIKI_ADDRESSED_DIR") || std::getenv("HERD_WIKI_CYCLIC_GDN_DIR") ||')

READOUT = '''    if (const char* qsa_worker = pos == 0 && std::getenv("HERD_WIKI_CYCLIC_GDN_DIR")'''
ADDRESSED = r'''    if (const char* dir = std::getenv("HERD_WIKI_ADDRESSED_DIR")) {
        const char* worker = std::getenv("HERD_WIKI_ADDRESSED_WORKER");
        const char* socket = std::getenv("HERD_WIKI_ADDRESSED_SOCKET");
        if ((!socket && (!worker || *worker != '/')) || at || axes || first != pos ||
            n <= 0 || n > 128 || kv_ring() || basinkv_on() || opt_.kv_format != KvFmt::kQ8_0)
            throw std::runtime_error("invalid non-text Wiki addressed query");
        head_norm_rope(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_, theta_scale_,
                       first, n, rms_eps_, st_, nullptr, axes, sections_, nullptr);
        ck(cudaStreamSynchronize(cs(st_)), "addressed QSA query fence");
        const auto stem = std::string(dir) + "/query-" + std::to_string(il) + "-" + std::to_string(pos);
        const auto input = stem + ".projected";
        const auto output = stem + ".readout";
        std::ofstream record(input, std::ios::binary | std::ios::trunc);
        const uint32_t header[] = {0x31445157, (uint32_t) il, (uint32_t) pos, (uint32_t) n,
            (uint32_t) head_dim_, (uint32_t) n_head_, (uint32_t) n_kv_, (uint32_t) n_rot_,
            (uint32_t) B.idx_block, (uint32_t) idx_heads_, (uint32_t) idx_dim_,
            (uint32_t) qsa_top_blocks(B.idx_block)};
        const float hparams[] = {theta_scale_, attn_scale_, rms_eps_};
        record.write((const char*) header, sizeof header);
        record.write((const char*) hparams, sizeof hparams);
        auto write_project = [&](const float* from, size_t count) {
            std::vector<float> value(count);
            ck(cudaMemcpy(value.data(), from, count*sizeof(float), cudaMemcpyDeviceToHost), "addressed QSA projection");
            record.write((const char*) value.data(), value.size()*sizeof(float));
        };
        write_project(q_, (size_t) n*n_head_*head_dim_);
        write_project(k_, (size_t) n*n_kv_*head_dim_);
        write_project(v_, (size_t) n*n_kv_*head_dim_);
        write_project(idx_q_, (size_t) n*idx_heads_*idx_dim_);
        write_project(idx_kraw_, (size_t) n*idx_dim_);
        write_project(fp(B.idx_k_norm), idx_dim_);
        record.close();
        if (!record) throw std::runtime_error("addressed QSA projection record not written");
        if (socket) {
            herd_wiki_diagnostic::addressed_call(socket, input, output);
        } else {
            char* argv[] = {const_cast<char*>(worker), const_cast<char*>(dir), const_cast<char*>(input.c_str()),
                            const_cast<char*>(output.c_str()), nullptr};
            pid_t child = 0;
            if (posix_spawn(&child, worker, nullptr, nullptr, argv, environ) != 0)
                throw std::runtime_error("addressed QSA worker not started");
            int status = 0;
            pid_t waited;
            do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
            if (waited != child || !WIFEXITED(status) || WEXITSTATUS(status))
                throw std::runtime_error("addressed QSA worker failed");
        }
        std::vector<float> readout((size_t) n*n_head_*head_dim_);
        std::ifstream in(output, std::ios::binary);
        if (!in.read((char*) readout.data(), readout.size()*sizeof(float)) ||
            in.peek() != std::char_traits<char>::eof() ||
            !std::all_of(readout.begin(), readout.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("invalid addressed QSA output");
        h2d(att_, readout.data(), readout.size()*sizeof(float));
        ck(cudaStreamSynchronize(cs(st_)), "addressed QSA readout fence");
        in.close();
        discard_wiki_exchange(input, output);
        std::fprintf(stderr, "strata-poly: wiki addressed QSA layer=%d pos=%lld new_rows=%d\n", il, (long long) pos, n);
    } else ''' + READOUT.strip()

def prepare_addressed_qwen4(raw):
    return '#include "addressed_client.hpp"\n' + replace(prepare_cyclic_qwen4(raw), READOUT, ADDRESSED)
