// Included inside VitGpuImpl. Explicitly enabled only by STRATA_VIT_MARLIN.
    MarlinIndex marlin_index;
    bool marlin_ready = false;
    int marlin_sms = 0;
    unsigned marlin_configured = 0;
    uint16_t *marlin_a = nullptr, *marlin_c = nullptr;
    int* marlin_locks = nullptr;
    size_t marlin_a_cap = 0, marlin_c_cap = 0, marlin_locks_cap = 0;

    int marlin_select(const Gguf& gg, const std::vector<const GgufTensorInfo*>& ts, std::string& err) {
        if (!marlin_ready) {
            int major = 0, shared = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
                cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) != cudaSuccess ||
                cudaDeviceGetAttribute(&marlin_sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
                major < 8 || shared < 97*1024) {
                err = "Marlin requires CUDA SM80+ with 97 KiB opt-in shared memory";
                return -1;
            }
            const char* dir = std::getenv("STRATA_VIT_MARLIN");
            if (!dir || !*dir || !marlin_index.open(dir, gg.path(), err)) return -1;
            marlin_ready = true;
        }
        int selected = -1;
        for (auto* t : ts) {
            int current = marlin_index.matrices.count(t->name) ? 1 : marlin_index.retained.count(t->name) ? 0 : -1;
            if (current < 0 || (selected >= 0 && current != selected)) {
                err = "Marlin sidecar missing or mixed joined matrix " + t->name;
                return -1;
            }
            selected = current;
        }
        return selected;
    }

    bool marlin_upload(DevW& w, const std::vector<const GgufTensorInfo*>& ts, std::string& err) {
        std::vector<unsigned char> host;
        bool join = ts.size() > 1;
        int kp = 0;
        size_t total_n = 0;
        for (auto* t : ts) {
            auto it = marlin_index.matrices.find(t->name);
            if (it == marlin_index.matrices.end()) { err = "Marlin sidecar missing " + t->name; return false; }
            const auto& e = it->second;
            if (e.k != t->ne[0] || e.n != t->ne[1]) { err = "Marlin shape mismatch " + t->name; return false; }
            if (!kp) kp = e.kp;
            join = join && e.kp == kp && e.n == e.np;
            total_n += e.np;
        }
        uint8_t* joined_weights = nullptr;
        uint16_t* joined_scales = nullptr;
        if (join && (!alloc(joined_weights, size_t(kp) * total_n / 2, err, true) ||
                     !alloc(joined_scales, size_t(kp / 128) * total_n, err, true))) return false;
        size_t col = 0;
        for (auto* t : ts) {
            const auto& e = marlin_index.matrices.at(t->name);
            uint8_t* weights = joined_weights;
            uint16_t* scales = joined_scales;
            if (!join && (!alloc(weights, e.weights_bytes, err, true) || !alloc(scales, e.scales_bytes/2, err, true))) return false;
            if (!marlin_index.read(e.weights, e.weights_bytes, host, err)) return false;
            auto a = join ? cudaMemcpy2D(weights + col * 8, total_n * 8, host.data(), size_t(e.np) * 8,
                                         size_t(e.np) * 8, kp / 16, cudaMemcpyHostToDevice)
                          : cudaMemcpy(weights, host.data(), host.size(), cudaMemcpyHostToDevice);
            if (!marlin_index.read(e.scales, e.scales_bytes, host, err)) return false;
            auto b = join ? cudaMemcpy2D(reinterpret_cast<uint8_t*>(scales) + col * 2, total_n * 2, host.data(),
                                         size_t(e.np) * 2, size_t(e.np) * 2, kp / 128, cudaMemcpyHostToDevice)
                          : cudaMemcpy(scales, host.data(), host.size(), cudaMemcpyHostToDevice);
            if (a != cudaSuccess || b != cudaSuccess) { err = "Marlin GPU copy failed"; return false; }
            if (!join) w.marlin.push_back({weights, scales, e.kp, e.np, e.n});
            col += e.np;
        }
        if (join) w.marlin.push_back({joined_weights, joined_scales, kp, int(total_n), int(total_n)});
        w.kind = K_F16;
        return true;
    }

    template<typename T> bool marlin_scratch(T*& ptr, size_t& capacity, size_t count, std::string& err) {
        if (count <= capacity) return true;
        if (ptr) { cudaFree(ptr); bytes -= capacity * sizeof(T); ptr = nullptr; capacity = 0; }
        auto status = cudaMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T));
        if (status != cudaSuccess) { err = std::string("Marlin workspace: ") + cudaGetErrorString(status); return false; }
        capacity = count;
        bytes += count * sizeof(T);
        return true;
    }

    bool gemm_marlin(const DevW& w, const void* input, int rows, float* output, std::string& err,
                     const float* gelu_bias = nullptr, uint16_t* gelu_output = nullptr, bool gelu_erf = false,
                     bool raw_output = false) {
        int offset = 0;
        for (const auto& p : w.marlin) {
            size_t na = p.kp == w.cols ? 0 : size_t(rows)*p.kp;
            size_t nc = size_t(rows)*p.np, nl = size_t(p.np/128)*16;
            // Each completed Marlin slice resets its own lock; the default-stream
            // launches are ordered, so only a new allocation needs zeroing.
            if (nl > marlin_locks_cap) {
                if (!marlin_scratch(marlin_locks, marlin_locks_cap, nl, err)) return false;
                auto status = cudaMemsetAsync(marlin_locks, 0, nl * sizeof(int));
                if (status != cudaSuccess) { err = cudaGetErrorString(status); return false; }
            }
            if ((na && !marlin_scratch(marlin_a, marlin_a_cap, na, err)) || !marlin_scratch(marlin_c, marlin_c_cap, nc, err)) return false;
            const void* a = input;
            if (na) {
                marlin_pad_input<<<blocks_for(na), 256>>>((const uint16_t*)input, marlin_a, rows, w.cols, p.kp);
                a = marlin_a;
            }
            int rc = marlin_cuda(a, p.weights, marlin_c, p.scales, rows, p.np, p.kp, marlin_locks,
                                 128, device, nullptr, 128, 128, marlin_sms, 16, &marlin_configured);
            if (rc) { err = "Marlin GEMM setup or shape error " + std::to_string(rc); return false; }
            if (gelu_output)
                marlin_gelu_output<<<blocks_for(size_t(rows)*p.n), 256>>>(marlin_c, gelu_output, gelu_bias, rows, w.rows, p.np, p.n, offset, gelu_erf);
            else if (!raw_output)
                marlin_crop_output<<<blocks_for(size_t(rows)*p.n), 256>>>(marlin_c, output, rows, w.rows, p.np, p.n, offset);
            auto status = cudaGetLastError();
            if (status != cudaSuccess) { err = std::string("Marlin launch: ") + cudaGetErrorString(status); return false; }
            offset += p.n;
        }
        return true;
    }
