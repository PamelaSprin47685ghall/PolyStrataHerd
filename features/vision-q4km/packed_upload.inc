    // Included in VitGpuImpl. Reuse its stream, allocation accounting and
    // FP16 workspace across matrices. Projector weights remain packed.

    bool upload_packed(DevW& w, const Gguf& gg, const std::vector<const GgufTensorInfo*>& ts, std::string& err) {
        size_t bytes = 0;
        for (const auto* t : ts) {
            if (!t->nbytes || w.cols % vision_q4km::block_values) {
                err = "invalid K-quant matrix " + t->name;
                return false;
            }
            w.packed.push_back({t->type, (int) t->ne[1], bytes});
            bytes += t->nbytes;
        }
        q8_scratch_elems = std::max(q8_scratch_elems, size_t(w.cols) * w.rows);
        uint8_t* dev = nullptr;
        if (!alloc(dev, bytes, err, true)) return false;
        w.p = dev;
        std::vector<uint8_t> raw;
        for (size_t i = 0; i < ts.size(); ++i) {
            raw.resize(ts[i]->nbytes);
            if (!gg.read_raw(*ts[i], raw.data(), err)) return false;
            const auto e = cudaMemcpy(dev + w.packed[i].offset, raw.data(), raw.size(), cudaMemcpyHostToDevice);
            if (e != cudaSuccess) { err = std::string("K-quant GPU copy failed: ") + cudaGetErrorString(e); return false; }
        }
        w.kind = K_F16;
        return true;
    }

    bool gemm_packed(const DevW& w, const void* a, int tokens, float* y, std::string& err) {
        const float alpha = 1, beta = 0;

        int out = 0;
        for (const auto& part : w.packed) {
            const auto* src = static_cast<const uint8_t*>(w.p) + part.offset;
            const size_t count = size_t(part.rows) * w.cols;
            auto* weights = d_q8_f16 + size_t(out) * w.cols;
            if (part.type == vision_q4km::q4k)
                k_dequant_packed<vision_q4km::q4k><<<blocks_for(count), 256>>>(src, weights, count);
            else
                k_dequant_packed<vision_q4km::q6k><<<blocks_for(count), 256>>>(src, weights, count);
            const auto e = cudaGetLastError();
            if (e != cudaSuccess) { err = std::string("K-quant GPU unpack failed: ") + cudaGetErrorString(e); return false; }
            out += part.rows;
        }
        const auto s = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, tokens, w.cols, &alpha,
                                   d_q8_f16, CUDA_R_16F, w.cols, a, CUDA_R_16F, w.cols, &beta,
                                   y, CUDA_R_32F, w.rows, VIT_COMPUTE_32F, VIT_GEMM_DEFAULT);
        if (s != CUBLAS_STATUS_SUCCESS) {
            err = "K-quant GPU GEMM failed (status " + std::to_string((int) s) + ")";
            return false;
        }
        if (round_out) {
            const size_t count = size_t(tokens) * w.rows;
            k_round<<<blocks_for(count), 256>>>(y, count, (int) w.kind);
        }
        return true;
    }
