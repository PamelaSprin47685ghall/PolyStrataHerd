// Exercise the shared attention bodies with small deterministic CPU oracles.
#define main herd_full_overhaul_main
#include "turbo3_overhaul_test.cpp"
#undef main
#include "turbo4_reference.hpp"

namespace {
using herd::turbo3::KvCodec;
void check_selected(KvCodec codec, int heads = 4, int kv = 2, int rows = 4, int keys = 75, int cap = 37,
                    const int32_t* custom_counts = nullptr, size_t custom_work = 0) {
    const int width = kv*kDim;
    constexpr float scale = .067f;
    const bool saw = codec == KvCodec::kSaw4K4V;
    const bool t4 = codec == KvCodec::kTurbo4K3V;
    Layer layer;
    build_layer(layer, keys, heads, kv, 37);
    std::vector<uint8_t> turbo4(keys * width / 128 * 66);
    if (t4) {
        std::vector<float> raw(layer.k_dec.begin(), layer.k_dec.end());
        for (size_t g = 0; g < raw.size()/128; ++g) {
            float decoded[128];
            turbo4_reference::encode4(raw.data()+g*128, turbo4.data()+g*66);
            turbo4_reference::decode4(turbo4.data()+g*66, decoded);
            std::copy_n(decoded, 128, layer.k_dec.data()+g*128);
        }
    }
    // Build valid, distinct signed SAW nibbles on the CPU and independently
    // inverse-transform both planes. No GPU operation supplies oracle values.
    std::vector<uint8_t> sk(keys*width/2), sv(sk.size());
    std::vector<uint16_t> sks(keys*width/128), svs(sks.size());
    auto init_saw = [](auto& codes, auto& scales, auto& decoded, unsigned seed) {
        std::mt19937 rng(seed);
        for (size_t g = 0; g < scales.size(); ++g) {
            const float s = .08f + float((g+seed)%11)*.03f;
            scales[g] = turbo3_reference::to_half(s);
            double x[128];
            for (int d = 0; d < 128; d += 2) {
                const int lo = int(rng()%15)-7, hi = int(rng()%15)-7;
                codes[g*64+d/2] = uint8_t((lo&15) | ((hi&15)<<4));
                x[d] = lo * double(turbo3_reference::from_half(scales[g]));
                x[d+1] = hi * double(turbo3_reference::from_half(scales[g]));
            }
            wht_inverse_double(x);
            std::copy_n(x, 128, decoded.data()+g*128);
        }
    };
    if (saw) {
        init_saw(sk, sks, layer.k_dec, 17);
        init_saw(sv, svs, layer.v_dec, 81);
    }
    std::vector<int32_t> ids(rows * cap, -999);
    const int32_t default_counts[]{11, 37, 29, 1};
    const int32_t* counts = custom_counts ? custom_counts : default_counts;
    std::vector<float> query(rows*heads*kDim);
    std::mt19937 rng(44);
    std::normal_distribution<float> normal;
    for (float& x : query) x = normal(rng);
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < counts[r]; ++j)
            ids[r*cap+j] = (r*19+j*7+5)%keys;
    std::vector<double> expected(query.size());
    for (int r = 0; r < rows; ++r) for (int h = 0; h < heads; ++h) {
        const int hg = h/(heads/kv);
        const size_t q = size_t(r*heads+h)*kDim;
        std::vector<double> score(size_t(cap), 0.0);
        for (int j = 0; j < counts[r]; ++j) {
            const size_t k = size_t(ids[r*cap+j]*kv+hg)*kDim;
            score[j] = 0;
            for (int d = 0; d < kDim; ++d) score[j] += query[q+d]*layer.k_dec[k+d];
            score[j] *= scale;
        }
        if (counts[r] > 0) {
            const double maximum = *std::max_element(score.begin(), score.begin() + counts[r]);
            double denominator = 0;
            for (int j = 0; j < counts[r]; ++j) {
                score[j] = std::exp(score[j]-maximum);
                denominator += score[j];
            }
            for (int j = 0; j < counts[r]; ++j) {
                const size_t v = size_t(ids[r*cap+j]*kv+hg)*kDim;
                for (int d = 0; d < kDim; ++d) expected[q+d] += score[j]*layer.v_dec[v+d]/denominator;
            }
        }
    }
    const auto* kc = saw ? sk.data() : t4 ? turbo4.data() : reinterpret_cast<uint8_t*>(layer.k_codes.data());
    const size_t kb = saw ? sk.size() : t4 ? turbo4.size() : layer.k_codes.size();
    const auto& ks = saw ? sks : layer.k_scales;
    const auto& vc = saw ? sv : layer.v_blocks;
    Device<int8_t> dk(kb);
    Device<uint8_t> dv(vc.size());
    Device<uint16_t> dks(ks.size()), dvs(svs.size());
    Device<int32_t> did(ids.size()), dn(rows);
    Device<float> dq(query.size()), dout(query.size()+2*kGuard);
    // More than one split but only one query per dispatch: covers the selected
    // row offset, empty splits, and occupied split merges independently.
    const size_t work = custom_work ? custom_work : heads*herd::turbo3::split_record_floats(cap);
    Device<float> score(work);
    upload(dq.p, query.data(), query.size()*sizeof(float));
    upload(dk.p, kc, kb);
    upload(dks.p, ks.data(), ks.size()*sizeof(uint16_t));
    upload(dv.p, vc.data(), vc.size());
    upload(dvs.p, svs.data(), svs.size()*sizeof(uint16_t));
    upload(did.p, ids.data(), ids.size()*sizeof(int32_t));
    upload(dn.p, counts, size_t(rows) * sizeof(int32_t));
    fill(dout, query.size()+2*kGuard, kGuardValue);
    if (saw) herd::saw4::rotate_query_h128(dq.p, heads*kDim, rows, nullptr);
    if (t4) herd::turbo4::rotate_query(dq.p, heads*kDim, rows, nullptr);
    herd::turbo3::attend_selected_turbo3(dq.p, dk.p, t4 ? nullptr : dks.p, dv.p, saw ? dvs.p : nullptr,
        codec, did.p, dn.p, cap, dout.p+kGuard, heads, kv, rows, scale, score.p, work, nullptr);
    std::vector<float> result(query.size()+2*kGuard);
    download(result.data(), dout.p, result.size()*sizeof(float));
    check_guards("QSA selected attention", result, query.size());
    compare_output("QSA selected attention", expected,
        std::vector<float>(result.begin()+kGuard, result.end()-kGuard),
        (saw || cap > 64) ? kTolerance : 2e-5);
}
} // namespace

int main() {
    std::puts("prefill saw"); std::fflush(stdout);
    check_prefill_saw(32, 0, false, 0);
    std::puts("split saw"); std::fflush(stdout);
    check_split_k_saw(64);
    std::puts("seq saw"); std::fflush(stdout);
    check_seqs_saw(2, {17, 33}, {2, 1});
    std::puts("qwen4 saw seqs cct"); std::fflush(stdout);
    check_qwen4_saw_seqs_cct();
    std::puts("prefill turbo"); std::fflush(stdout);
    check_prefill(32, 0, false, 0, false);
    check_split_k(23, false);
    check_seqs(2, {17, 33}, {1, 1});
    const int32_t q4_counts[]{0, 1, 63, 64, 129, 257};
    for (auto codec : {KvCodec::kTurbo3V, KvCodec::kTurbo4K3V, KvCodec::kSaw4K4V}) {
        check_selected(codec);
        // Qwen4 8:1 GQA (heads=16, kv=2) + multi-split QSA + tight chunked scratch + 0/boundary counts.
        check_selected(codec, 16, 2, 6, 311, 257, q4_counts, size_t(16) * herd::turbo3::split_record_floats(257));
    }
    std::puts("CUDA attention oracle: PASS (three selected QSA codecs + Qwen4 8:1 CCT)");
}
