// Archived stripped inline optimization variants from auxiliary features:
//   - features/batch-copy-draft/src/seams.cpp (4 switches)
//   - features/inkling-expert-handoff/src/projection.cpp (1 switch)
//
// Extracted verbatim from base commit d0daea4. Not compiled or included by production builds.

// === HERD_BATCH_COPY_NOCOPY (STRIP_LOSER_OFF, features/batch-copy-draft/src/seams.cpp:95-96,665-667) ===
#if 0
// open_engine() L95-96:
    const char* nocopy = std::getenv("HERD_BATCH_COPY_NOCOPY");
    const bool disabled = nocopy && std::strcmp(nocopy, "1") == 0;
    // gated L111: if (!disabled && !rocm_sym_tp2 && ...)

// serve() L665-667:
    const char* nocopy = std::getenv("HERD_BATCH_COPY_NOCOPY");
    const int width = nocopy && std::strcmp(nocopy, "1") == 0 ? 0 :
        herd::batch_copy::width(configured.lookup, e->max_window());
#endif

// === HERD_PREFILL_OVER_DECODE (MAKE_UNCONDITIONAL_ON, features/batch-copy-draft/src/seams.cpp:156-164,243-271,377-388,402,504-508) ===
#if 0
bool prefill_over_decode_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("HERD_PREFILL_OVER_DECODE");
        if (!v || !*v) return true; // default ON
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 &&
               std::strcmp(v, "false") != 0 && std::strcmp(v, "none") != 0;
    }();
    return enabled;
}

// PrefillGuard L244-247:
    const bool active;
    int paused_slots = 0;
    PrefillGuard() : active(prefill_over_decode_enabled()) {
        if (!active) return;

// generate() L377:
        return run(prefill_over_decode_enabled() ? nullptr : between);

// generate() L382-387:
        if (prefill_over_decode_enabled()) {
            // Prefill over decode: do not pass between to original_generate,
            // so prefill runs at full engine capacity without interleaved decode steps.
            return run(nullptr);
        }
        return run(between);

// generate() L402:
        auto result = run(prefill_over_decode_enabled() ? nullptr : between);

// generate() L504-508:
        if (prefill_over_decode_enabled()) {
            // Prefill over decode: do not invoke (*between)(at), preventing decode step interleaving
            return true;
        }
        return (*between)(at);
#endif

// === HERD_MUSA_DF2_DUAL (STRIP_LOSER_OFF, features/batch-copy-draft/src/seams.cpp:524-539,549-557) ===
#if 0
// Wave DF2-DUAL C2: fail-closed opt-in HERD_MUSA_DF2_DUAL (default OFF; invalid values
// abort). Parsing is duplicated in grouped-moe seams.cpp (TU boundary, no shared
// header in scope); the run-time loop is musa_sym_pp_bgen_df2_tiktok there.
bool musa_df2_dual_enabled() noexcept {
    static const bool on = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DF2_DUAL");
        if (!v || !*v || (v[0] == '0' && v[1] == '\0')) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        std::fprintf(stderr,
                     "[herd-batch-copy] FATAL: invalid HERD_MUSA_DF2_DUAL='%s' "
                     "(expected unset, '', '0', or '1'); refusing to guess\n",
                     v);
        std::abort();
    }();
    return on;
}

// musa_dual_batch_mtp_enabled() L549-557:
    // Wave DF2-DUAL: with HERD_MUSA_DF2_DUAL=1 a DF2 block_guess_ e1 (draft_==false)
    // passes this gate; default OFF keeps the legacy shape bit-identical.
    const bool df2_dual = musa_df2_dual_enabled();
    if (df2_dual && e1->block_guess_ && !e0->block_guess_) {
        // DF2 dual beat loop is dispatched separately by grouped-moe; MTP
        // guesses must stay off for the DF2 shape so a declined DF2 gate falls
        // back to the generic no-draft path instead of the MTP TikTok path.
        return false;
    }
#endif

// === HERD_MUSA_BATCH_MTP (MAKE_UNCONDITIONAL_ON, features/batch-copy-draft/src/seams.cpp:542-546) ===
#if 0
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_BATCH_MTP");
        return !(v && v[0] == '0');
    }();
    if (!on || !e0 || !e0->opt_.batch_mtp || !e0->split_ || !e0->next_ || e0->device_ != 0) return false;
#endif

// === STRATA_INK_FAST_CTRL (STRIP_LOSER_OFF, features/inkling-expert-handoff/src/projection.cpp:79-84) ===
#if 0
    static const bool stock_fast = [] {
        const char* setting = std::getenv("STRATA_INK_FAST_CTRL");
        return setting && std::strcmp(setting, "1") == 0;
    }();
    if (rows != 1 || e->n_embd_ != 2304 || e->rank_ >= 128 || stock_fast || !dynamic_scalar(*e))
        return original_ctrl(e, cur, msg, c, out, rows);
#endif
