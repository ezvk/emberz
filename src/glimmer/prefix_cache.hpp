#pragma once
// Host-RAM snapshots of the KV state, to restart a prompt from what it shares with earlier ones.
// Host-only code: which snapshot to restore, which one to replace.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ember::glimmer {

// Like std::vector<uint8_t>, without clearing hundreds of MB that a copy overwrites anyway
struct HostBlock {
    std::unique_ptr<uint8_t[]> p;
    size_t size = 0, cap = 0;
    void resize(size_t n) {
        if (n > cap) { p.reset(); cap = n + n / 8; p = std::make_unique_for_overwrite<uint8_t[]>(cap); }
        size = n;
    }
    uint8_t* data() const { return p.get(); }
};

// Global K/V of some consecutive positions. Never changed once saved: snapshots that grew out of each other share it.
using KvPage = std::shared_ptr<uint8_t[]>;

struct PrefixSnapshot {
    std::vector<int32_t>     tokens;
    std::vector<std::string> img_hashes;
    int                      pos = 0;
    int64_t                  used = 0;       // last request that started with these tokens
    HostBlock                swa_k, swa_v;
    std::vector<KvPage>      full;           // see GlimmerHybridKv::copy_page
    std::vector<uint8_t>     df_kv;          // empty = the drafter starts over
    int                      df_min_pos = 0;
};

struct PrefixCache {
    static constexpr size_t kSlots  = 8;
    static constexpr size_t kRewind = 16;    // the K/V rings still hold the window this many tokens before their last one

    std::vector<PrefixSnapshot> slots;
    int64_t now = 0;

    static size_t common(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        const size_t n = std::min(a.size(), b.size());
        return std::mismatch(a.begin(), a.begin() + n, b.begin()).first - a.begin();
    }

    // Tokens of `s` that `prompt` can start from (0 = none). Two are left to run: their logits and taps are needed.
    static size_t usable(const PrefixSnapshot& s, const std::vector<int32_t>& prompt, int32_t image_tok) {
        if (s.pos <= 0 || prompt.size() < 3) return 0;
        const size_t n = std::min(common(s.tokens, prompt), prompt.size() - 2);
        if (n + kRewind < s.tokens.size()) return 0;
        return std::find(s.tokens.begin() + n, s.tokens.end(), image_tok) == s.tokens.end() ? n : 0;
    }

    void begin_request(const std::vector<int32_t>& prompt) {
        ++now;
        for (auto& s : slots) if (common(s.tokens, prompt) == s.tokens.size()) s.used = now;
    }

    // Slot for a snapshot of `tokens`: the same one, a new one, or the one that saves the fewest tokens over the next
    // shorter snapshot, less so the longer it has not been used
    PrefixSnapshot& slot_for(const std::vector<int32_t>& tokens) {
        for (auto& s : slots) if (s.tokens == tokens) return s;
        if (slots.size() < kSlots) return slots.emplace_back();
        PrefixSnapshot* worst = nullptr;
        double          low   = 0.0;
        for (auto& s : slots) {
            size_t below = 0;
            for (const auto& o : slots)
                if (o.tokens.size() < s.tokens.size() && o.tokens.size() > below && common(o.tokens, s.tokens) == o.tokens.size()) below = o.tokens.size();
            const double worth = (double)(s.tokens.size() - below) / (double)(now - s.used + 1);
            if (!worst || worth < low) { worst = &s; low = worth; }
        }
        return *worst;
    }
};

} // namespace ember::glimmer
