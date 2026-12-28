#pragma once
// Ember Muse-Glimmer-1.5-30B Multi-Shard EXL3 Safetensors Loader (zero external dependencies).
// Places:
//   - 52 dense text layers + final norm + lm_head -> single contiguous 256B-aligned GPU VRAM arena
//   - model.language_model.embed_tokens.weight (2.51 GiB BF16) -> CUDA-mapped pinned host RAM (0 VRAM)
//   - vision_tower / vision_adapter / vision_projection -> skipped (0 VRAM, lazy vision)
// Optional env EMBER_LAYERS_HOST=1 places all 52 layers' trellises in mapped pinned host RAM so a
// 6.0 bpw teacher checkpoint (~20 GiB) can run SCORE on a 16 GB GPU for KL calibration.

#include "../exl3/exl3_format.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ember::glimmer {

struct LoadedTensor {
    void*                ptr    = nullptr;
    uint64_t             bytes  = 0;
    std::string          dtype;
    std::vector<int64_t> shape;
    bool                 on_gpu = false;
};

struct GlimmerExl3Model {
    void*  vram_arena       = nullptr;
    size_t vram_arena_bytes = 0;

    void*  front_arena       = nullptr; // layers [0, front_layers) when they live on a second GPU
    size_t front_arena_bytes = 0;

    void*  host_embd_pinned = nullptr;
    void*  d_embd_mapped    = nullptr; // GPU UVA alias to BF16 embed_tokens [202048, 6656]
    size_t host_embd_bytes  = 0;

    void*  host_layers_pinned = nullptr;
    void*  d_layers_mapped    = nullptr; // Optional host-mapped arena when EMBER_LAYERS_HOST=1
    size_t host_layers_bytes  = 0;

    std::unordered_map<std::string, LoadedTensor> tensors;

    void free_all() {
        if (vram_arena)         { cudaFree(vram_arena);             vram_arena = nullptr; }
        if (front_arena)        { cudaFree(front_arena);            front_arena = nullptr; }
        if (host_embd_pinned)   { cudaFreeHost(host_embd_pinned);   host_embd_pinned = nullptr; d_embd_mapped = nullptr; }
        if (host_layers_pinned) { cudaFreeHost(host_layers_pinned); host_layers_pinned = nullptr; d_layers_mapped = nullptr; }
        tensors.clear();
    }

    const LoadedTensor* get(const std::string& name) const {
        auto it = tensors.find(name);
        return (it != tensors.end()) ? &it->second : nullptr;
    }
};

inline bool is_glimmer_vision_tensor(const std::string& name) {
    return name.rfind("model.vision_", 0) == 0 ||
           name.rfind("vision_", 0) == 0 ||
           name.rfind("model.perception_emb_norm", 0) == 0;
}

// Layers [0, front_layers) go to device front_dev, everything else to the current device. With mlp_share = n, the last n of the
// 39 blocks of 512 MLP channels of every layer go to front_dev instead, as tensors named "...@helper".
inline bool load_glimmer_exl3_model(const std::string& model_dir, GlimmerExl3Model& out, int front_layers = 0, int front_dev = 0, int mlp_share = 0) {
    using namespace ember::exl3;
    auto t0 = std::chrono::steady_clock::now();

    std::vector<std::string> shard_names;
    for (const auto& de : std::filesystem::directory_iterator(model_dir)) {
        if (!de.is_regular_file()) continue;
        const std::string fn = de.path().filename().string();
        if (fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors") {
            if (fn == "model.safetensors" ||
                (fn.rfind("model-", 0) == 0 && fn.find("-of-") != std::string::npos)) {
                shard_names.push_back(fn);
            }
        }
    }
    std::sort(shard_names.begin(), shard_names.end());
    if (shard_names.empty()) {
        std::fprintf(stderr, "[GLIMMER-LOADER] No safetensors shards found in %s\n", model_dir.c_str());
        return false;
    }

    const char* lh_env = std::getenv("EMBER_LAYERS_HOST");
    const bool layers_host = lh_env && lh_env[0] == '1';
    const char* hl_env = std::getenv("EMBER_HOST_LAYERS");
    const int host_first_n = layers_host ? 999 : (hl_env ? std::atoi(hl_env) : 0);
    if (host_first_n > 0) {
        std::fprintf(stderr, "[GLIMMER-LOADER] Host-mapped layer mode: first %d layers' trellises in pinned RAM\n",
                     host_first_n);
    }

    std::vector<SafetensorsFile> shards;
    shards.reserve(shard_names.size());
    for (const auto& sname : shard_names) {
        shards.push_back(parse_safetensors_header(model_dir + "/" + sname));
    }

    auto align256 = [](size_t x) -> size_t { return (x + 255ull) & ~255ull; };

    struct CopyItem {
        int                  shard_idx;
        std::string          name;
        uint64_t             file_off;
        uint64_t             bytes;
        size_t               dst_off;
        int                  dst_kind; // 0=host_embd, 1=vram_arena, 2=host_layers_mapped, 3=front_arena, 4=both, cut in channels
        std::string          dtype;
        std::vector<int64_t> shape;
        size_t               helper_off = 0; // dst_kind 4: `rows` rows, the last mlp_share / 39 of each at helper_off
        size_t               rows = 1;
    };

    // Tensors with a channel dimension: columns of gate / up, rows of down
    auto channel_rows = [&](const std::string& n, const std::vector<int64_t>& shape) -> size_t {
        auto ends = [&](const char* s) { const size_t k = std::strlen(s); return n.size() > k && n.compare(n.size() - k, k, s) == 0; };
        if (mlp_share <= 0 || n.find(".mlp.") == std::string::npos) return 0;
        if (ends("gate_proj.trellis") || ends("up_proj.trellis")) return (size_t)shape[0];
        return ends("gate_proj.svh") || ends("up_proj.svh") || ends("down_proj.trellis") || ends("down_proj.suh") ? 1 : 0;
    };

    std::vector<CopyItem> plan;
    size_t vram_cursor   = 0;
    size_t embd_cursor   = 0;
    size_t hlayer_cursor = 0;
    size_t front_cursor  = 0;
    size_t skipped_vis   = 0;

    for (int si = 0; si < (int)shards.size(); ++si) {
        for (const auto& kv : shards[si].tensors) {
            const auto& e = kv.second;
            const uint64_t sz = e.offset_end - e.offset_begin;
            if (is_glimmer_vision_tensor(e.name)) {
                skipped_vis += sz;
                continue;
            }
            if (e.name == "model.language_model.embed_tokens.weight" ||
                e.name == "model.embed_tokens.weight") {
                plan.push_back({si, e.name, e.file_data_base + e.offset_begin, sz, embd_cursor, 0, e.dtype, e.shape});
                embd_cursor = align256(embd_cursor + sz);
                continue;
            }
            if (host_first_n > 0 && e.name.find(".trellis") != std::string::npos &&
                e.name.rfind("lm_head.", 0) != 0) {
                bool to_host = (host_first_n >= 999);
                if (!to_host) {
                    const size_t lp = e.name.find(".layers.");
                    if (lp != std::string::npos) {
                        const int li = std::atoi(e.name.c_str() + lp + 8);
                        if (li < host_first_n) to_host = true;
                    }
                }
                if (to_host) {
                    plan.push_back({si, e.name, e.file_data_base + e.offset_begin, sz, hlayer_cursor, 2, e.dtype, e.shape});
                    hlayer_cursor = align256(hlayer_cursor + sz);
                    continue;
                }
            }
            const size_t fp = e.name.find(".layers.");
            if (fp != std::string::npos && std::atoi(e.name.c_str() + fp + 8) < front_layers) {
                plan.push_back({si, e.name, e.file_data_base + e.offset_begin, sz, front_cursor, 3, e.dtype, e.shape});
                front_cursor = align256(front_cursor + sz);
                continue;
            }
            if (const size_t rows = channel_rows(e.name, e.shape)) {
                const size_t helper = sz / 39 * mlp_share;
                plan.push_back({si, e.name, e.file_data_base + e.offset_begin, sz, vram_cursor, 4, e.dtype, e.shape, front_cursor, rows});
                vram_cursor  = align256(vram_cursor + sz - helper);
                front_cursor = align256(front_cursor + helper);
                continue;
            }
            plan.push_back({si, e.name, e.file_data_base + e.offset_begin, sz, vram_cursor, 1, e.dtype, e.shape});
            vram_cursor = align256(vram_cursor + sz);
        }
    }

    out.vram_arena_bytes  = vram_cursor;
    out.host_embd_bytes   = embd_cursor;
    out.host_layers_bytes = hlayer_cursor;
    out.front_arena_bytes = front_cursor;

    int main_dev = 0;
    cudaGetDevice(&main_dev);

    cudaError_t err = cudaMalloc(&out.vram_arena, out.vram_arena_bytes);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[GLIMMER-LOADER] cudaMalloc(%.3f GiB) failed: %s\n",
                     out.vram_arena_bytes / (double)(1ULL << 30), cudaGetErrorString(err));
        return false;
    }
    if (out.front_arena_bytes > 0) {
        cudaSetDevice(front_dev);
        err = cudaMalloc(&out.front_arena, out.front_arena_bytes);
        cudaSetDevice(main_dev);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[GLIMMER-LOADER] cudaMalloc(%.3f GiB) on device %d failed: %s\n",
                         out.front_arena_bytes / (double)(1ULL << 30), front_dev, cudaGetErrorString(err));
            out.free_all();
            return false;
        }
    }
    if (out.host_embd_bytes > 0) {
        err = cudaHostAlloc(&out.host_embd_pinned, out.host_embd_bytes, cudaHostAllocMapped);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[GLIMMER-LOADER] cudaHostAlloc(embd %.3f GiB) failed: %s\n",
                         out.host_embd_bytes / (double)(1ULL << 30), cudaGetErrorString(err));
            out.free_all();
            return false;
        }
        cudaHostGetDevicePointer(&out.d_embd_mapped, out.host_embd_pinned, 0);
    }
    if (out.host_layers_bytes > 0) {
        err = cudaHostAlloc(&out.host_layers_pinned, out.host_layers_bytes, cudaHostAllocMapped);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[GLIMMER-LOADER] cudaHostAlloc(layers %.3f GiB) failed: %s\n",
                         out.host_layers_bytes / (double)(1ULL << 30), cudaGetErrorString(err));
            out.free_all();
            return false;
        }
        cudaHostGetDevicePointer(&out.d_layers_mapped, out.host_layers_pinned, 0);
    }

    const size_t kStageBytes = 64ULL * 1024 * 1024;
    void* stage_pinned = nullptr;
    if (cudaHostAlloc(&stage_pinned, kStageBytes, cudaHostAllocDefault) != cudaSuccess) {
        out.free_all();
        return false;
    }

    std::sort(plan.begin(), plan.end(), [](const CopyItem& a, const CopyItem& b) {
        return (a.shard_idx != b.shard_idx) ? (a.shard_idx < b.shard_idx) : (a.file_off < b.file_off);
    });

    std::vector<std::ifstream> files(shards.size());
    for (size_t i = 0; i < shards.size(); ++i) {
        files[i].open(shards[i].path, std::ios::binary);
        if (!files[i]) {
            std::fprintf(stderr, "[GLIMMER-LOADER] Failed to open shard: %s\n", shards[i].path.c_str());
            cudaFreeHost(stage_pinned);
            out.free_all();
            return false;
        }
    }

    size_t total_read = 0;
    for (const auto& item : plan) {
        auto& f = files[item.shard_idx];
        f.seekg(static_cast<std::streamoff>(item.file_off), std::ios::beg);
        if (item.dst_kind == 1 || item.dst_kind == 3) {
            const bool front = item.dst_kind == 3;
            uint8_t* dst_gpu = static_cast<uint8_t*>(front ? out.front_arena : out.vram_arena) + item.dst_off;
            if (front) cudaSetDevice(front_dev);
            uint64_t rem = item.bytes, off = 0;
            while (rem > 0) {
                size_t chunk = (rem > kStageBytes) ? kStageBytes : (size_t)rem;
                f.read(static_cast<char*>(stage_pinned), static_cast<std::streamsize>(chunk));
                cudaMemcpy(dst_gpu + off, stage_pinned, chunk, cudaMemcpyHostToDevice);
                rem -= chunk;
                off += chunk;
            }
            if (front) cudaSetDevice(main_dev);
            out.tensors.emplace(item.name, LoadedTensor{dst_gpu, item.bytes, item.dtype, item.shape, true});
        } else if (item.dst_kind == 4) {
            std::vector<char> host(item.bytes);
            f.read(host.data(), static_cast<std::streamsize>(item.bytes));
            const size_t row = item.bytes / item.rows, helper = row / 39 * mlp_share, own = row - helper;
            uint8_t* d_own = static_cast<uint8_t*>(out.vram_arena) + item.dst_off;
            uint8_t* d_helper = static_cast<uint8_t*>(out.front_arena) + item.helper_off;
            cudaError_t e1 = cudaMemcpy2D(d_own, own, host.data(), row, own, item.rows, cudaMemcpyHostToDevice);
            cudaSetDevice(front_dev);
            cudaError_t e2 = cudaMemcpy2D(d_helper, helper, host.data() + own, row, helper, item.rows, cudaMemcpyHostToDevice);
            cudaSetDevice(main_dev);
            if (e1 != cudaSuccess || e2 != cudaSuccess) {
                std::fprintf(stderr, "[GLIMMER-LOADER] Copying %s failed\n", item.name.c_str());
                cudaFreeHost(stage_pinned);
                out.free_all();
                return false;
            }
            out.tensors.emplace(item.name, LoadedTensor{d_own, own * item.rows, item.dtype, item.shape, true});
            out.tensors.emplace(item.name + "@helper", LoadedTensor{d_helper, helper * item.rows, item.dtype, item.shape, true});
        } else if (item.dst_kind == 2) {
            uint8_t* dst_h = static_cast<uint8_t*>(out.host_layers_pinned) + item.dst_off;
            uint8_t* dst_d = static_cast<uint8_t*>(out.d_layers_mapped) + item.dst_off;
            f.read(reinterpret_cast<char*>(dst_h), static_cast<std::streamsize>(item.bytes));
            out.tensors.emplace(item.name, LoadedTensor{dst_d, item.bytes, item.dtype, item.shape, true});
        } else {
            uint8_t* dst_h = static_cast<uint8_t*>(out.host_embd_pinned) + item.dst_off;
            f.read(reinterpret_cast<char*>(dst_h), static_cast<std::streamsize>(item.bytes));
            out.tensors.emplace(item.name, LoadedTensor{dst_h, item.bytes, item.dtype, item.shape, false});
        }
        total_read += item.bytes;
    }
    cudaFreeHost(stage_pinned);
    if (out.front_arena_bytes > 0) {
        const std::string what = mlp_share > 0 ? std::to_string(mlp_share) + "/39 of every MLP" : "Layers 0.." + std::to_string(front_layers - 1);
        std::fprintf(stderr, "[GLIMMER-LOADER] %s: %.3f GiB VRAM on device %d\n",
                     what.c_str(), out.front_arena_bytes / (double)(1ULL << 30), front_dev);
    }

    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    std::fprintf(stderr,
                 "[GLIMMER-LOADER] Loaded %zu tensors: %.3f GiB VRAM + %.3f GiB pinned RAM (skipped %.2f GiB vision) in %.2f s (%.2f GB/s)\n",
                 out.tensors.size(),
                 out.vram_arena_bytes / (double)(1ULL << 30),
                 (out.host_embd_bytes + out.host_layers_bytes) / (double)(1ULL << 30),
                 skipped_vis / (double)(1ULL << 30),
                 sec,
                 (total_read / 1e9) / (sec + 1e-9));
    return true;
}

} // namespace ember::glimmer
