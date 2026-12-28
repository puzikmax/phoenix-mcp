/* Phase 3.4 step 3b: NPU weight registry implementation. See npu_weight_registry.h */

#include "npu_weight_registry.h"
#include "runtime/gguf_reader.h"
#include "runtime/prepack.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct registry_entry_impl {
    npu_weight_entry_t e;          /* public view (name/K/N/E/quant_src/scales/weights) */
    std::vector<int8_t> w_buf;     /* owns e.weights storage */
    std::vector<float>  s_buf;     /* owns e.scales storage */
    std::vector<size_t> alias_idxs;/* v2 only: indices into reg->alias_views (one per expert) */
    std::string bin_path;          /* streaming load: .bin source path */
    std::string scale_path;        /* streaming load: .scale source path */
    bool data_pending = false;     /* streaming load: payload read on first upload */
    int pair_idx = -1;             /* P1.1 paired gate/up partner entry index */
    bool pair_is_gate = false;     /* true if this entry owns the gate half of the pair */
    bool owns_weight_bo = true;    /* false for the up entry sharing the pair BO */
    bool gguf_source = false;      /* on-the-fly prepack source (no prepack dir) */
    uint64_t gguf_data_off = 0;    /* absolute GGUF file offset of tensor data */
    uint32_t gguf_quant_type = 0;  /* source ggml type id (Q4_K/Q6_K/...) */
};

} // namespace

/* Must match the opaque typedef in npu_weight_registry.h: defined at global
 * scope (NOT inside an anonymous namespace), otherwise the header's
 * `typedef struct npu_weight_registry ...` would name a different, incomplete
 * type and every reg->... access fails to compile. */
struct npu_weight_registry {
    std::vector<registry_entry_impl> entries;                       /* load order (real entries) */
    std::unordered_map<std::string, size_t> by_name;               /* base name -> entry idx */
    /* v2 per-expert alias views "<base>_e<id>". deque: push_back never
     * invalidates references to existing elements, so pointers handed out by
     * find() stay valid for the registry's lifetime. Views point into their
     * owning entry's w_buf/s_buf (heap, stable) and share its weight_bo. */
    std::deque<npu_weight_entry_t> alias_views;
    std::unordered_map<std::string, size_t> alias_by_name;         /* "<base>_e<id>" -> alias idx */
    mutable std::mutex mu;                                          /* guards find() vs destroy */
    bool free_after_upload = false; /* streaming release: see set_free_after_upload() */
    bool streaming_load = false;    /* payload files are read lazily at upload time */
    std::string gguf_path;          /* non-empty: on-the-fly GGUF prepack source */
};

namespace {

void set_err(char *err, size_t errsz, const std::string &msg) {
    if (err && errsz > 0) {
        std::snprintf(err, errsz, "%s", msg.c_str());
    }
}

/* Read the whole file; false on I/O error. */
bool read_whole_file(const std::filesystem::path &p, std::string &out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    out.clear();
    char buf[65536];
    while (f.read(buf, sizeof(buf)).gcount() > 0) {
        out.append(buf, static_cast<size_t>(f.gcount()));
    }
    return !f.bad();
}

/* Read .bin + .scale for `ent` into its host buffers and bind the entry plus
 * its per-expert alias views. Used by eager load and by streaming upload. */
bool load_entry_payload(npu_weight_registry_t *reg, registry_entry_impl &ent,
                        std::string &errmsg) {
    const size_t experts = ent.e.E > 0 ? (size_t)ent.e.E : 1u;
    const size_t mat_bytes = ent.e.int4
        ? (size_t)(ent.e.N / 2) * (size_t)ent.e.K
        : (size_t)ent.e.K * (size_t)ent.e.N;
    const size_t w_bytes = mat_bytes * experts;
    const size_t s_count = (size_t)ent.e.N * experts;

    if (ent.gguf_source) {
        /* On-the-fly mode: produce this tensor's prepacked payload directly
         * from the original GGUF into w_buf/s_buf (no prepack dir on disk).
         * Peak host RAM is one tensor's payload; upload frees it right after
         * the BO memcpy when free_after_upload is enabled. */
        ent.w_buf.resize(w_bytes);
        ent.s_buf.resize(s_count);
        char perr[512] = {0};
        if (npu_prepack_matrix_to_memory(reg->gguf_path.c_str(), ent.gguf_data_off,
                                         (uint64_t)ent.e.K, (uint64_t)ent.e.N,
                                         (uint64_t)experts, ent.gguf_quant_type,
                                         ent.e.int4, ent.w_buf.data(), w_bytes,
                                         ent.s_buf.data(), s_count,
                                         perr, sizeof(perr)) != 0) {
            std::vector<int8_t>{}.swap(ent.w_buf);
            std::vector<float>{}.swap(ent.s_buf);
            errmsg = "weight_registry_load: on-the-fly prepack failed for " +
                     std::string(ent.e.name) + ": " +
                     (perr[0] ? perr : "unknown error");
            return false;
        }
        ent.e.weights = ent.w_buf.data();
        ent.e.scales = ent.s_buf.data();
        for (size_t id = 0; id < ent.alias_idxs.size(); id++) {
            npu_weight_entry_t &v = reg->alias_views[ent.alias_idxs[id]];
            v.weights = ent.e.weights + id * mat_bytes;
            v.scales = ent.e.scales + id * (size_t)ent.e.N;
        }
        ent.data_pending = false;
        ent.e.pending_load = 0;
        return true;
    }

    std::string bin_text;
    if (!read_whole_file(ent.bin_path, bin_text)) {
        errmsg = "weight_registry_load: cannot read " + ent.bin_path;
        return false;
    }
    if (bin_text.size() != w_bytes) {
        char m[320];
        std::snprintf(m, sizeof(m),
                      "weight_registry_load: %s size %zu != %s*E=%zu",
                      ent.bin_path.c_str(), bin_text.size(),
                      ent.e.int4 ? "(K*N/2)" : "K*N", w_bytes);
        errmsg = m;
        return false;
    }
    std::string scale_text;
    if (!read_whole_file(ent.scale_path, scale_text)) {
        errmsg = "weight_registry_load: cannot read " + ent.scale_path;
        return false;
    }
    if (scale_text.size() != s_count * sizeof(float)) {
        char m[320];
        std::snprintf(m, sizeof(m),
                      "weight_registry_load: %s size %zu != N*E*4=%zu",
                      ent.scale_path.c_str(), scale_text.size(), s_count * sizeof(float));
        errmsg = m;
        return false;
    }

    ent.w_buf.resize(w_bytes);
    std::memcpy(ent.w_buf.data(), bin_text.data(), w_bytes);
    ent.e.weights = ent.w_buf.data();
    ent.s_buf.resize(s_count);
    std::memcpy(ent.s_buf.data(), scale_text.data(), s_count * sizeof(float));
    ent.e.scales = ent.s_buf.data();
    for (size_t id = 0; id < ent.alias_idxs.size(); id++) {
        npu_weight_entry_t &v = reg->alias_views[ent.alias_idxs[id]];
        v.weights = ent.e.weights + id * mat_bytes;
        v.scales = ent.e.scales + id * (size_t)ent.e.N;
    }
    ent.data_pending = false;
    ent.e.pending_load = 0;
    return true;
}

/* True when `base` is "blk.<layer>.<rest>" with a numeric <layer>; the layer
 * index is written to *layer. Used for natural-order load sorting. */
bool parse_blk_layer(const std::string &base, long *layer) {
    if (base.size() <= 4 || base.compare(0, 4, "blk.") != 0) return false;
    char *end = nullptr;
    const long v = std::strtol(base.c_str() + 4, &end, 10);
    if (end == base.c_str() + 4 || (*end != '.' && *end != '\0')) return false;
    *layer = v;
    return true;
}

/* Natural-order load key: non-blk tensors first (few and small), then blk.* in
 * numeric layer order, lexicographic within the same group. A budgeted upload
 * therefore covers a contiguous prefix of real model layers instead of the
 * lexicographic one (where blk.10 would sort before blk.2). */
bool natural_name_less(const std::string &sa, const std::string &sb) {
    long la = 0, lb = 0;
    const bool ba = parse_blk_layer(sa, &la);
    const bool bb = parse_blk_layer(sb, &lb);
    if (ba != bb) return !ba;           // non-blk first
    if (ba && la != lb) return la < lb; // numeric layer order
    return sa < sb;
}

bool natural_load_less(const std::filesystem::path &a, const std::filesystem::path &b) {
    return natural_name_less(a.stem().string(), b.stem().string());
}

/* Source quant types supported by prepack.c (PP_TYPE_* ids). */
bool gguf_prepack_supported_type(uint32_t type) {
    switch (type) {
        case 12u: /* Q4_K */
        case 14u: /* Q6_K */
        case 18u: /* IQ3_XXS */
        case 21u: /* IQ3_S */
        case 23u: /* IQ4_XS */
            return true;
        default:
            return false;
    }
}

/* Parse "key=value" lines. Returns false when a line is malformed or K/N are
 * missing/invalid; unknown keys (tile_m/tile_n/...) are accepted and ignored.
 * v2 detection (appendix A): E= gives the expert count, v= the layout version;
 * both default to "absent" (v1: E=0, version=1). */
bool parse_meta(const std::string &text, long long *K, long long *N,
                long long *E, int *version, std::string &quant_src,
                int *int4) {
    *K = 0; *N = 0; *E = 0; quant_src.clear();
    if (version) *version = 1;
    if (int4) *int4 = 0;
    bool have_k = false, have_n = false;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t eol = text.find_first_of("\r\n", pos);
        std::string line = text.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
        pos = (eol == std::string::npos) ? text.size() : eol + 1;

        /* trim trailing whitespace/CR */
        while (!line.empty() && (line.back() == ' ' || line.back() == '\t' || line.back() == '\r')) line.pop_back();
        if (line.empty()) continue;

        size_t eq = line.find('=');
        if (eq == std::string::npos) return false;
        const std::string key = line.substr(0, eq);
        const std::string val = line.substr(eq + 1);
        /* trim leading whitespace of value */
        size_t vs = val.find_first_not_of(" \t");
        const std::string v = (vs == std::string::npos) ? "" : val.substr(vs);

        if (key == "K") {
            *K = std::atoll(v.c_str()); have_k = true;
        } else if (key == "N") {
            *N = std::atoll(v.c_str()); have_n = true;
        } else if (key == "E") {
            *E = std::atoll(v.c_str());
        } else if (key == "v" && version) {
            *version = (int)std::atoll(v.c_str());
        } else if (key == "pack") {
            if (v == "u4n") {
                if (int4) *int4 = 1;
            } else if (v.empty() || v == "i8" || v == "int8") {
                if (int4) *int4 = 0;
            } else {
                return false; /* unknown packing: refuse to guess byte layout */
            }
        } else if (key == "quant_src") {
            quant_src = v;
        }
        /* tile_m / tile_n: informational for the NPU tiling, not needed here */
    }
    return have_k && have_n && *K > 0 && *N > 0;
}

} // namespace

/* Shared implementation of npu_weight_registry_load() and
 * npu_weight_registry_load_budgeted(). max_int8_bytes == 0 loads every entry
 * (unlimited); otherwise at most that many int8 bytes are read from .bin files
 * and the remaining entries stay metadata-only (prefix semantics, see header). */
static int load_impl(const char *dir, size_t max_int8_bytes,
                     bool streaming,
                     npu_weight_registry_t **out_reg,
                     size_t *out_loaded_entries, uint64_t *out_loaded_bytes,
                     size_t *out_skipped_entries, uint64_t *out_skipped_bytes,
                     char *err, size_t errsz) {
    if (out_reg) *out_reg = nullptr;
    if (!dir || !out_reg) {
        set_err(err, errsz, "weight_registry_load: dir and out_reg are required");
        return -1;
    }

    std::filesystem::path dirp(dir);
    std::error_code ec;
    if (!std::filesystem::is_directory(dirp, ec)) {
        set_err(err, errsz, "weight_registry_load: not a directory: " + dirp.string());
        return -1;
    }

    /* Collect *.meta files first so error messages are deterministic. */
    std::vector<std::filesystem::path> meta_files;
    for (const auto &de : std::filesystem::directory_iterator(dirp, ec)) {
        if (!de.is_regular_file()) continue;
        if (de.path().extension() == ".meta") meta_files.push_back(de.path());
    }
    if (ec) {
        set_err(err, errsz, "weight_registry_load: cannot scan directory: " + dirp.string());
        return -1;
    }
    /* Natural order (non-blk first, then blk.<layer> numerically) so a budgeted
     * load covers a contiguous prefix of real model layers. */
    std::sort(meta_files.begin(), meta_files.end(), natural_load_less);

    if (meta_files.empty()) {
        set_err(err, errsz, "weight_registry_load: no .meta files in " + dirp.string());
        return -1;
    }

    size_t n_loaded = 0, n_skipped = 0;
    uint64_t loaded_bytes = 0, skipped_bytes = 0;
    bool budget_stopped = false; /* sticky: set once an entry exceeds the budget */

    auto reg = new npu_weight_registry();
    reg->streaming_load = streaming;
    reg->entries.reserve(meta_files.size());

    for (const auto &mp : meta_files) {
        const std::string base = mp.stem().string(); /* name without extension */
        if (base.empty()) {
            delete reg;
            set_err(err, errsz, "weight_registry_load: empty tensor name in " + mp.string());
            return -1;
        }
        if (base.size() >= NPU_WEIGHT_MAX_NAME) {
            delete reg;
            char m[320];
            std::snprintf(m, sizeof(m),
                          "weight_registry_load: tensor name too long (%zu > %d): %s",
                          base.size(), NPU_WEIGHT_MAX_NAME - 1, base.c_str());
            set_err(err, errsz, m);
            return -1;
        }
        if (reg->by_name.count(base) || reg->alias_by_name.count(base)) {
            delete reg;
            set_err(err, errsz, "weight_registry_load: duplicate tensor name: " + base);
            return -1;
        }

        std::string meta_text;
        if (!read_whole_file(mp, meta_text)) {
            delete reg;
            set_err(err, errsz, "weight_registry_load: cannot read " + mp.string());
            return -1;
        }

        registry_entry_impl ent;
        long long K = 0, N = 0, E_ll = 0;
        int version = 1;
        int int4 = 0;
        std::string quant_src;
        if (!parse_meta(meta_text, &K, &N, &E_ll, &version, quant_src, &int4)) {
            delete reg;
            set_err(err, errsz, "weight_registry_load: malformed .meta (need K= and N= > 0): " + mp.string());
            return -1;
        }
        if (K > INT32_MAX || N > INT32_MAX) {
            delete reg;
            set_err(err, errsz, "weight_registry_load: K/N exceed int32 in " + mp.string());
            return -1;
        }
        if (int4 && (N % 2) != 0) {
            delete reg;
            set_err(err, errsz, "weight_registry_load: pack=u4n needs even N: " + mp.string());
            return -1;
        }

        /* v2 detection (appendix A.1): E= and/or v=2 mark a prepacked expert
         * block. Be lenient about which of the two is present, strict about
         * consistency: E must be >= 1 for v2. */
        const bool is_v2 = (version == 2) || (E_ll > 0);
        if (is_v2 && E_ll < 1) {
            delete reg;
            set_err(err, errsz, "weight_registry_load: v=2 meta without E= >= 1: " + mp.string());
            return -1;
        }
        const size_t experts = is_v2 ? (size_t)E_ll : 1;

        /* Physical .bin bytes: K*N*E for int8, E*(N/2)*K for packed uint4. */
        const size_t mat_bytes = int4 ? (size_t)(N / 2) * (size_t)K
                                      : (size_t)K * (size_t)N;
        const size_t w_bytes = mat_bytes * experts;

        /* Budget accounting (prefix semantics): the first entry that would
         * exceed max_int8_bytes ends weight loading - it and every later entry
         * stay metadata-only and their .bin/.scale files are never read.
         * loaded_bytes accumulates in both modes so the stats out params are
         * meaningful for unlimited loads too (max_int8_bytes == 0). */
        bool skip_weights = budget_stopped;
        if (!skip_weights && max_int8_bytes > 0 &&
            loaded_bytes + w_bytes > max_int8_bytes) {
            skip_weights = true;
            budget_stopped = true;
        }
        if (!skip_weights) loaded_bytes += w_bytes;

        if (skip_weights) {
            /* Metadata-only entry: no host copies, no alias views. find() on
             * "<base>_e<id>" misses and weight_bo stays NULL forever, so
             * supports_op() leaves these tensors on the CPU. */
            std::snprintf(ent.e.name, sizeof(ent.e.name), "%s", base.c_str());
            ent.e.K = (int)K;
            ent.e.N = (int)N;
            ent.e.E = is_v2 ? (int)E_ll : 0;
            std::snprintf(ent.e.quant_src, sizeof(ent.e.quant_src), "%s", quant_src.c_str());
            ent.e.weight_bo = nullptr;
            ent.e.weights = nullptr;
            ent.e.scales = nullptr;
            ent.e.int4 = int4;
            ent.e.expert_stride = 0;
            ent.e.weight_offset = 0;
            ent.e.pending_load = 0;
            n_skipped++;
            skipped_bytes += w_bytes;
            reg->by_name[base] = reg->entries.size();
            reg->entries.push_back(std::move(ent));
            continue;
        }

        /* .bin: exactly K*N*E int8 bytes (E=1 for v1 / 2D tensors); .scale:
         * exactly N*E fp32 values. Streaming mode only validates their sizes
         * up front and reads the payload when the entry is uploaded. */
        const size_t s_count = (size_t)N * experts;
        const auto bin_path = mp.parent_path() / (base + ".bin");
        const auto scale_path = mp.parent_path() / (base + ".scale");
        ent.bin_path = bin_path.string();
        ent.scale_path = scale_path.string();
        if (streaming) {
            std::error_code bec, sec;
            const auto bsz = std::filesystem::file_size(bin_path, bec);
            if (bec) {
                delete reg;
                set_err(err, errsz, "weight_registry_load: cannot read " + bin_path.string());
                return -1;
            }
            if (bsz != w_bytes) {
                delete reg;
                char m[320];
                std::snprintf(m, sizeof(m),
                              "weight_registry_load: %s size %zu != %s*E=%zu",
                              bin_path.string().c_str(), (size_t)bsz,
                              int4 ? "(K*N/2)" : "K*N", w_bytes);
                set_err(err, errsz, m);
                return -1;
            }
            const auto ssz = std::filesystem::file_size(scale_path, sec);
            if (sec) {
                delete reg;
                set_err(err, errsz, "weight_registry_load: cannot read " + scale_path.string());
                return -1;
            }
            if (ssz != s_count * sizeof(float)) {
                delete reg;
                char m[320];
                std::snprintf(m, sizeof(m),
                              "weight_registry_load: %s size %zu != N*E*4=%zu",
                              scale_path.string().c_str(), (size_t)ssz, s_count * sizeof(float));
                set_err(err, errsz, m);
                return -1;
            }
            ent.data_pending = true;
        }

        /* Commit the entry. */
        std::snprintf(ent.e.name, sizeof(ent.e.name), "%s", base.c_str());
        ent.e.K = (int)K;
        ent.e.N = (int)N;
        ent.e.E = is_v2 ? (int)E_ll : 0;
        std::snprintf(ent.e.quant_src, sizeof(ent.e.quant_src), "%s", quant_src.c_str());
        ent.e.int4 = int4;

        ent.e.weights = nullptr;
        ent.e.scales = nullptr;
        ent.e.weight_bo = nullptr;
        ent.e.expert_stride = 0;
        ent.e.weight_offset = 0;
        ent.e.pending_load = streaming ? 1 : 0;

        /* v2 per-expert alias views (appendix A.3): "<base>_e<id>" addresses
         * expert id's [N][K] slice inside the shared block. Views report E=0
         * so generic single-matrix consumers work unchanged; they share the
         * owning entry's weight_bo after upload_all(). */
        if (is_v2 && experts > 1) {
            for (size_t id = 0; id < experts; id++) {
                char alias_name[NPU_WEIGHT_MAX_NAME];
                std::snprintf(alias_name, sizeof(alias_name), "%s_e%zu", base.c_str(), id);
                if (reg->by_name.count(alias_name) || reg->alias_by_name.count(alias_name)) {
                    delete reg;
                    set_err(err, errsz, "weight_registry_load: alias name collision: " + std::string(alias_name));
                    return -1;
                }
                npu_weight_entry_t view = {};
                std::snprintf(view.name, sizeof(view.name), "%s", alias_name);
                view.K = (int)K;
                view.N = (int)N;
                view.E = 0; /* single-matrix semantics for legacy call sites */
                std::snprintf(view.quant_src, sizeof(view.quant_src), "%s", quant_src.c_str());
                view.int4 = int4;
                view.weights = nullptr;
                view.scales = nullptr;
                view.weight_bo = nullptr; /* synced from the owning entry on upload */

                reg->alias_by_name[std::string(alias_name)] = reg->alias_views.size();
                reg->alias_views.push_back(view);
                ent.alias_idxs.push_back(reg->alias_views.size() - 1);
            }
        }

        if (!streaming) {
            std::string emsg;
            if (!load_entry_payload(reg, ent, emsg)) {
                delete reg;
                set_err(err, errsz, emsg);
                return -1;
            }
        }

        reg->by_name[base] = reg->entries.size();
        reg->entries.push_back(std::move(ent));
        n_loaded++;
    }

    if (out_loaded_entries) *out_loaded_entries = n_loaded;
    if (out_loaded_bytes) *out_loaded_bytes = loaded_bytes;
    if (out_skipped_entries) *out_skipped_entries = n_skipped;
    if (out_skipped_bytes) *out_skipped_bytes = skipped_bytes;

    *out_reg = reg;
    return 0;
}

int npu_weight_registry_load(const char *dir,
                             npu_weight_registry_t **out_reg,
                             char *err, size_t errsz) {
    return load_impl(dir, 0, false, out_reg, nullptr, nullptr, nullptr, nullptr, err, errsz);
}

int npu_weight_registry_load_budgeted(const char *dir,
                                      size_t max_int8_bytes,
                                      npu_weight_registry_t **out_reg,
                                      size_t *out_loaded_entries,
                                      uint64_t *out_loaded_bytes,
                                      size_t *out_skipped_entries,
                                      uint64_t *out_skipped_bytes,
                                      char *err, size_t errsz) {
    return load_impl(dir, max_int8_bytes, false, out_reg,
                     out_loaded_entries, out_loaded_bytes,
                     out_skipped_entries, out_skipped_bytes, err, errsz);
}

int npu_weight_registry_load_budgeted_streaming(const char *dir,
                                                size_t max_int8_bytes,
                                                npu_weight_registry_t **out_reg,
                                                size_t *out_loaded_entries,
                                                uint64_t *out_loaded_bytes,
                                                size_t *out_skipped_entries,
                                                uint64_t *out_skipped_bytes,
                                                char *err, size_t errsz) {
    return load_impl(dir, max_int8_bytes, true, out_reg,
                     out_loaded_entries, out_loaded_bytes,
                     out_skipped_entries, out_skipped_bytes, err, errsz);
}

int npu_weight_registry_load_gguf_streaming(const char *gguf_path, int int4,
                                            size_t max_int8_bytes,
                                            npu_weight_registry_t **out_reg,
                                            size_t *out_loaded_entries,
                                            uint64_t *out_loaded_bytes,
                                            size_t *out_skipped_entries,
                                            uint64_t *out_skipped_bytes,
                                            char *err, size_t errsz) {
    if (out_reg) *out_reg = nullptr;
    if (!gguf_path || !gguf_path[0] || !out_reg) {
        set_err(err, errsz, "weight_registry_gguf: gguf_path and out_reg are required");
        return -1;
    }

    gguf_model_t *m = nullptr;
    if (gguf_open(gguf_path, &m) != 0 || m == nullptr) {
        set_err(err, errsz, std::string("weight_registry_gguf: cannot open GGUF ") + gguf_path);
        return -1;
    }

    struct cand {
        std::string base;
        int K = 0;
        int N = 0;
        int E = 0;          /* 3D expert count; 0 for plain 2D */
        int int4 = 0;
        uint32_t type = 0;
        uint64_t data_off = 0;
        std::string quant_src;
        bool is_v2 = false;
    };
    std::vector<cand> cands;
    cands.reserve(m->n_tensors);
    for (size_t i = 0; i < m->n_tensors; i++) {
        const gguf_tensor_t *t = &m->tensors[i];
        if (t->n_dims != 2 && t->n_dims != 3) continue;
        if (!gguf_prepack_supported_type(t->type)) continue;
        if (std::strncmp(t->name, "token_embd", 10) == 0) continue;
        if (t->dims[0] == 0 || t->dims[1] == 0) continue;
        if (t->dims[0] % 256u != 0) continue; /* same skip as prepack */
        const bool is_v2 = t->n_dims == 3;
        const uint64_t E64 = is_v2 ? t->dims[2] : 1u;
        if (t->dims[0] > (uint64_t)INT32_MAX || t->dims[1] > (uint64_t)INT32_MAX ||
            E64 == 0 || E64 > (uint64_t)INT32_MAX) {
            gguf_close(m);
            set_err(err, errsz, std::string("weight_registry_gguf: invalid shape for ") + t->name);
            return -1;
        }
        const std::string base(t->name);
        if (base.size() >= NPU_WEIGHT_MAX_NAME) {
            gguf_close(m);
            char msg[320];
            std::snprintf(msg, sizeof(msg),
                          "weight_registry_gguf: tensor name too long (%zu > %d): %s",
                          base.size(), NPU_WEIGHT_MAX_NAME - 1, base.c_str());
            set_err(err, errsz, msg);
            return -1;
        }
        const bool use_u4n = int4 != 0 && is_v2 && t->type != 14u; /* Q6_K stays int8 */
        if (use_u4n && (t->dims[1] & 1u) != 0) {
            gguf_close(m);
            set_err(err, errsz, std::string("weight_registry_gguf: int4 needs even N: ") + base);
            return -1;
        }
        cand c;
        c.base = base;
        c.K = (int)t->dims[0];
        c.N = (int)t->dims[1];
        c.E = is_v2 ? (int)E64 : 0;
        c.int4 = use_u4n ? 1 : 0;
        c.type = t->type;
        c.data_off = m->data_base + t->offset;
        c.quant_src = gguf_type_name(t->type);
        c.is_v2 = is_v2;
        cands.push_back(std::move(c));
    }
    gguf_close(m);
    m = nullptr;

    if (cands.empty()) {
        set_err(err, errsz, std::string("weight_registry_gguf: no prepackable tensors in ") + gguf_path);
        return -1;
    }
    std::sort(cands.begin(), cands.end(), [](const cand &a, const cand &b) {
        return natural_name_less(a.base, b.base);
    });

    auto reg = new npu_weight_registry();
    reg->streaming_load = true;
    reg->gguf_path = gguf_path;
    reg->entries.reserve(cands.size());
    auto fail = [&](const std::string &msg) -> int {
        delete reg;
        set_err(err, errsz, msg);
        return -1;
    };

    size_t n_loaded = 0, n_skipped = 0;
    uint64_t loaded_bytes = 0, skipped_bytes = 0;
    bool budget_stopped = false;

    for (const auto &c : cands) {
        if (reg->by_name.count(c.base) || reg->alias_by_name.count(c.base)) {
            return fail("weight_registry_gguf: duplicate tensor name: " + c.base);
        }
        const size_t experts = c.is_v2 ? (size_t)c.E : 1u;
        const size_t mat_bytes = c.int4
            ? (size_t)(c.N / 2) * (size_t)c.K
            : (size_t)c.K * (size_t)c.N;
        const size_t w_bytes = mat_bytes * experts;

        bool skip_weights = budget_stopped;
        if (!skip_weights && max_int8_bytes > 0 &&
            loaded_bytes + w_bytes > max_int8_bytes) {
            skip_weights = true;
            budget_stopped = true;
        }
        if (!skip_weights) loaded_bytes += w_bytes;

        registry_entry_impl ent;
        std::snprintf(ent.e.name, sizeof(ent.e.name), "%s", c.base.c_str());
        ent.e.K = c.K;
        ent.e.N = c.N;
        ent.e.E = c.is_v2 ? c.E : 0;
        std::snprintf(ent.e.quant_src, sizeof(ent.e.quant_src), "%s", c.quant_src.c_str());
        ent.e.int4 = c.int4;
        ent.e.weight_bo = nullptr;
        ent.e.weights = nullptr;
        ent.e.scales = nullptr;
        ent.e.expert_stride = 0;
        ent.e.weight_offset = 0;

        if (skip_weights) {
            ent.e.pending_load = 0;
            n_skipped++;
            skipped_bytes += w_bytes;
            reg->by_name[c.base] = reg->entries.size();
            reg->entries.push_back(std::move(ent));
            continue;
        }

        ent.gguf_source = true;
        ent.gguf_data_off = c.data_off;
        ent.gguf_quant_type = c.type;
        ent.data_pending = true;
        ent.e.pending_load = 1;

        /* Same per-expert alias views as the directory loader. */
        if (c.is_v2 && experts > 1) {
            for (size_t id = 0; id < experts; id++) {
                char alias_name[NPU_WEIGHT_MAX_NAME];
                std::snprintf(alias_name, sizeof(alias_name), "%s_e%zu", c.base.c_str(), id);
                if (reg->by_name.count(alias_name) || reg->alias_by_name.count(alias_name)) {
                    return fail("weight_registry_gguf: alias name collision: " + std::string(alias_name));
                }
                npu_weight_entry_t view = {};
                std::snprintf(view.name, sizeof(view.name), "%s", alias_name);
                view.K = c.K;
                view.N = c.N;
                view.E = 0;
                std::snprintf(view.quant_src, sizeof(view.quant_src), "%s", c.quant_src.c_str());
                view.int4 = c.int4;
                view.weights = nullptr;
                view.scales = nullptr;
                view.weight_bo = nullptr;
                reg->alias_by_name[std::string(alias_name)] = reg->alias_views.size();
                reg->alias_views.push_back(view);
                ent.alias_idxs.push_back(reg->alias_views.size() - 1);
            }
        }

        reg->by_name[c.base] = reg->entries.size();
        reg->entries.push_back(std::move(ent));
        n_loaded++;
    }

    if (out_loaded_entries) *out_loaded_entries = n_loaded;
    if (out_loaded_bytes) *out_loaded_bytes = loaded_bytes;
    if (out_skipped_entries) *out_skipped_entries = n_skipped;
    if (out_skipped_bytes) *out_skipped_bytes = skipped_bytes;
    *out_reg = reg;
    return 0;
}

void npu_weight_registry_destroy(npu_weight_registry_t *reg) {
    if (!reg) return;
    /* Weight BOs die before the host buffers they were copied from: BOs own
     * their device memory, so order does not matter for correctness, but free
     * them first to keep XRT teardown deterministic. Paired gate/up entries
     * share ONE BO; only its owner destroys it. */
    for (auto &ent : reg->entries) {
        if (ent.e.weight_bo && ent.owns_weight_bo) {
            npu_xdna_weight_bo_destroy(ent.e.weight_bo);
        }
        ent.e.weight_bo = nullptr;
    }
    delete reg;
}

size_t npu_weight_registry_count(const npu_weight_registry_t *reg) {
    return reg ? reg->entries.size() : 0;
}

const npu_weight_entry_t *npu_weight_registry_get(const npu_weight_registry_t *reg, size_t idx) {
    if (!reg || idx >= reg->entries.size()) return nullptr;
    return &reg->entries[idx].e;
}

const npu_weight_entry_t *npu_weight_registry_find(const npu_weight_registry_t *reg, const char *name) {
    if (!reg || !name || !name[0]) return nullptr;
    std::lock_guard<std::mutex> lk(reg->mu);
    auto it = reg->by_name.find(name);
    if (it != reg->by_name.end()) return &reg->entries[it->second].e;
    /* v2 per-expert alias views: stable addresses (std::deque, append-only). */
    auto ai = reg->alias_by_name.find(name);
    if (ai != reg->alias_by_name.end()) return &reg->alias_views[ai->second];
    return nullptr;
}

int npu_weight_registry_pair_entries(npu_weight_registry_t *reg,
                                     const char *gate_name,
                                     const char *up_name,
                                     char *err, size_t errsz) {
    if (!reg || !gate_name || !up_name || !gate_name[0] || !up_name[0]) {
        set_err(err, errsz, "weight_registry_pair_entries: reg and names are required");
        return -1;
    }
    std::lock_guard<std::mutex> lk(reg->mu);
    auto ig = reg->by_name.find(gate_name);
    auto iu = reg->by_name.find(up_name);
    if (ig == reg->by_name.end() || iu == reg->by_name.end()) {
        set_err(err, errsz, std::string("weight_registry_pair_entries: missing entry (gate=") +
                gate_name + ", up=" + up_name + ")");
        return -1;
    }
    if (ig->second == iu->second) {
        set_err(err, errsz, "weight_registry_pair_entries: gate and up names must differ");
        return -1;
    }
    registry_entry_impl &g = reg->entries[ig->second];
    registry_entry_impl &u = reg->entries[iu->second];
    if (g.e.E <= 0 || u.e.E <= 0 || g.e.K != u.e.K || g.e.N != u.e.N || g.e.E != u.e.E) {
        set_err(err, errsz, "weight_registry_pair_entries: gate/up must be v2 with matching K/N/E");
        return -1;
    }
    if (g.e.int4 != u.e.int4) {
        set_err(err, errsz, "weight_registry_pair_entries: gate/up packing mismatch (int8 vs uint4)");
        return -1;
    }
    if (g.pair_idx == (int)iu->second && u.pair_idx == (int)ig->second) {
        return 0; /* already linked */
    }
    if (g.pair_idx >= 0 || u.pair_idx >= 0) {
        set_err(err, errsz, "weight_registry_pair_entries: entry already paired with another");
        return -1;
    }
    g.pair_idx = (int)iu->second;
    g.pair_is_gate = true;
    u.pair_idx = (int)ig->second;
    u.pair_is_gate = false;
    return 0;
}

namespace {

/* Common implementation for upload_all() and upload_shape(). When filter_shape
 * is true only entries with exactly (K,N) are uploaded, so each weight_bo
 * belongs to the dev ctx compiled for that shape. */
int upload_entries(npu_weight_registry_t *reg, npu_xdna_dev_ctx_t *dev,
                   bool filter_shape, int K, int N, int filter_int4,
                   const char *api, char *err, size_t errsz) {
    if (!reg || !dev) {
        set_err(err, errsz, std::string(api) + ": reg and dev are required");
        return -1;
    }

    /* BOs created by THIS call, so a failure can roll back and leave every
     * weight_bo == NULL instead of dangling pointers. Paired gate/up entries
     * share ONE BO: partner is non-null for a combined pair and must be cleared
     * together with the owner, while the BO is destroyed only once. */
    struct created_bo {
        registry_entry_impl *owner;
        registry_entry_impl *partner;
        npu_xdna_weight_bo_t *bo;
    };
    std::vector<created_bo> created;

    auto sync_aliases = [](npu_weight_registry_t *r, registry_entry_impl *impl) {
        const size_t mat = impl->e.int4
            ? (size_t)impl->e.K * (size_t)(impl->e.N / 2)
            : (size_t)impl->e.K * (size_t)impl->e.N;
        const size_t stride = impl->e.expert_stride ? impl->e.expert_stride : mat;
        /* alias_idxs are stored in expert-id order (0..E-1). */
        for (size_t id = 0; id < impl->alias_idxs.size(); id++) {
            npu_weight_entry_t &v = r->alias_views[impl->alias_idxs[id]];
            v.weight_bo = impl->e.weight_bo;
            v.expert_stride = 0; /* alias addresses one expert: use weight_offset */
            v.weight_offset = impl->e.weight_offset + id * stride;
        }
    };

    auto clear_entry_bo = [&](registry_entry_impl *impl) {
        impl->e.weight_bo = nullptr;
        impl->e.expert_stride = 0;
        impl->e.weight_offset = 0;
        impl->owns_weight_bo = true;
        for (size_t ai : impl->alias_idxs) {
            npu_weight_entry_t &v = reg->alias_views[ai];
            v.weight_bo = nullptr;
            v.expert_stride = 0;
            v.weight_offset = 0;
        }
    };

    auto rollback = [&]() {
        for (auto &cb : created) {
            npu_xdna_weight_bo_destroy(cb.bo);
            clear_entry_bo(cb.owner);
            if (cb.partner) clear_entry_bo(cb.partner);
        }
    };

    auto free_host = [&](registry_entry_impl *impl) {
        /* Streaming host-copy release (opt-in via set_free_after_upload()):
         * the BO memcpy is done, so this anonymous w_buf copy is dead weight.
         * Caveat: if a LATER entry in this call fails, rollback destroys BOs
         * but cannot restore already-freed w_bufs; those entries stay
         * weight_bo == NULL (CPU fallback) and must not be re-uploaded. */
        if (reg->free_after_upload && !impl->w_buf.empty()) {
            std::vector<int8_t>{}.swap(impl->w_buf);
            impl->e.weights = nullptr;
            for (size_t ai : impl->alias_idxs) reg->alias_views[ai].weights = nullptr;
        }
    };

    for (size_t idx = 0; idx < reg->entries.size(); idx++) {
        registry_entry_impl &ent = reg->entries[idx];
        npu_weight_entry_t &e = ent.e;
        if (e.weight_bo) continue; /* idempotent (also skips the pair partner) */
        if (filter_shape && (e.K != K || e.N != N)) continue;
        if (filter_int4 >= 0 && e.int4 != filter_int4) continue;
        /* Streaming load: read this entry's payload now (bounded to one
         * tensor's host copy; free_host releases it after the BO memcpy). */
        if (ent.data_pending) {
            std::string lerr;
            if (!load_entry_payload(reg, ent, lerr)) {
                rollback();
                set_err(err, errsz, std::string(api) + ": " + lerr);
                return -1;
            }
        }
        /* Ensure the paired gate/up partner payload is loaded too so the
         * combined interleaved BO path below can combine both halves. */
        if (ent.pair_idx >= 0 && (size_t)ent.pair_idx < reg->entries.size()) {
            registry_entry_impl &partner = reg->entries[ent.pair_idx];
            if (partner.data_pending && partner.e.weight_bo == nullptr &&
                (!filter_shape || (partner.e.K == K && partner.e.N == N)) &&
                (filter_int4 < 0 || partner.e.int4 == filter_int4)) {
                std::string lerr;
                if (!load_entry_payload(reg, partner, lerr)) {
                    rollback();
                    set_err(err, errsz, std::string(api) + ": " + lerr);
                    return -1;
                }
            }
        }
        /* Budget-skipped entries are metadata-only: never upload, they stay on
         * the CPU (supports_op() sees weight_bo == NULL and does not claim them).
         * Also covers rollback survivors whose w_buf was already freed. */
        if (e.weights == nullptr) continue;

        /* P1.1 paired gate+up bank: create ONE interleaved [E][gate|up] BO for
         * both entries. Only combine when both halves are loaded; a half-loaded
         * pair (budget skip) falls back to plain v2 BOs below. */
        if (ent.pair_idx >= 0 && (size_t)ent.pair_idx < reg->entries.size()) {
            registry_entry_impl &g = ent.pair_is_gate ? ent : reg->entries[ent.pair_idx];
            registry_entry_impl &u = ent.pair_is_gate ? reg->entries[ent.pair_idx] : ent;
            if (g.e.weights != nullptr && u.e.weights != nullptr &&
                g.e.weight_bo == nullptr && u.e.weight_bo == nullptr &&
                g.e.E > 0 && u.e.E > 0 &&
                g.e.K == u.e.K && g.e.N == u.e.N && g.e.E == u.e.E &&
                g.e.int4 == u.e.int4) {
                npu_xdna_weight_bo_t *bo = nullptr;
                char werr[512] = {0};
                const size_t mat = g.e.int4
                    ? (size_t)g.e.K * (size_t)(g.e.N / 2)
                    : (size_t)g.e.K * (size_t)g.e.N;
                const size_t pair_bytes_each = (size_t)g.e.E * mat;
                int rc = g.e.int4
                    ? npu_xdna_weight_bo_create_v2_pair_u4n(
                          dev, g.e.weights, u.e.weights, pair_bytes_each,
                          g.e.K, g.e.N, g.e.E, &bo, werr, sizeof(werr))
                    : npu_xdna_weight_bo_create_v2_pair(
                          dev, g.e.weights, u.e.weights, pair_bytes_each,
                          g.e.K, g.e.N, g.e.E, &bo, werr, sizeof(werr));
                if (rc != 0 || !bo) {
                    rollback();
                    set_err(err, errsz, std::string(api) + ": " +
                                            (g.e.name[0] ? g.e.name : "?") + " + " +
                                            (u.e.name[0] ? u.e.name : "?") + ": " + werr);
                    return -1;
                }
                g.e.weight_bo = bo;
                g.e.expert_stride = 2u * mat;
                g.e.weight_offset = 0;
                g.owns_weight_bo = true;
                u.e.weight_bo = bo;
                u.e.expert_stride = 2u * mat;
                u.e.weight_offset = mat;
                u.owns_weight_bo = false;
                sync_aliases(reg, &g);
                sync_aliases(reg, &u);
                created.push_back({&g, &u, bo});
                free_host(&g);
                free_host(&u);
                continue;
            }
        }

        char werr[512] = {0};
        int rc;
        const size_t mat = e.int4 ? (size_t)e.K * (size_t)(e.N / 2)
                                  : (size_t)e.K * (size_t)e.N;
        if (e.E > 0) {
            /* one BO for the whole [E][N][K] block (or packed [E][N/2][K]) */
            const size_t bytes = (size_t)e.E * mat;
            rc = e.int4
                ? npu_xdna_weight_bo_create_v2_u4n(dev, e.weights, bytes,
                                                   e.K, e.N, e.E,
                                                   &e.weight_bo, werr, sizeof(werr))
                : npu_xdna_weight_bo_create_v2(dev, e.weights, bytes,
                                               e.K, e.N, e.E,
                                               &e.weight_bo, werr, sizeof(werr));
        } else {
            rc = e.int4
                ? npu_xdna_weight_bo_create_u4n(dev, e.weights, mat,
                                                e.K, e.N,
                                                &e.weight_bo, werr, sizeof(werr))
                : npu_xdna_weight_bo_create(dev, e.weights, mat,
                                            e.K, e.N,
                                            &e.weight_bo, werr, sizeof(werr));
        }
        if (rc != 0 || !e.weight_bo) {
            rollback();
            set_err(err, errsz, std::string(api) + ": " +
                                    (e.name[0] ? e.name : "?") + ": " + werr);
            return -1;
        }
        e.expert_stride = 0;
        e.weight_offset = 0;
        ent.owns_weight_bo = true;
        /* alias views share the owning entry's BO (and its expert offsets) */
        sync_aliases(reg, &ent);
        free_host(&ent);
        created.push_back({&ent, nullptr, e.weight_bo});
    }
    return 0;
}

} // namespace

int npu_weight_registry_upload_all(npu_weight_registry_t *reg,
                                   npu_xdna_dev_ctx_t *dev,
                                   char *err, size_t errsz) {
    return upload_entries(reg, dev, false, 0, 0, -1,
                          "weight_registry_upload_all", err, errsz);
}

int npu_weight_registry_upload_shape(npu_weight_registry_t *reg,
                                     npu_xdna_dev_ctx_t *dev,
                                     int K, int N,
                                     char *err, size_t errsz) {
    if (K <= 0 || N <= 0) {
        set_err(err, errsz, "weight_registry_upload_shape: K and N must be > 0");
        return -1;
    }
    return upload_entries(reg, dev, true, K, N, -1,
                          "weight_registry_upload_shape", err, errsz);
}

int npu_weight_registry_upload_shape_ex(npu_weight_registry_t *reg,
                                        npu_xdna_dev_ctx_t *dev,
                                        int K, int N, int int4,
                                        char *err, size_t errsz) {
    if (K <= 0 || N <= 0) {
        set_err(err, errsz, "weight_registry_upload_shape_ex: K and N must be > 0");
        return -1;
    }
    return upload_entries(reg, dev, true, K, N, int4,
                          "weight_registry_upload_shape_ex", err, errsz);
}

void npu_weight_registry_release_host_weights(npu_weight_registry_t *reg) {
    if (!reg) return;
    std::lock_guard<std::mutex> lk(reg->mu);
    for (auto &ent : reg->entries) {
        /* Only entries that made it into a BO: their host copy is dead weight.
         * Budget-skipped / not-yet-uploaded entries keep their buffers. */
        if (!ent.e.weight_bo || ent.w_buf.empty()) continue;
        std::vector<int8_t>{}.swap(ent.w_buf);
        ent.e.weights = nullptr;
        for (size_t ai : ent.alias_idxs) reg->alias_views[ai].weights = nullptr;
    }
}

void npu_weight_registry_set_free_after_upload(npu_weight_registry_t *reg, bool on) {
    if (!reg) return;
    std::lock_guard<std::mutex> lk(reg->mu);
    reg->free_after_upload = on;
}