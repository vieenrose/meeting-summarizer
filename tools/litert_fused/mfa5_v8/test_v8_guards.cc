// test_v8_guards.cc - Comprehensive host C++ unit tests for v8 Day 1:
//   1. Suffix-scoped hot-KV rewind (rewind_kv_pos / fork_kv_pos), SWA-512 ring wrap & mask
//      sanitization, 0 kB extra KV RAM, and bounds rejection.
//   2. Mode-scoped output guard (TaskMode::SUMMARY_BRIEF_500 vs TITLE vs RAG_QA):
//      c_live [446, 488] period-EOS logit ramp, <=6-stamp non-comma [mm:ss] timestamp FSM,
//      TITLE <=35-token / '\n' clean stop, enable_thinking=False framing.
//   3. '[' and '|' DRY sequence-breakers (standalone bytes and multi-char tokenizer pieces).
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_custom_op_kernel.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "mfa_engine.h"
#include "mfa_guards.h"
#include "qb2w_fc.h"
#include "split_attn.h"

// =============================================================================
// Minimal In-Memory Mock LiteRT Runtime (split8 graph: local SWA-512 + global)
// Enables end-to-end testing of the real mfa::Engine class without external libLiteRt.
// =============================================================================

namespace mock_litert {

constexpr int kTS = 64;
constexpr int kLocalC = 512;
constexpr int kGlobalC = 2048;
constexpr int kKV = 2;
constexpr int kDim = 16;
constexpr int kHid = 8;
constexpr int kVocab = 40;

struct TensorDesc {
    std::string name;
    std::vector<int32_t> dims;
    size_t elem_size = 4;
    size_t bytes() const {
        size_t n = elem_size;
        for (int32_t d : dims) n *= static_cast<size_t>(d);
        return n;
    }
};

struct SigDesc {
    std::string key;
    std::vector<TensorDesc> inputs;
    std::vector<TensorDesc> outputs;
};

struct ModelKind {
    std::string tag;  // "EMB" | "PLE" | "AUX" | "MAIN"
    std::vector<SigDesc> sigs;
};

struct RuntimeStats {
    int kv_buffer_allocs = 0;
    size_t kv_buffer_bytes = 0;
    int total_buffer_allocs = 0;
    int prefill_lm_calls = 0;
    int decode_lm_calls = 0;
    int last_decode_time_step = -1;
    std::vector<float> last_decode_mask_local;
    std::vector<float> last_decode_mask_global;
    std::vector<uint8_t> last_main_swa_blob;
    LiteRtTensorBuffer swa_bufs[4] = {nullptr, nullptr, nullptr, nullptr};
    std::function<void(int step_pos, int input_tok, float* logits, int vocab)> logit_fn;
    std::function<void(const std::string& key, const std::vector<uint8_t>& swa_blob)> on_main_run;
};

RuntimeStats g_stats;

static std::vector<SigDesc> make_emb_sigs() {
    return {
        {"prefill_embedder_64",
         {{"token_ids", {1, kTS}, 4}},
         {{"embeddings", {1, kTS, kHid}, 4}}},
        {"decode_embedder",
         {{"token_ids", {1, 1}, 4}},
         {{"embeddings", {1, 1, kHid}, 4}}},
    };
}

static std::vector<SigDesc> make_ple_sigs() {
    return {
        {"prefill_per_layer_embedder_64",
         {{"token_ids", {1, kTS}, 4}},
         {{"embeddings", {1, kTS, kHid}, 4}}},
        {"decode_per_layer_embedder",
         {{"token_ids", {1, 1}, 4}},
         {{"embeddings", {1, 1, kHid}, 4}}},
    };
}

static std::vector<SigDesc> make_aux_sigs() {
    return {
        {"prefill_rope_64",
         {{"input_pos", {1, kTS}, 4}},
         {{"rope_cos", {1, kTS, kDim}, 4}}},
        {"prefill_mask_64",
         {{"input_tokens", {1, kTS}, 4}, {"time_step", {1}, 4}, {"valid_mask", {1, kTS}, 1}},
         {{"mask_local", {1, 1, kTS, kLocalC + kTS}, 4},
          {"mask_global", {1, 1, kTS, kGlobalC + kTS}, 4}}},
        {"decode_rope",
         {{"input_pos", {1, 1}, 4}},
         {{"rope_cos", {1, 1, kDim}, 4}}},
        {"decode_mask",
         {{"input_tokens", {1, 1}, 4}, {"time_step", {1}, 4}, {"valid_mask", {1, 1}, 1}},
         {{"mask_local", {1, 1, 1, kLocalC + 1}, 4},
          {"mask_global", {1, 1, 1, kGlobalC + 1}, 4}}},
    };
}

static std::vector<SigDesc> make_main_sigs() {
    // Layer 0: local SWA-512 (C = 512), Layer 1: global (C = 2048).
    auto mk = [](const std::string& key, int w, bool with_logits) {
        SigDesc s;
        s.key = key;
        s.inputs = {
            {"embeddings", {1, w, kHid}, 4},
            {"per_layer_embeddings", {1, w, kHid}, 4},
            {"rope_cos", {1, w, kDim}, 4},
            {"mask_local", {1, 1, w, kLocalC + w}, 4},
            {"mask_global", {1, 1, w, kGlobalC + w}, 4},
            {"kv_cache_k_0", {1, kKV, kLocalC, kDim}, 1},
            {"kv_scale_k_0", {1, kKV, kLocalC}, 4},
            {"kv_cache_v_0", {1, kKV, kDim, kLocalC}, 1},
            {"kv_scale_v_0", {1, kKV, kLocalC}, 4},
            {"kv_cache_k_1", {1, kKV, kGlobalC, kDim}, 1},
            {"kv_scale_k_1", {1, kKV, kGlobalC}, 4},
            {"kv_cache_v_1", {1, kKV, kDim, kGlobalC}, 1},
            {"kv_scale_v_1", {1, kKV, kGlobalC}, 4},
        };
        s.outputs = {
            {"kv_slice_k_0", {1, kKV, w, kDim}, 4},
            {"kv_slice_v_0", {1, kKV, kDim, w}, 4},
            {"kv_slice_k_1", {1, kKV, w, kDim}, 4},
            {"kv_slice_v_1", {1, kKV, kDim, w}, 4},
        };
        if (with_logits) s.outputs.push_back({"logits", {1, 1, kVocab}, 4});
        return s;
    };
    return {mk("prefill_64", kTS, false), mk("decode", 1, true)};
}

}  // namespace mock_litert

struct LiteRtEnvironmentT {
    int dummy = 0;
};

struct LiteRtOpaqueOptionsT {
    void* payload = nullptr;
    void (*dtor)(void*) = nullptr;
};

struct LiteRtOptionsT {
    std::vector<LiteRtOpaqueOptionsT*> opaques;
};

struct LiteRtTensorT {
    const mock_litert::TensorDesc* desc = nullptr;
};

struct LiteRtSignatureT {
    const mock_litert::SigDesc* desc = nullptr;
    std::vector<LiteRtTensorT> in_tensors;
    std::vector<LiteRtTensorT> out_tensors;
};

struct LiteRtModelT {
    mock_litert::ModelKind kind;
    std::vector<LiteRtSignatureT> sigs;
};

struct LiteRtTensorBufferRequirementsT {
    size_t bytes = 0;
};

struct LiteRtCompiledModelT {
    LiteRtModelT* model = nullptr;
    std::vector<std::vector<LiteRtTensorBufferRequirementsT>> in_reqs;
    std::vector<std::vector<LiteRtTensorBufferRequirementsT>> out_reqs;
};

struct LiteRtTensorBufferT {
    std::vector<uint8_t> storage;
    size_t size = 0;
};

extern "C" {

int mfa_kv_pos(void* h);
int mfa_swa_window(void* h);
int mfa_rewind_kv_pos(void* h, int pos);

LiteRtStatus LiteRtCreateEnvironment(int, const LiteRtEnvOption*, LiteRtEnvironment* env) {
    *env = new LiteRtEnvironmentT();
    return kLiteRtStatusOk;
}
void LiteRtDestroyEnvironment(LiteRtEnvironment env) { delete env; }

LiteRtStatus LiteRtCreateOptions(LiteRtOptions* opts) {
    *opts = new LiteRtOptionsT();
    return kLiteRtStatusOk;
}
void LiteRtDestroyOptions(LiteRtOptions opts) {
    if (!opts) return;
    for (auto* oo : opts->opaques) {
        if (oo->dtor && oo->payload) oo->dtor(oo->payload);
        delete oo;
    }
    delete opts;
}
LiteRtStatus LiteRtSetOptionsHardwareAccelerators(LiteRtOptions, LiteRtHwAcceleratorSet) {
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtCreateOpaqueOptions(const char*, void* payload, void (*dtor)(void*),
                                       LiteRtOpaqueOptions* oo) {
    auto* o = new LiteRtOpaqueOptionsT();
    o->payload = payload;
    o->dtor = dtor;
    *oo = o;
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtAddOpaqueOptions(LiteRtOptions opts, LiteRtOpaqueOptions oo) {
    opts->opaques.push_back(oo);
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtAddCustomOpKernelOption(LiteRtOptions, const char*, int,
                                           const LiteRtCustomOpKernel*, void*) {
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCreateModelFromBuffer(LiteRtEnvironment, const void* buf, size_t n,
                                         LiteRtModel* out) {
    std::string tag(static_cast<const char*>(buf), std::min<size_t>(n, 4));
    auto* m = new LiteRtModelT();
    m->kind.tag = tag;
    if (tag == "EMB ") m->kind.sigs = mock_litert::make_emb_sigs();
    else if (tag == "PLE ") m->kind.sigs = mock_litert::make_ple_sigs();
    else if (tag == "AUX ") m->kind.sigs = mock_litert::make_aux_sigs();
    else if (tag == "MAIN") m->kind.sigs = mock_litert::make_main_sigs();
    else {
        delete m;
        return kLiteRtStatusErrorInvalidArgument;
    }
    m->sigs.resize(m->kind.sigs.size());
    for (size_t i = 0; i < m->kind.sigs.size(); ++i) {
        auto& sd = m->kind.sigs[i];
        auto& s = m->sigs[i];
        s.desc = &sd;
        s.in_tensors.resize(sd.inputs.size());
        for (size_t j = 0; j < sd.inputs.size(); ++j) s.in_tensors[j].desc = &sd.inputs[j];
        s.out_tensors.resize(sd.outputs.size());
        for (size_t j = 0; j < sd.outputs.size(); ++j) s.out_tensors[j].desc = &sd.outputs[j];
    }
    *out = m;
    return kLiteRtStatusOk;
}
void LiteRtDestroyModel(LiteRtModel m) { delete m; }

LiteRtStatus LiteRtGetNumModelSignatures(LiteRtModel m, LiteRtParamIndex* n) {
    *n = m->sigs.size();
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtGetModelSignature(LiteRtModel m, LiteRtParamIndex idx, LiteRtSignature* sig) {
    *sig = &m->sigs[idx];
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtGetSignatureKey(LiteRtSignature sig, const char** key) {
    *key = sig->desc->key.c_str();
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtGetNumSignatureInputs(LiteRtSignature sig, LiteRtParamIndex* n) {
    *n = sig->desc->inputs.size();
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtGetNumSignatureOutputs(LiteRtSignature sig, LiteRtParamIndex* n) {
    *n = sig->desc->outputs.size();
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtGetSignatureInputName(LiteRtSignature sig, LiteRtParamIndex i, const char** nm) {
    *nm = sig->desc->inputs[i].name.c_str();
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtGetSignatureOutputName(LiteRtSignature sig, LiteRtParamIndex i, const char** nm) {
    *nm = sig->desc->outputs[i].name.c_str();
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtGetSignatureInputTensorByIndex(LiteRtSignature sig, LiteRtParamIndex i,
                                                  LiteRtTensor* t) {
    *t = &sig->in_tensors[i];
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtGetSignatureOutputTensorByIndex(LiteRtSignature sig, LiteRtParamIndex i,
                                                   LiteRtTensor* t) {
    *t = &sig->out_tensors[i];
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtGetSignatureInputTensor(LiteRtSignature sig, const char* name, LiteRtTensor* t) {
    for (size_t i = 0; i < sig->desc->inputs.size(); ++i) {
        if (sig->desc->inputs[i].name == name) {
            *t = &sig->in_tensors[i];
            return kLiteRtStatusOk;
        }
    }
    return kLiteRtStatusErrorNotFound;
}
LiteRtStatus LiteRtGetSignatureOutputTensor(LiteRtSignature sig, const char* name, LiteRtTensor* t) {
    for (size_t i = 0; i < sig->desc->outputs.size(); ++i) {
        if (sig->desc->outputs[i].name == name) {
            *t = &sig->out_tensors[i];
            return kLiteRtStatusOk;
        }
    }
    return kLiteRtStatusErrorNotFound;
}
LiteRtStatus LiteRtGetRankedTensorType(LiteRtTensor t, LiteRtRankedTensorType* tt) {
    memset(tt, 0, sizeof(*tt));
    tt->layout.rank = static_cast<unsigned int>(t->desc->dims.size());
    for (size_t i = 0; i < t->desc->dims.size(); ++i) {
        tt->layout.dimensions[i] = t->desc->dims[i];
    }
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCreateCompiledModel(LiteRtEnvironment, LiteRtModel m, LiteRtOptions,
                                       LiteRtCompiledModel* out) {
    auto* cm = new LiteRtCompiledModelT();
    cm->model = m;
    cm->in_reqs.resize(m->sigs.size());
    cm->out_reqs.resize(m->sigs.size());
    for (size_t si = 0; si < m->sigs.size(); ++si) {
        auto& sd = *m->sigs[si].desc;
        cm->in_reqs[si].resize(sd.inputs.size());
        for (size_t j = 0; j < sd.inputs.size(); ++j) cm->in_reqs[si][j].bytes = sd.inputs[j].bytes();
        cm->out_reqs[si].resize(sd.outputs.size());
        for (size_t j = 0; j < sd.outputs.size(); ++j) cm->out_reqs[si][j].bytes = sd.outputs[j].bytes();
    }
    *out = cm;
    return kLiteRtStatusOk;
}
void LiteRtDestroyCompiledModel(LiteRtCompiledModel cm) { delete cm; }

LiteRtStatus LiteRtGetCompiledModelInputBufferRequirements(LiteRtCompiledModel cm,
                                                           LiteRtParamIndex si, LiteRtParamIndex ti,
                                                           LiteRtTensorBufferRequirements* req) {
    *req = &cm->in_reqs[si][ti];
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtGetCompiledModelOutputBufferRequirements(LiteRtCompiledModel cm,
                                                            LiteRtParamIndex si, LiteRtParamIndex ti,
                                                            LiteRtTensorBufferRequirements* req) {
    *req = &cm->out_reqs[si][ti];
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtGetTensorBufferRequirementsBufferSize(LiteRtTensorBufferRequirements req,
                                                         size_t* bytes) {
    *bytes = req->bytes;
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes(LiteRtTensorBufferRequirements,
                                                                      int* num_types) {
    *num_types = 1;
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
    LiteRtTensorBufferRequirements, int, LiteRtTensorBufferType* bt) {
    *bt = kLiteRtTensorBufferTypeHostMemory;
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCreateManagedTensorBuffer(LiteRtEnvironment, LiteRtTensorBufferType,
                                             const LiteRtRankedTensorType* tt, size_t bytes,
                                             LiteRtTensorBuffer* out) {
    auto* b = new LiteRtTensorBufferT();
    b->storage.assign(bytes, 0);
    b->size = bytes;
    ++mock_litert::g_stats.total_buffer_allocs;
    if (tt && tt->layout.rank == 4 &&
        (tt->layout.dimensions[2] == mock_litert::kLocalC ||
         tt->layout.dimensions[3] == mock_litert::kLocalC ||
         tt->layout.dimensions[2] == mock_litert::kGlobalC ||
         tt->layout.dimensions[3] == mock_litert::kGlobalC)) {
        ++mock_litert::g_stats.kv_buffer_allocs;
        mock_litert::g_stats.kv_buffer_bytes += bytes;
    }
    *out = b;
    return kLiteRtStatusOk;
}
void LiteRtDestroyTensorBuffer(LiteRtTensorBuffer b) { delete b; }
LiteRtStatus LiteRtGetTensorBufferSize(LiteRtTensorBuffer b, size_t* size) {
    if (!b || !size) return kLiteRtStatusErrorInvalidArgument;
    *size = b->size;
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtLockTensorBuffer(LiteRtTensorBuffer b, void** addr, LiteRtTensorBufferLockMode) {
    if (!b || !addr) return kLiteRtStatusErrorInvalidArgument;
    *addr = b->storage.data();
    return kLiteRtStatusOk;
}
LiteRtStatus LiteRtUnlockTensorBuffer(LiteRtTensorBuffer) { return kLiteRtStatusOk; }
LiteRtStatus LiteRtGetTensorBufferTensorType(LiteRtTensorBuffer, LiteRtRankedTensorType*) {
    return kLiteRtStatusErrorUnsupported;
}

LiteRtStatus LiteRtRunCompiledModel(LiteRtCompiledModel cm, LiteRtParamIndex si, size_t,
                                    LiteRtTensorBuffer* in, size_t, LiteRtTensorBuffer* out) {
    const std::string& tag = cm->model->kind.tag;
    const std::string& key = cm->model->sigs[si].desc->key;

    if (tag == "EMB ") {
        // Store token_ids into first float of embeddings so MAIN can read current token.
        const int32_t* toks = reinterpret_cast<const int32_t*>(in[0]->storage.data());
        float* emb = reinterpret_cast<float*>(out[0]->storage.data());
        const size_t w = in[0]->size / 4;
        for (size_t t = 0; t < w; ++t) emb[t * mock_litert::kHid] = static_cast<float>(toks[t]);
        return kLiteRtStatusOk;
    }
    if (tag == "PLE ") {
        return kLiteRtStatusOk;
    }
    if (tag == "AUX ") {
        if (key == "prefill_mask_64" || key == "decode_mask") {
            const int32_t ts = *reinterpret_cast<const int32_t*>(in[1]->storage.data());
            const int w = (key == "decode_mask") ? 1 : mock_litert::kTS;
            float* ml = reinterpret_cast<float*>(out[0]->storage.data());
            float* mg = reinterpret_cast<float*>(out[1]->storage.data());
            const int l_stride = mock_litert::kLocalC + w;
            const int g_stride = mock_litert::kGlobalC + w;
            // Realistic aux mask: marks positions in [max(0, ts - W), ts) as visible (0.0),
            // oblivious to any rewind! Engine::split_run must sanitize invalidated SWA slots!
            for (int t = 0; t < w; ++t) {
                float* rl = ml + static_cast<size_t>(t) * l_stride;
                float* rg = mg + static_cast<size_t>(t) * g_stride;
                std::fill(rl, rl + l_stride, -1e9f);
                std::fill(rg, rg + g_stride, -1e9f);
                const int lo_l = std::max(0, ts - mock_litert::kLocalC);
                for (int p = lo_l; p < ts; ++p) rl[p % mock_litert::kLocalC] = 0.0f;
                for (int p = 0; p < std::min(ts, mock_litert::kGlobalC); ++p) rg[p] = 0.0f;
                for (int u = 0; u <= t; ++u) {
                    rl[mock_litert::kLocalC + u] = 0.0f;
                    rg[mock_litert::kGlobalC + u] = 0.0f;
                }
            }
            if (key == "decode_mask") mock_litert::g_stats.last_decode_time_step = ts;
        }
        return kLiteRtStatusOk;
    }
    if (tag == "MAIN") {
        // Record live SWA-512 buffer pointers and snapshot their current bytes as seen by MAIN.
        std::vector<uint8_t> cur_swa_blob;
        size_t swa_total = 0;
        for (int b = 0; b < 4; ++b) {
            mock_litert::g_stats.swa_bufs[b] = in[5 + b];
            swa_total += in[5 + b]->size;
        }
        cur_swa_blob.resize(swa_total);
        size_t swa_off = 0;
        for (int b = 0; b < 4; ++b) {
            memcpy(cur_swa_blob.data() + swa_off, in[5 + b]->storage.data(), in[5 + b]->size);
            swa_off += in[5 + b]->size;
        }
        mock_litert::g_stats.last_main_swa_blob = cur_swa_blob;
        if (mock_litert::g_stats.on_main_run) {
            mock_litert::g_stats.on_main_run(key, cur_swa_blob);
        }

        // Fill deterministic token-dependent non-zero kv slices so split_kv_write_{k,v} writes
        // distinct per-token int8/scale patterns into SWA-512 & global caches.
        const float* emb_in = reinterpret_cast<const float*>(in[0]->storage.data());
        const int w = (key == "decode") ? 1 : mock_litert::kTS;
        for (int o = 0; o < 4; ++o) {
            float* sl = reinterpret_cast<float*>(out[o]->storage.data());
            const bool is_k = (o % 2 == 0);
            for (int h = 0; h < mock_litert::kKV; ++h) {
                for (int t = 0; t < w; ++t) {
                    const int tok = static_cast<int>(emb_in[t * mock_litert::kHid]);
                    const float tok_scale = 0.25f + 0.05f * static_cast<float>((tok % 31) + 1);
                    for (int d = 0; d < mock_litert::kDim; ++d) {
                        const float val = tok_scale * (1.0f + 0.07f * static_cast<float>((d + h + o) % 11));
                        if (is_k) {
                            sl[(h * w + t) * mock_litert::kDim + d] = val;
                        } else {
                            sl[(h * mock_litert::kDim + d) * w + t] = val;
                        }
                    }
                }
            }
        }
        if (key == "prefill_64") {
            ++mock_litert::g_stats.prefill_lm_calls;
        } else if (key == "decode") {
            ++mock_litert::g_stats.decode_lm_calls;
            // Snapshot the exact masks passed to MAIN (after Engine's sanitize_local_mask / sanitize_global_mask).
            const float* ml = reinterpret_cast<const float*>(in[3]->storage.data());
            const float* mg = reinterpret_cast<const float*>(in[4]->storage.data());
            mock_litert::g_stats.last_decode_mask_local.assign(ml, ml + mock_litert::kLocalC + 1);
            mock_litert::g_stats.last_decode_mask_global.assign(mg, mg + mock_litert::kGlobalC + 1);

            const float* emb = reinterpret_cast<const float*>(in[0]->storage.data());
            const int cur_tok = static_cast<int>(emb[0]);
            float* logits = reinterpret_cast<float*>(out[4]->storage.data());
            std::fill(logits, logits + mock_litert::kVocab, 0.0f);
            if (mock_litert::g_stats.logit_fn) {
                mock_litert::g_stats.logit_fn(mock_litert::g_stats.last_decode_time_step, cur_tok,
                                              logits, mock_litert::kVocab);
            }
        }
        return kLiteRtStatusOk;
    }
    return kLiteRtStatusErrorInvalidArgument;
}

}  // extern "C"

// =============================================================================
// Test Harness Helpers
// =============================================================================

namespace {

int g_failures = 0;
int g_assertions = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_assertions;                                                                  \
        if (!(cond)) {                                                                   \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);            \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                            \
    do {                                                                                 \
        ++g_assertions;                                                                  \
        const double va_ = (a), vb_ = (b);                                               \
        if (std::fabs(va_ - vb_) > (eps)) {                                              \
            fprintf(stderr, "FAIL [%s:%d]: %s (%.6f) != %s (%.6f) tol %.6f\n",           \
                    __FILE__, __LINE__, #a, va_, #b, vb_, (double)(eps));                \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

std::string create_mock_model_dir() {
    char tmpl[] = "/tmp/mfa_v8_test_XXXXXX";
    char* dir = mkdtemp(tmpl);
    CHECK(dir != nullptr);
    auto write_tag = [&](const std::string& name, const char* tag4) {
        std::string p = std::string(dir) + "/" + name;
        int fd = open(p.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0600);
        CHECK(fd >= 0);
        if (fd >= 0) {
            ssize_t w = write(fd, tag4, 4);
            CHECK(w == 4);
            close(fd);
        }
    };
    write_tag("embedder_quantized.tflite", "EMB ");
    write_tag("per_layer_embedder_quantized.tflite", "PLE ");
    write_tag("auxiliary.tflite", "AUX ");
    write_tag("main.tflite", "MAIN");
    return std::string(dir);
}

void cleanup_mock_model_dir(const std::string& dir) {
    unlink((dir + "/embedder_quantized.tflite").c_str());
    unlink((dir + "/per_layer_embedder_quantized.tflite").c_str());
    unlink((dir + "/auxiliary.tflite").c_str());
    unlink((dir + "/main.tflite").c_str());
    rmdir(dir.c_str());
}

// Build a compact test vocabulary covering CJK text, periods, timestamps, commas,
// RAG citations, newlines, thinking tokens, and multi-char pieces with '[' and '|'.
enum TokId {
    TOK_PAD = 0,
    TOK_EOS = 1,
    TOK_NL = 2,
    TOK_THOUGHT = 3,
    TOK_CJK_10 = 4,     // 10 CJK chars (30 UTF-8 bytes)
    TOK_CJK_1 = 5,      // 1 CJK char (3 UTF-8 bytes)
    TOK_PERIOD_ZH = 6,  // "。"
    TOK_PERIOD_EN = 7,  // "."
    TOK_LBRACK = 8,     // "["
    TOK_RBRACK = 9,     // "]"
    TOK_COLON = 10,     // ":"
    TOK_COMMA = 11,     // ","
    TOK_COMMA_SP = 12,  // ", "
    TOK_PIPE = 13,      // "|"
    TOK_D12 = 14,       // "12"
    TOK_D34 = 15,       // "34"
    TOK_D15 = 16,       // "15"
    TOK_D20 = 17,       // "20"
    TOK_D99 = 18,       // "99" (invalid seconds >= 60!)
    TOK_M1 = 19,        // "M1"
    TOK_M2 = 20,        // "M2"
    TOK_SP_LBRACK_M1 = 21, // " [M1" (multi-char piece containing '[')
    TOK_SP_PIPE_SP = 22,   // " | " (multi-char piece containing '|')
    TOK_FULL_STAMP = 23,   // "[12:34]"
    TOK_COMMA_STAMP = 24,  // "[12:34, 15:20]"
    TOK_RAG_FULL = 25,     // "[M1 | 2026-12-03 | 12:34]"
    TOK_W_THE = 26,        // "the"
    TOK_W_QUICK = 27,      // "quick"
    TOK_W_BROWN = 28,      // "brown"
    TOK_W_FOX = 29,        // "fox"
    TOK_W_JUMPS = 30,      // "jumps"
    TOK_TITLE_WORD = 31,   // "會議摘要"
    TOK_SENT_BASE = 32,    // 32..39: 8 distinct 70-char Chinese sentences (>560c total)
};

std::vector<std::string> make_test_vocab() {
    std::vector<std::string> v(mock_litert::kVocab);
    v[TOK_PAD] = "";
    v[TOK_EOS] = "";
    v[TOK_NL] = "\n";
    v[TOK_THOUGHT] = "<|thought|>";
    v[TOK_CJK_10] = "會議討論重點結論報告";  // 10 Unicode code points (30 bytes)
    v[TOK_CJK_1] = "會";                     // 1 Unicode code point (3 bytes)
    v[TOK_PERIOD_ZH] = "。";
    v[TOK_PERIOD_EN] = ".";
    v[TOK_LBRACK] = "[";
    v[TOK_RBRACK] = "]";
    v[TOK_COLON] = ":";
    v[TOK_COMMA] = ",";
    v[TOK_COMMA_SP] = ", ";
    v[TOK_PIPE] = "|";
    v[TOK_D12] = "12";
    v[TOK_D34] = "34";
    v[TOK_D15] = "15";
    v[TOK_D20] = "20";
    v[TOK_D99] = "99";
    v[TOK_M1] = "M1";
    v[TOK_M2] = "M2";
    v[TOK_SP_LBRACK_M1] = " [M1";
    v[TOK_SP_PIPE_SP] = " | ";
    v[TOK_FULL_STAMP] = "[12:34]";
    v[TOK_COMMA_STAMP] = "[12:34, 15:20]";
    v[TOK_RAG_FULL] = "[M1 | 2026-12-03 | 12:34]";
    v[TOK_W_THE] = "the";
    v[TOK_W_QUICK] = "quick";
    v[TOK_W_BROWN] = "brown";
    v[TOK_W_FOX] = "fox";
    v[TOK_W_JUMPS] = "jumps";
    v[TOK_TITLE_WORD] = "會議摘要";
    for (int i = 0; i < 8; ++i) {
        std::string s = "第" + std::to_string(i + 1) + "項會議決議說明";
        for (int k = 0; k < 6; ++k) s += "會議討論重點結論報告";  // +60 chars -> ~70 chars
        v[TOK_SENT_BASE + i] = s;
    }
    return v;
}

// =============================================================================
// Test 1: KvCacheState unit tests (SWA-512 ring wrap, bounds checks, split_attn)
// =============================================================================

void test_kv_cache_state_and_swa_ring() {
    printf("[TEST] KvCacheState SWA-512 rewind, wrap state, bounds & split_attn mask\n");

    // 1a. Non-wrapped rewind (N = 200 < 512, TITLE = 35 tokens -> 235 -> rewind to 200).
    {
        mfa::KvCacheState st(4096, 512);
        st.record_write(0, 200);
        CHECK(st.kv_pos() == 200);
        CHECK(st.swa_write_ptr() == 200);
        CHECK(st.swa_wrap_count() == 0);

        st.record_write(200, 35);
        CHECK(st.kv_pos() == 235);
        CHECK(st.swa_write_ptr() == 235);

        std::string err;
        CHECK(st.rewind(200, &err));
        CHECK(st.kv_pos() == 200);
        CHECK(st.swa_write_ptr() == 200);
        CHECK(st.swa_wrap_count() == 0);
        CHECK(st.invalidated_swa_slot_count() == 35);
        for (int s = 0; s < 200; ++s) CHECK(st.swa_slot_owner(s) == s);
        for (int s = 200; s < 235; ++s) CHECK(st.swa_slot_owner(s) == -1);
    }

    // 1b. Wrapped SWA-512 rewind across boundary (N = 500, TITLE = 30 -> 530 -> rewind to 500).
    //     TITLE wrote slots 500..511 AND wrapped to slots 0..17!
    {
        mfa::KvCacheState st(4096, 512);
        st.record_write(0, 500);
        st.record_write(500, 30);
        CHECK(st.kv_pos() == 530);
        CHECK(st.swa_write_ptr() == 18);
        CHECK(st.swa_wrap_count() == 1);

        CHECK(st.rewind(500));
        CHECK(st.kv_pos() == 500);
        CHECK(st.swa_write_ptr() == 500);
        CHECK(st.swa_wrap_count() == 0);
        CHECK(st.invalidated_swa_slot_count() == 30);

        // Slots 500..511 and 0..17 must be invalidated (-1); slots 18..499 intact!
        for (int s = 0; s < 18; ++s) CHECK(st.swa_slot_owner(s) == -1);
        for (int s = 18; s < 500; ++s) CHECK(st.swa_slot_owner(s) == s);
        for (int s = 500; s < 512; ++s) CHECK(st.swa_slot_owner(s) == -1);

        // Sanitize local mask and verify stale slots are masked to -1e9f.
        std::vector<float> mask(512 + 1, 0.0f);
        st.sanitize_local_mask(mask.data(), 1, 512, 500);
        for (int s = 0; s < 18; ++s) CHECK(mask[s] < -50.0f);
        for (int s = 18; s < 500; ++s) CHECK(mask[s] == 0.0f);
        for (int s = 500; s < 512; ++s) CHECK(mask[s] < -50.0f);

        // Writing 30 fresh tokens at 500..529 clears all 30 invalidated slots cleanly.
        for (int i = 0; i < 30; ++i) st.record_write(500 + i, 1);
        CHECK(st.kv_pos() == 530);
        CHECK(st.invalidated_swa_slot_count() == 0);
        for (int s = 0; s < 18; ++s) CHECK(st.swa_slot_owner(s) == 512 + s);
        for (int s = 500; s < 512; ++s) CHECK(st.swa_slot_owner(s) == s);
    }

    // 1c. Invalid rewind bounds rejection (pos < 0, pos > current_kv_pos, delta >= swa_window).
    {
        mfa::KvCacheState st(4096, 512);
        st.record_write(0, 1200);
        std::string err;

        CHECK(!st.rewind(-1, &err));
        CHECK(!err.empty());
        CHECK(st.kv_pos() == 1200);

        err.clear();
        CHECK(!st.rewind(1201, &err));
        CHECK(!err.empty());
        CHECK(st.kv_pos() == 1200);

        // delta == 512 == swa_window -> MUST reject!
        err.clear();
        CHECK(!st.rewind(1200 - 512, &err));
        CHECK(!err.empty());
        CHECK(st.kv_pos() == 1200);

        // delta == 600 > swa_window -> MUST reject!
        err.clear();
        CHECK(!st.rewind(600, &err));
        CHECK(st.kv_pos() == 1200);

        // delta == 511 == swa_window - 1 -> boundary valid!
        err.clear();
        CHECK(st.rewind(1200 - 511, &err));
        CHECK(st.kv_pos() == 689);
        CHECK(st.swa_write_ptr() == 689 % 512);
        CHECK(st.swa_wrap_count() == 689 / 512);
    }

    // 1d. Verify split_attn custom op gives exact 0 weight to masked stale SWA slots.
    {
        const int KV = 1, R = 1, d = 16, T = 1, C = 512;
        std::vector<float> q(d, 1.0f);
        std::vector<int8_t> Kc((size_t)C * d, 0);
        std::vector<float> Ks(C, 0.1f);
        std::vector<int8_t> Vc((size_t)d * C, 0);
        std::vector<float> Vs(C, 0.1f);
        std::vector<float> sn(1, 0.0f);
        std::vector<float> vn(d, 0.0f);
        std::vector<float> mask(C + 1, 0.0f);
        std::vector<int32_t> meta = {KV, R, d, T, C, 0, 0};
        std::vector<float> out(d, 0.0f);

        // Put valid signal +1 in slot 100 and huge poison +127 in stale TITLE slot 88.
        for (int x = 0; x < d; ++x) {
            Kc[100 * d + x] = 10;
            Vc[x * C + 100] = 10;
            Kc[88 * d + x] = 127;
            Vc[x * C + 88] = 127;
        }
        Ks[88] = 10.0f;
        Vs[88] = 100.0f;  // Would completely dominate output if NOT masked!

        mfa::KvCacheState st(2048, 512);
        st.record_write(0, 600);
        st.record_write(600, 10);  // Overwrites slots 88..97
        CHECK(st.rewind(600));
        // Sanitize local mask: slots 88..97 become -1e9f.
        st.sanitize_local_mask(mask.data(), 1, C, 600);
        // Only leave slot 100 visible to isolate the exact check.
        for (int j = 0; j < C; ++j) if (j != 100 && j != 88) mask[j] = -1e9f;
        mask[C] = -1e9f;  // Mask new token too.
        CHECK(mask[88] < -50.0f);
        CHECK(mask[100] == 0.0f);

        LiteRtTensorBufferT bufs[9] = {
            {{reinterpret_cast<uint8_t*>(q.data()), reinterpret_cast<uint8_t*>(q.data()) + q.size() * 4}, q.size() * 4},
            {{reinterpret_cast<uint8_t*>(Kc.data()), reinterpret_cast<uint8_t*>(Kc.data()) + Kc.size()}, Kc.size()},
            {{reinterpret_cast<uint8_t*>(Ks.data()), reinterpret_cast<uint8_t*>(Ks.data()) + Ks.size() * 4}, Ks.size() * 4},
            {{reinterpret_cast<uint8_t*>(Vc.data()), reinterpret_cast<uint8_t*>(Vc.data()) + Vc.size()}, Vc.size()},
            {{reinterpret_cast<uint8_t*>(Vs.data()), reinterpret_cast<uint8_t*>(Vs.data()) + Vs.size() * 4}, Vs.size() * 4},
            {{reinterpret_cast<uint8_t*>(sn.data()), reinterpret_cast<uint8_t*>(sn.data()) + sn.size() * 4}, sn.size() * 4},
            {{reinterpret_cast<uint8_t*>(vn.data()), reinterpret_cast<uint8_t*>(vn.data()) + vn.size() * 4}, vn.size() * 4},
            {{reinterpret_cast<uint8_t*>(mask.data()), reinterpret_cast<uint8_t*>(mask.data()) + mask.size() * 4}, mask.size() * 4},
            {{reinterpret_cast<uint8_t*>(meta.data()), reinterpret_cast<uint8_t*>(meta.data()) + meta.size() * 4}, meta.size() * 4},
        };
        LiteRtTensorBuffer inputs[9];
        for (int i = 0; i < 9; ++i) inputs[i] = &bufs[i];
        LiteRtTensorBufferT obuf{std::vector<uint8_t>(out.size() * 4, 0), out.size() * 4};
        LiteRtTensorBuffer outp = &obuf;

        LiteRtCustomOpKernel k{};
        void* ud = nullptr;
        split_attn_kernel(1, &k, &ud);
        CHECK(k.Run(ud, 9, inputs, 1, &outp) == kLiteRtStatusOk);
        const float* o = reinterpret_cast<const float*>(obuf.storage.data());
        // Output should be exactly V[100] * Vs[100] = 10 * 0.1 = 1.0 (zero poison from slot 88!).
        for (int x = 0; x < d; ++x) CHECK_NEAR(o[x], 1.0f, 1e-4f);
    }
}

// =============================================================================
// Test 2: End-to-End mfa::Engine Hot-KV Rewind (Prefill -> TITLE -> Rewind -> BRIEF)
// =============================================================================

void test_engine_hot_kv_rewind_e2e() {
    printf("[TEST] mfa::Engine end-to-end prefill -> TITLE -> rewind_kv_pos -> SUMMARY_BRIEF_500\n");
    const std::string dir = create_mock_model_dir();
    mock_litert::g_stats = mock_litert::RuntimeStats{};

    {
        mfa::Engine eng(dir, dir + "/main.tflite", 0, 2, "", 0);
        eng.set_vocab_pieces(make_test_vocab());
        eng.set_stops({TOK_EOS});

        CHECK(eng.context() == mock_litert::kGlobalC);
        CHECK(eng.swa_window() == mock_litert::kLocalC);
        CHECK(eng.kv_pos() == 0);

        // Step 1: Prefill Shared Transcript [0..N) once with N = 600 (> SWA-512!).
        const int N = 600;
        std::vector<int> shared_transcript(N, TOK_CJK_1);
        shared_transcript[0] = 2;  // <bos>

        mfa::Stats st_prefill;
        auto pre_out = eng.generate(shared_transcript, /*max_new=*/0, 0.f, 1, 1.f, 0, nullptr, &st_prefill);
        CHECK(pre_out.empty());
        CHECK(st_prefill.prefilled == N);
        CHECK(st_prefill.reused == 0);
        CHECK(eng.kv_pos() == N);

        const int cp = eng.fork_kv_pos();
        CHECK(cp == N);
        const int kv_allocs_before = mock_litert::g_stats.kv_buffer_allocs;
        const size_t kv_bytes_before = mock_litert::g_stats.kv_buffer_bytes;
        const int total_allocs_before = mock_litert::g_stats.total_buffer_allocs;

        // Step 2: Decode TITLE first (<= 35 tokens, stops cleanly on '\n' at step 8).
        int title_steps = 0;
        mock_litert::g_stats.logit_fn = [&](int, int, float* L, int) {
            ++title_steps;
            L[title_steps == 8 ? TOK_NL : TOK_TITLE_WORD] = 10.0f;
        };

        mfa::GenerateConfig title_cfg;
        title_cfg.mode = mfa::TaskMode::TITLE;
        title_cfg.max_new = 100;  // Should be capped by title_max_tokens=35 and stop on '\n' at 8.
        title_cfg.title_max_tokens = 35;
        title_cfg.title_stop_on_newline = true;
        title_cfg.eos_token_id = TOK_EOS;

        mfa::Stats st_title;
        std::vector<int> title_suffix = {TOK_TITLE_WORD};
        auto title_out = eng.generate_suffix(title_suffix, title_cfg, nullptr, &st_title);
        CHECK(title_out.size() == 8);
        CHECK(title_out.back() == TOK_NL);
        CHECK(st_title.reused == N);
        CHECK(st_title.prefilled == 0);
        CHECK(st_title.reason == "stop");
        CHECK(eng.kv_pos() == N + 8);
        // Verify 0 kB extra KV RAM allocated during TITLE!
        CHECK(mock_litert::g_stats.kv_buffer_allocs == kv_allocs_before);
        CHECK(mock_litert::g_stats.kv_buffer_bytes == kv_bytes_before);

        // Step 3: Validate rewind bounds errors before valid rewind.
        std::string err;
        CHECK(!eng.rewind_kv_pos(-1, &err));
        CHECK(!eng.rewind_kv_pos(N + 9, &err));
        CHECK(eng.kv_pos() == N + 8);

        // Step 4: Rewind kv_pos -> N (0 kB extra KV RAM!).
        CHECK(eng.rewind_kv_pos(cp, &err));
        CHECK(eng.kv_pos() == N);
        CHECK(eng.kv_state().swa_write_ptr() == N % mock_litert::kLocalC);
        CHECK(eng.kv_state().swa_wrap_count() == N / mock_litert::kLocalC);
        CHECK(eng.kv_state().invalidated_swa_slot_count() == 0);  // fork_kv_pos snapshot restored (Carbon P1-2)
        CHECK(mock_litert::g_stats.kv_buffer_allocs == kv_allocs_before);
        CHECK(mock_litert::g_stats.kv_buffer_bytes == kv_bytes_before);
        CHECK(mock_litert::g_stats.total_buffer_allocs == total_allocs_before);

        // Also test C API wrapper mfa_kv_pos / mfa_swa_window / mfa_rewind_kv_pos.
        CHECK(mfa_kv_pos(&eng) == N);
        CHECK(mfa_swa_window(&eng) == mock_litert::kLocalC);
        CHECK(mfa_rewind_kv_pos(&eng, N) == 1);
        CHECK(mfa_rewind_kv_pos(&eng, N + 1) == 0);

        // Step 5: Decode SUMMARY_BRIEF_500 immediately from pos = N without re-prefilling!
        const int prefill_calls_before = mock_litert::g_stats.prefill_lm_calls;
        int brief_step = 0;
        bool checked_first_mask = false;
        mock_litert::g_stats.logit_fn = [&](int ts, int, float* L, int) {
            ++brief_step;
            if (brief_step == 1) {
                CHECK(ts == N);
                // fork snapshot restored SWA bit-for-bit: TITLE-overwritten slots 88..95 are intact again (0.0)
                for (int s = 88; s < 96; ++s) {
                    CHECK(mock_litert::g_stats.last_decode_mask_local[s] == 0.0f);
                }
                // Check that valid pre-N ring slots remain visible (0.0).
                CHECK(mock_litert::g_stats.last_decode_mask_local[87] == 0.0f);
                CHECK(mock_litert::g_stats.last_decode_mask_local[96] == 0.0f);
                // Check that ALL stale global slots >= N are masked (< -50)!
                for (int j = N; j < N + 16; ++j) {
                    CHECK(mock_litert::g_stats.last_decode_mask_global[j] < -50.0f);
                }
                checked_first_mask = true;
            }
            L[brief_step == 5 ? TOK_EOS : TOK_CJK_10] = 10.0f;
        };

        mfa::GenerateConfig brief_cfg;
        brief_cfg.mode = mfa::TaskMode::SUMMARY_BRIEF_500;
        brief_cfg.max_new = 32;
        brief_cfg.eos_token_id = TOK_EOS;

        mfa::Stats st_brief;
        std::vector<int> brief_suffix = {TOK_CJK_1};
        auto brief_out = eng.generate_suffix(brief_suffix, brief_cfg, nullptr, &st_brief);
        CHECK(checked_first_mask);
        CHECK(brief_out.size() == 5);
        CHECK(brief_out.back() == TOK_EOS);
        CHECK(st_brief.reused == N);
        CHECK(st_brief.prefilled == 0);
        CHECK(mock_litert::g_stats.prefill_lm_calls == prefill_calls_before);
        CHECK(mock_litert::g_stats.kv_buffer_allocs == kv_allocs_before);

        // Step 6: Verify TITLE hard <= 35 token limit when neither '\n' nor <eos> occurs.
        CHECK(eng.rewind_kv_pos(N));
        mock_litert::g_stats.logit_fn = [&](int, int, float* L, int) {
            L[TOK_TITLE_WORD] = 10.0f;
        };
        mfa::GenerateConfig title_cap_cfg;
        title_cap_cfg.mode = mfa::TaskMode::TITLE;
        title_cap_cfg.max_new = 100;
        title_cap_cfg.title_max_tokens = 35;
        mfa::Stats st_cap;
        auto cap_out = eng.generate_suffix(title_suffix, title_cap_cfg, nullptr, &st_cap);
        CHECK(cap_out.size() == 35);
        CHECK(st_cap.reason == "length");
        CHECK(eng.kv_pos() == N + 35);
        CHECK(eng.rewind_kv_pos(N));  // 35 < 512 -> rewind still succeeds cleanly!
    }

    cleanup_mock_model_dir(dir);
}

// =============================================================================
// Test 3: Mode-Scoped Output Guards ([446, 488] Period-EOS Ramp & <=6 Timestamp FSM)
// =============================================================================

void test_mode_scoped_brief_guards() {
    printf("[TEST] Mode-scoped [446, 488] period-EOS ramp, <=6 timestamp FSM & enable_thinking\n");
    const mfa::VocabTable vt(make_test_vocab());

    // 3a. Verify UTF-8 codepoint count (10 CJK chars = 30 UTF-8 bytes -> 10 code points).
    CHECK(mfa::utf8_codepoint_count(vt.piece(TOK_CJK_10)) == 10);
    CHECK(mfa::utf8_codepoint_count(vt.piece(TOK_PERIOD_ZH)) == 1);
    CHECK(mfa::ends_with_sentence_period("結論 [12:34]。"));
    CHECK(mfa::ends_with_sentence_period("Done [12:34]. "));
    CHECK(!mfa::ends_with_sentence_period("結論 [12:34]"));
    CHECK(!mfa::ends_with_sentence_period("結論進行中"));

    // 3b. [446, 488] Period-EOS logit ramp in SUMMARY_BRIEF_500 vs OFF in TITLE and RAG_QA.
    auto run_ramp_check = [&](mfa::TaskMode mode) {
        mfa::GenerateConfig cfg;
        cfg.mode = mode;
        cfg.eos_token_id = TOK_EOS;
        cfg.enable_thinking = false;
        cfg.thought_token_ids = {TOK_THOUGHT};

        mfa::OutputGuard guard;
        guard.reset(cfg, vt);

        // Emit 44 * 10 + 4 * 1 = 444 CJK chars + "。" = 445 chars.
        for (int i = 0; i < 44; ++i) guard.on_token(TOK_CJK_10, vt);
        for (int i = 0; i < 4; ++i) guard.on_token(TOK_CJK_1, vt);
        guard.on_token(TOK_PERIOD_ZH, vt);
        CHECK(guard.c_live() == 445);

        std::vector<float> logits(mock_litert::kVocab, 1.0f);
        guard.apply_logits(logits.data(), mock_litert::kVocab, vt);
        // At 445 (< 446): 0 boost in ALL modes.
        CHECK_NEAR(logits[TOK_EOS] - 1.0f, 0.0f, 1e-6f);
        // enable_thinking=False masks TOK_THOUGHT in all modes.
        CHECK(std::isinf(logits[TOK_THOUGHT]) && logits[TOK_THOUGHT] < 0.0f);

        // Emit 1 more CJK char (446, NOT at period -> mid-sentence!).
        guard.on_token(TOK_CJK_1, vt);
        CHECK(guard.c_live() == 446);
        std::fill(logits.begin(), logits.end(), 1.0f);
        guard.apply_logits(logits.data(), mock_litert::kVocab, vt);
        CHECK_NEAR(logits[TOK_EOS] - 1.0f, 0.0f, 1e-6f);  // Mid-sentence: no EOS boost!

        // Emit period at 447 (inside [446, 488]).
        guard.on_token(TOK_PERIOD_ZH, vt);
        CHECK(guard.c_live() == 447);
        std::fill(logits.begin(), logits.end(), 1.0f);
        guard.apply_logits(logits.data(), mock_litert::kVocab, vt);
        const float delta_447 = logits[TOK_EOS] - 1.0f;

        // Emit 20 more CJK chars + period -> 468 (midpoint of [446, 488]).
        guard.on_token(TOK_CJK_10, vt);
        guard.on_token(TOK_CJK_10, vt);
        guard.on_token(TOK_PERIOD_ZH, vt);
        CHECK(guard.c_live() == 468);
        std::fill(logits.begin(), logits.end(), 1.0f);
        guard.apply_logits(logits.data(), mock_litert::kVocab, vt);
        const float delta_468 = logits[TOK_EOS] - 1.0f;

        // Emit 19 more CJK chars + period -> 488 (top of [446, 488]).
        guard.on_token(TOK_CJK_10, vt);
        for (int i = 0; i < 9; ++i) guard.on_token(TOK_CJK_1, vt);
        guard.on_token(TOK_PERIOD_ZH, vt);
        CHECK(guard.c_live() == 488);
        std::fill(logits.begin(), logits.end(), 1.0f);
        guard.apply_logits(logits.data(), mock_litert::kVocab, vt);
        const float delta_488 = logits[TOK_EOS] - 1.0f;

        // Emit 100 more CJK chars + period -> 589 (> 500c!).
        for (int i = 0; i < 10; ++i) guard.on_token(TOK_CJK_10, vt);
        guard.on_token(TOK_PERIOD_ZH, vt);
        CHECK(guard.c_live() == 589);
        std::fill(logits.begin(), logits.end(), 1.0f);
        guard.apply_logits(logits.data(), mock_litert::kVocab, vt);
        const float delta_589 = logits[TOK_EOS] - 1.0f;

        if (mode == mfa::TaskMode::SUMMARY_BRIEF_500) {
            CHECK(delta_447 > 0.0f);
            CHECK(delta_468 > delta_447);
            CHECK(delta_488 > delta_468);
            CHECK_NEAR(delta_488, cfg.brief_guard.ramp_max_boost, 1e-4f);
            CHECK(delta_589 >= cfg.brief_guard.ramp_max_boost);
        } else {
            // TITLE and RAG_QA: STRICTLY 0.0 logit delta at every c_live (even > 500c)!
            CHECK_NEAR(delta_447, 0.0f, 1e-6f);
            CHECK_NEAR(delta_468, 0.0f, 1e-6f);
            CHECK_NEAR(delta_488, 0.0f, 1e-6f);
            CHECK_NEAR(delta_589, 0.0f, 1e-6f);
        }
    };
    run_ramp_check(mfa::TaskMode::SUMMARY_BRIEF_500);
    run_ramp_check(mfa::TaskMode::TITLE);
    run_ramp_check(mfa::TaskMode::RAG_QA);

    // 3c. <= 6-stamp / non-comma [mm:ss] Timestamp FSM in SUMMARY_BRIEF_500.
    {
        mfa::GenerateConfig cfg;
        cfg.mode = mfa::TaskMode::SUMMARY_BRIEF_500;
        cfg.eos_token_id = TOK_EOS;
        mfa::OutputGuard guard;
        guard.reset(cfg, vt);

        // From OUTSIDE: comma-chained "[12:34, 15:20]" and RAG "[M1 | 2026-12-03 | 12:34]" MUST be masked!
        std::vector<float> logits(mock_litert::kVocab, 2.0f);
        guard.apply_logits(logits.data(), mock_litert::kVocab, vt);
        CHECK(std::isinf(logits[TOK_COMMA_STAMP]) && logits[TOK_COMMA_STAMP] < 0.0f);
        CHECK(std::isinf(logits[TOK_RAG_FULL]) && logits[TOK_RAG_FULL] < 0.0f);
        CHECK(std::isinf(logits[TOK_SP_LBRACK_M1]) && logits[TOK_SP_LBRACK_M1] < 0.0f);
        CHECK_NEAR(logits[TOK_LBRACK], 2.0f, 1e-6f);
        CHECK_NEAR(logits[TOK_FULL_STAMP], 2.0f, 1e-6f);

        // Step inside a bracket: "[" -> "12" -> ":" -> "34" -> MUST ONLY allow "]" (forbid ",", ", ", "|", "15")!
        guard.on_token(TOK_LBRACK, vt);
        CHECK(guard.timestamp_fsm().in_bracket());
        std::fill(logits.begin(), logits.end(), 2.0f);
        guard.apply_logits(logits.data(), mock_litert::kVocab, vt);
        CHECK_NEAR(logits[TOK_D12], 2.0f, 1e-6f);
        CHECK(std::isinf(logits[TOK_M1]) && logits[TOK_M1] < 0.0f);
        CHECK(std::isinf(logits[TOK_COLON]) && logits[TOK_COLON] < 0.0f);

        guard.on_token(TOK_D12, vt);
        guard.on_token(TOK_COLON, vt);
        std::fill(logits.begin(), logits.end(), 2.0f);
        guard.apply_logits(logits.data(), mock_litert::kVocab, vt);
        CHECK_NEAR(logits[TOK_D34], 2.0f, 1e-6f);
        // Invalid seconds "99" (>= 60) must be masked!
        CHECK(std::isinf(logits[TOK_D99]) && logits[TOK_D99] < 0.0f);

        guard.on_token(TOK_D34, vt);
        std::fill(logits.begin(), logits.end(), 2.0f);
        guard.apply_logits(logits.data(), mock_litert::kVocab, vt);
        CHECK_NEAR(logits[TOK_RBRACK], 2.0f, 1e-6f);
        // Non-comma invariant: ",", ", ", "|", "15" MUST be masked at IN_BRACKET_CLOSE!
        CHECK(std::isinf(logits[TOK_COMMA]) && logits[TOK_COMMA] < 0.0f);
        CHECK(std::isinf(logits[TOK_COMMA_SP]) && logits[TOK_COMMA_SP] < 0.0f);
        CHECK(std::isinf(logits[TOK_PIPE]) && logits[TOK_PIPE] < 0.0f);
        CHECK(std::isinf(logits[TOK_D15]) && logits[TOK_D15] < 0.0f);

        guard.on_token(TOK_RBRACK, vt);
        CHECK(!guard.timestamp_fsm().in_bracket());
        CHECK(guard.timestamp_fsm().stamp_count() == 1);

        // Emit 5 more complete stamps -> total 6 stamps.
        for (int s = 0; s < 5; ++s) {
            guard.on_token(TOK_CJK_10, vt);
            guard.on_token(TOK_FULL_STAMP, vt);
        }
        CHECK(guard.timestamp_fsm().stamp_count() == 6);

        // After 6 stamps, ANY 7th stamp opener ("[" or "[12:34]") MUST be masked to -inf!
        std::fill(logits.begin(), logits.end(), 2.0f);
        guard.apply_logits(logits.data(), mock_litert::kVocab, vt);
        CHECK(std::isinf(logits[TOK_LBRACK]) && logits[TOK_LBRACK] < 0.0f);
        CHECK(std::isinf(logits[TOK_FULL_STAMP]) && logits[TOK_FULL_STAMP] < 0.0f);
        // Normal text & period remain completely untouched!
        CHECK_NEAR(logits[TOK_CJK_10], 2.0f, 1e-6f);
        CHECK_NEAR(logits[TOK_PERIOD_ZH], 2.0f, 1e-6f);
    }

    // 3d. Timestamp FSM completely OFF (0 logit delta) in TITLE and RAG_QA — even after 10 citations!
    for (mfa::TaskMode mode : {mfa::TaskMode::TITLE, mfa::TaskMode::RAG_QA}) {
        mfa::GenerateConfig cfg;
        cfg.mode = mode;
        cfg.eos_token_id = TOK_EOS;
        mfa::OutputGuard guard;
        guard.reset(cfg, vt);

        // Emit 10 RAG multi-citations like [M1 | 2026-12-03 | 12:34] + comma stamps.
        for (int i = 0; i < 10; ++i) {
            guard.on_token(TOK_RAG_FULL, vt);
            guard.on_token(TOK_COMMA_STAMP, vt);
        }
        // Also simulate mid-bracket state: "[" -> "M1" -> "|"
        guard.on_token(TOK_LBRACK, vt);
        guard.on_token(TOK_M1, vt);

        std::vector<float> logits(mock_litert::kVocab, 3.0f);
        guard.apply_logits(logits.data(), mock_litert::kVocab, vt);
        for (int id = 0; id < mock_litert::kVocab; ++id) {
            CHECK_NEAR(logits[id], 3.0f, 1e-6f);
        }
    }

    // 3e. Prompt framing alignment (enable_thinking=False, non_conversational_header=True).
    {
        mfa::GenerateConfig def_cfg;
        CHECK(def_cfg.enable_thinking == false);
        CHECK(def_cfg.non_conversational_header == true);

        auto pf_brief = mfa::make_prompt_framing(mfa::TaskMode::SUMMARY_BRIEF_500, false, true);
        CHECK(!pf_brief.enable_thinking);
        CHECK(pf_brief.non_conversational_header);
        CHECK(pf_brief.mode_tag == "SUMMARY_BRIEF_500");

        auto pf_rag = mfa::make_prompt_framing(mfa::TaskMode::RAG_QA, false, true);
        CHECK(pf_rag.mode_tag == "RAG_QA");

        // When enable_thinking == true, thought_token_ids are NOT masked.
        mfa::GenerateConfig think_cfg;
        think_cfg.mode = mfa::TaskMode::RAG_QA;
        think_cfg.enable_thinking = true;
        think_cfg.thought_token_ids = {TOK_THOUGHT};
        mfa::OutputGuard guard;
        guard.reset(think_cfg, vt);
        std::vector<float> logits(mock_litert::kVocab, 1.0f);
        guard.apply_logits(logits.data(), mock_litert::kVocab, vt);
        CHECK_NEAR(logits[TOK_THOUGHT], 1.0f, 1e-6f);
    }

    // 3f. End-to-end Engine SUMMARY_BRIEF_500 decode: verifies period-EOS ramp triggers
    //     clean EOS stop after '。' in [446, 488] AND FSM blocks 7th stamp & comma-chained stamp.
    {
        const std::string dir = create_mock_model_dir();
        mock_litert::g_stats = mock_litert::RuntimeStats{};
        {
            mfa::Engine eng(dir, dir + "/main.tflite", 0, 2, "", 0);
            eng.set_vocab_pieces(make_test_vocab());
            eng.set_stops({TOK_EOS});

            int step_i = 0;
            mock_litert::g_stats.logit_fn = [&](int, int, float* L, int) {
                ++step_i;
                // First 6 stamps interspersed with 70-char sentences (6 * 70 = 420 chars + 6*7 = 462 chars).
                // On step 13 (after 6 stamps), model prefers TOK_COMMA_STAMP (10.0) and TOK_FULL_STAMP (9.0)
                // over TOK_PERIOD_ZH (5.0) — FSM must mask BOTH forbidden stamps so TOK_PERIOD_ZH wins!
                // On step 14 (right after '。' at c_live ~463 inside [446, 488]), model gives TOK_CJK_10 = 5.0
                // and TOK_EOS = 0.0; ramp boost at c_live=463 (~10.6) pushes TOK_EOS > 5.0 -> clean EOS stop!
                if (step_i <= 12) {
                    const int s = (step_i - 1) / 2;
                    if (step_i % 2 == 1) L[TOK_SENT_BASE + s] = 10.0f;
                    else L[TOK_FULL_STAMP] = 10.0f;
                } else if (step_i == 13) {
                    L[TOK_COMMA_STAMP] = 12.0f;  // Forbidden by non-comma FSM
                    L[TOK_FULL_STAMP] = 11.0f;   // Forbidden 7th stamp by <=6 FSM
                    L[TOK_LBRACK] = 10.0f;       // Forbidden 7th stamp opener
                    L[TOK_PERIOD_ZH] = 5.0f;     // Allowed!
                } else {
                    L[TOK_CJK_10] = 5.0f;
                    L[TOK_EOS] = 0.0f;           // Ramp boost pushes TOK_EOS past 5.0!
                }
            };

            mfa::GenerateConfig cfg;
            cfg.mode = mfa::TaskMode::SUMMARY_BRIEF_500;
            cfg.max_new = 40;
            cfg.eos_token_id = TOK_EOS;

            mfa::Stats st;
            auto out = eng.generate({2, TOK_CJK_1}, cfg, nullptr, &st);
            CHECK(out.size() == 14);
            CHECK(out[12] == TOK_PERIOD_ZH);  // FSM blocked 7th stamp & comma stamp!
            CHECK(out[13] == TOK_EOS);        // Period-EOS ramp triggered clean stop in [446, 488]!
            CHECK(st.reason == "stop");
        }
        cleanup_mock_model_dir(dir);
    }
}

// =============================================================================
// Test 4: '[' and '|' DRY Sequence-Breakers
// =============================================================================

void test_dry_citation_sequence_breakers() {
    printf("[TEST] '[' and '|' DRY sequence-breakers (standalone & multi-char tokenizer pieces)\n");
    const mfa::VocabTable vt(make_test_vocab());

    // 4a. Baseline: repeated non-breaker prose DOES incur exact DRY penalty.
    {
        mfa::DryConfig cfg;
        cfg.multiplier = 0.8f;
        cfg.base = 1.75f;
        cfg.allowed_length = 2;

        mfa::DryPenalty dry;
        dry.configure(cfg, vt, mfa::TaskMode::RAG_QA);

        // Verify '[' and '|' (both standalone and multi-char pieces) are recognized as breakers.
        CHECK(dry.is_breaker(TOK_LBRACK));
        CHECK(dry.is_breaker(TOK_PIPE));
        CHECK(dry.is_breaker(TOK_SP_LBRACK_M1));
        CHECK(dry.is_breaker(TOK_SP_PIPE_SP));
        CHECK(dry.is_breaker(TOK_RAG_FULL));
        CHECK(!dry.is_breaker(TOK_W_THE));
        CHECK(!dry.is_breaker(TOK_M1));

        // History: "the quick brown fox jumps" ... "the quick brown fox" -> predicting "jumps"
        // Match length = 4 ("the", "quick", "brown", "fox") >= allowed_length (2).
        std::vector<int> hist = {
            TOK_W_THE, TOK_W_QUICK, TOK_W_BROWN, TOK_W_FOX, TOK_W_JUMPS,
            TOK_CJK_1,
            TOK_W_THE, TOK_W_QUICK, TOK_W_BROWN, TOK_W_FOX,
        };
        std::vector<float> logits(mock_litert::kVocab, 5.0f);
        const int penalized = dry.apply(logits.data(), mock_litert::kVocab, hist);
        CHECK(penalized == 1);
        const float expected_pen = 0.8f * std::pow(1.75f, 4.0f - 2.0f);
        CHECK_NEAR(5.0f - logits[TOK_W_JUMPS], expected_pen, 1e-5f);
    }

    // 4b. Structured citations with standalone '[' and '|':
    //     [M1 | 12:34] ... [M2 | 15:20] ... [M1 | 12:34] -> ZERO DRY penalty across citations!
    {
        mfa::DryConfig cfg;
        cfg.multiplier = 0.8f;
        cfg.base = 1.75f;
        cfg.allowed_length = 2;
        // Explicitly omit ':' to prove '[' and '|' alone break the sequence across citations!
        cfg.sequence_breakers = {"\n", "[", "|"};

        mfa::DryPenalty dry;
        dry.configure(cfg, vt, mfa::TaskMode::RAG_QA);

        // Repeat citation pattern: "[", "M1", "|", "12", ":", "34", "]"
        std::vector<int> hist = {
            TOK_CJK_10, TOK_LBRACK, TOK_M1, TOK_PIPE, TOK_D12, TOK_COLON, TOK_D34, TOK_RBRACK,
            TOK_CJK_10, TOK_LBRACK, TOK_M2, TOK_PIPE, TOK_D15, TOK_COLON, TOK_D20, TOK_RBRACK,
            TOK_CJK_10, TOK_LBRACK,
        };

        // Step right after "[": breaker resets tracking -> 0 penalty on M1 / M2!
        std::vector<float> logits(mock_litert::kVocab, 5.0f);
        CHECK(dry.apply(logits.data(), mock_litert::kVocab, hist) == 0);
        CHECK_NEAR(logits[TOK_M1], 5.0f, 1e-6f);
        CHECK_NEAR(logits[TOK_M2], 5.0f, 1e-6f);

        // Step after "[", "M1": previous token before M1 is '[' (breaker), so match_len=1 < 2 -> 0 penalty!
        hist.push_back(TOK_M1);
        std::fill(logits.begin(), logits.end(), 5.0f);
        CHECK(dry.apply(logits.data(), mock_litert::kVocab, hist) == 0);
        CHECK_NEAR(logits[TOK_PIPE], 5.0f, 1e-6f);

        // Step after "[", "M1", "|": '|' is a breaker -> 0 penalty on "12" / "15"!
        hist.push_back(TOK_PIPE);
        std::fill(logits.begin(), logits.end(), 5.0f);
        CHECK(dry.apply(logits.data(), mock_litert::kVocab, hist) == 0);
        CHECK_NEAR(logits[TOK_D12], 5.0f, 1e-6f);
        CHECK_NEAR(logits[TOK_D15], 5.0f, 1e-6f);

        // Step after "[", "M1", "|", "12": previous token before "12" is '|' (breaker), match_len=1 < 2 -> 0 penalty!
        hist.push_back(TOK_D12);
        std::fill(logits.begin(), logits.end(), 5.0f);
        CHECK(dry.apply(logits.data(), mock_litert::kVocab, hist) == 0);
        CHECK_NEAR(logits[TOK_COLON], 5.0f, 1e-6f);
    }

    // 4c. Multi-char tokenizer pieces containing '[' or '|' (" [M1", " | "): ZERO DRY penalty!
    {
        mfa::DryConfig cfg;
        cfg.multiplier = 0.8f;
        cfg.base = 1.75f;
        cfg.allowed_length = 2;
        cfg.sequence_breakers = {"\n", "[", "|"};
        cfg.match_substring = true;

        mfa::DryPenalty dry;
        dry.configure(cfg, vt, mfa::TaskMode::RAG_QA);

        std::vector<int> hist = {
            TOK_CJK_10, TOK_SP_LBRACK_M1, TOK_SP_PIPE_SP, TOK_D12, TOK_COLON, TOK_D34, TOK_RBRACK,
            TOK_CJK_10, TOK_SP_LBRACK_M1,
        };
        std::vector<float> logits(mock_litert::kVocab, 5.0f);
        CHECK(dry.apply(logits.data(), mock_litert::kVocab, hist) == 0);
        CHECK_NEAR(logits[TOK_SP_PIPE_SP], 5.0f, 1e-6f);

        hist.push_back(TOK_SP_PIPE_SP);
        std::fill(logits.begin(), logits.end(), 5.0f);
        CHECK(dry.apply(logits.data(), mock_litert::kVocab, hist) == 0);
        CHECK_NEAR(logits[TOK_D12], 5.0f, 1e-6f);
    }

    // 4d. Control comparison: WITHOUT '[' and '|', repeated citations WOULD incur DRY penalty!
    {
        mfa::DryConfig cfg;
        cfg.multiplier = 0.8f;
        cfg.base = 1.75f;
        cfg.allowed_length = 2;
        cfg.sequence_breakers = {"\n"};  // Deliberately remove '[' and '|'
        cfg.ensure_citation_breakers_in_rag = false;

        mfa::DryPenalty dry;
        dry.configure(cfg, vt, mfa::TaskMode::SUMMARY_BRIEF_500);
        CHECK(!dry.is_breaker(TOK_LBRACK));
        CHECK(!dry.is_breaker(TOK_PIPE));

        std::vector<int> hist = {
            TOK_CJK_10, TOK_LBRACK, TOK_M1, TOK_PIPE, TOK_D12, TOK_RBRACK,
            TOK_CJK_10, TOK_LBRACK, TOK_M1, TOK_PIPE,
        };
        std::vector<float> logits(mock_litert::kVocab, 5.0f);
        const int penalized = dry.apply(logits.data(), mock_litert::kVocab, hist);
        CHECK(penalized >= 1);
        CHECK(logits[TOK_D12] < 5.0f);  // Penalized when '[' and '|' are NOT breakers!

        // Now enable RAG_QA default citation breaker guarantee -> automatically adds '[' and '|' -> 0 penalty!
        cfg.ensure_citation_breakers_in_rag = true;
        dry.configure(cfg, vt, mfa::TaskMode::RAG_QA);
        CHECK(dry.is_breaker(TOK_LBRACK));
        CHECK(dry.is_breaker(TOK_PIPE));
        std::fill(logits.begin(), logits.end(), 5.0f);
        CHECK(dry.apply(logits.data(), mock_litert::kVocab, hist) == 0);
        CHECK_NEAR(logits[TOK_D12], 5.0f, 1e-6f);
    }

    // 4e. End-to-end Engine RAG_QA decode (> 500c + > 6 multi-citations + DRY active):
    //     verifies neither period-EOS ramp, nor <=6 FSM, nor DRY truncates or alters citations!
    {
        const std::string dir = create_mock_model_dir();
        mock_litert::g_stats = mock_litert::RuntimeStats{};
        {
            mfa::Engine eng(dir, dir + "/main.tflite", 0, 2, "", 0);
            eng.set_vocab_pieces(make_test_vocab());
            eng.set_stops({TOK_EOS});

            // Scripted RAG response: > 560 chars with 8 structured citations [M1 | 12:34] / [M2 | 15:20].
            std::vector<int> scripted;
            for (int c = 0; c < 8; ++c) {
                scripted.push_back(TOK_SENT_BASE + c);  // Distinct ~70-char sentence (>560c total)
                scripted.push_back(TOK_LBRACK);
                scripted.push_back(c % 2 == 0 ? TOK_M1 : TOK_M2);
                scripted.push_back(TOK_PIPE);
                scripted.push_back(c % 2 == 0 ? TOK_D12 : TOK_D15);
                scripted.push_back(TOK_COLON);
                scripted.push_back(c % 2 == 0 ? TOK_D34 : TOK_D20);
                scripted.push_back(TOK_RBRACK);
                scripted.push_back(TOK_PERIOD_ZH);
            }
            scripted.push_back(TOK_EOS);

            size_t idx = 0;
            mock_litert::g_stats.logit_fn = [&](int, int, float* L, int) {
                // Give scripted token a tiny margin (+0.2) over TOK_EOS (0.0) and TOK_PAD (0.0),
                // so ANY unwanted DRY penalty or period-EOS boost would flip greedy argmax!
                const int want = idx < scripted.size() ? scripted[idx++] : TOK_EOS;
                L[want] = 0.2f;
            };

            mfa::GenerateConfig rag_cfg;
            rag_cfg.mode = mfa::TaskMode::RAG_QA;
            rag_cfg.max_new = static_cast<int>(scripted.size()) + 5;
            rag_cfg.eos_token_id = TOK_EOS;
            rag_cfg.dry.multiplier = 0.8f;
            rag_cfg.dry.base = 1.75f;
            rag_cfg.dry.allowed_length = 2;

            mfa::Stats st;
            auto out = eng.generate({2, TOK_CJK_1}, rag_cfg, nullptr, &st);
            CHECK(out == scripted);
            CHECK(st.reason == "stop");
        }
        cleanup_mock_model_dir(dir);
    }
}

// =============================================================================
// Test 5: SWA-512 Prefix KV-Reuse Safety Guard & Opt-In MFA_SWA_SNAPS Snapshots
// =============================================================================

std::vector<uint8_t> read_live_swa_blob() {
    size_t total = 0;
    for (int b = 0; b < 4; ++b) {
        if (mock_litert::g_stats.swa_bufs[b]) total += mock_litert::g_stats.swa_bufs[b]->size;
    }
    std::vector<uint8_t> out(total);
    size_t off = 0;
    for (int b = 0; b < 4; ++b) {
        if (!mock_litert::g_stats.swa_bufs[b]) continue;
        memcpy(out.data() + off, mock_litert::g_stats.swa_bufs[b]->storage.data(),
               mock_litert::g_stats.swa_bufs[b]->size);
        off += mock_litert::g_stats.swa_bufs[b]->size;
    }
    return out;
}

struct ScopedEnv {
    std::string name;
    bool had_old = false;
    std::string old_val;
    ScopedEnv(const char* k, const char* v) : name(k) {
        if (const char* cur = getenv(k)) {
            had_old = true;
            old_val = cur;
        }
        if (v) setenv(k, v, 1);
        else unsetenv(k);
    }
    ~ScopedEnv() {
        if (had_old) setenv(name.c_str(), old_val.c_str(), 1);
        else unsetenv(name.c_str());
    }
};

std::vector<int> make_seq(int n, int salt) {
    std::vector<int> ids(static_cast<size_t>(n));
    ids[0] = 2;  // <bos>
    for (int i = 1; i < n; ++i) ids[i] = 4 + ((i * 7 + salt) % 30);
    return ids;
}

void test_swa512_prefix_reuse_and_snapshots() {
    printf("[TEST] SWA-512 prefix KV-reuse guard (MFA_SWA_SNAPS=0) & opt-in snapshots (MFA_SWA_SNAPS=4)\n");
    const std::string dir = create_mock_model_dir();

    // Expected SWA-only blob size in mock split8 graph:
    //   kv_cache_k_0: 2 * 512 * 16 * 1 = 16384 B
    //   kv_scale_k_0: 2 * 512 * 4      =  4096 B
    //   kv_cache_v_0: 2 * 16 * 512 * 1 = 16384 B
    //   kv_scale_v_0: 2 * 512 * 4      =  4096 B
    //   Total = 40960 B (0 global bytes!).
    const size_t kExpectedSwaSnapBytes =
        2 * (size_t)mock_litert::kKV * mock_litert::kLocalC * mock_litert::kDim +
        2 * (size_t)mock_litert::kKV * mock_litert::kLocalC * sizeof(float);

    // 5a. MFA_SWA_SNAPS=0 (default): 0 snapshot allocation, safe clamp to 0 on wrapped rewind,
    //     preserved append reuse (reuse >= fed.size()-1), preserved short-prefix reuse (fed.size() <= C_swa).
    {
        ScopedEnv e_snaps("MFA_SWA_SNAPS", nullptr);
        ScopedEnv e_noreuse("MFA_NO_REUSE", nullptr);
        mock_litert::g_stats = mock_litert::RuntimeStats{};

        mfa::Engine eng(dir, dir + "/main.tflite", 0, 2, "", 0);
        eng.set_stops({TOK_EOS});
        CHECK(eng.swa_snap_count() == 0);
        CHECK(eng.swa_snap_bytes() == 0);

        // Short-prefix reuse (fed.size() = 300 <= 512): rewind to 200 is SAFE and preserved!
        auto p300 = make_seq(300, 1);
        mfa::Stats st;
        eng.generate(p300, /*max_new=*/0, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(st.reused == 0);
        CHECK(st.prefilled == 300);
        CHECK(eng.swa_snap_count() == 0);
        CHECK(eng.swa_snap_bytes() == 0);

        auto p300_b = p300;
        for (int i = 200; i < 300; ++i) p300_b[i] = 4 + ((i + 13) % 30);
        p300_b[200] = (p300[200] == TOK_M1) ? TOK_M2 : TOK_M1;
        eng.generate(p300_b, /*max_new=*/0, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(st.reused == 200);
        CHECK(st.prefilled == 100);

        // Exact boundary fed.size() == C_swa (512): rewind to 256 is SAFE (no wrap occurred yet)!
        auto p512 = make_seq(512, 2);
        eng.generate(p512, /*max_new=*/0, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(eng.kv_pos() == 512);
        auto p512_b = p512;
        p512_b[256] = (p512[256] == TOK_M1) ? TOK_M2 : TOK_M1;
        eng.generate(p512_b, /*max_new=*/0, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(st.reused == 256);
        CHECK(st.prefilled == 256);

        // Abl1 (512 + 35 = 547 > 512): next request shares 512 tokens -> MUST clamp to 0!
        mock_litert::g_stats.logit_fn = [](int, int, float* L, int) { L[TOK_TITLE_WORD] = 10.0f; };
        auto p513 = make_seq(513, 3);  // prefill 512 + decode 35 -> fed.size() = 547
        auto gen1 = eng.generate(p513, /*max_new=*/35, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(gen1.size() == 35);
        CHECK(eng.kv_pos() == 547);
        CHECK(eng.swa_snap_count() == 0);
        CHECK(eng.swa_snap_bytes() == 0);

        auto p513_fork = p513;
        p513_fork[512] = (p513[512] == TOK_M1) ? TOK_M2 : TOK_M1;
        p513_fork.push_back(TOK_CJK_1);  // length 514, shares 512 (< 547 - 1)
        eng.generate(p513_fork, /*max_new=*/0, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(st.reused == 0);
        CHECK(st.prefilled == 514);
        CHECK(eng.kv_state().invalidated_swa_slot_count() == 0);

        // Abl3 (600 + 35 = 635 > 512): next request shares 600 -> MUST clamp to 0 (both generate & prefill_prefix)!
        auto p601 = make_seq(601, 4);
        eng.generate(p601, /*max_new=*/35, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(eng.kv_pos() == 635);
        auto p601_fork = p601;
        p601_fork[600] = (p601[600] == TOK_M1) ? TOK_M2 : TOK_M1;
        p601_fork.push_back(TOK_CJK_1);
        const int pre_reuse = eng.prefill_prefix(p601_fork);
        CHECK(pre_reuse == 0);
        CHECK(eng.kv_pos() == 601);

        // Abl2a/b multi-turn append (fed.size() = 790 > 512):
        //   reuse == 790 (exact append) AND reuse == 789 (fed.size() - 1) MUST be preserved!
        auto p790 = make_seq(790, 5);
        eng.generate(p790, /*max_new=*/0, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(eng.kv_pos() == 790);

        // Abl2a: exact append (reuse == 790 == fed.size())
        auto p820 = p790;
        for (int i = 0; i < 30; ++i) p820.push_back(TOK_CJK_1);
        eng.generate(p820, /*max_new=*/0, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(st.reused == 790);
        CHECK(st.prefilled == 30);
        CHECK(eng.kv_pos() == 820);

        // Abl2b: reuse == fed.size() - 1 (819 of 820)
        auto p820_last = p820;
        p820_last[819] = (p820[819] == TOK_M1) ? TOK_M2 : TOK_M1;
        p820_last.push_back(TOK_CJK_1);
        eng.generate(p820_last, /*max_new=*/0, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(st.reused == 819);
        CHECK(st.prefilled == 2);
        CHECK(eng.swa_snap_count() == 0);
        CHECK(eng.swa_snap_bytes() == 0);
    }

    // 5b. MFA_SWA_SNAPS=4: aligned C_swa snapshot save/restore, bitwise SWA buffer restoration,
    //     Abl3 (35/600) reuse=512, Abl5 (TITLE -> BRIEF -> RAG) multi-way fork + snap preservation
    //     & >reuse invalidation, step_split 512-crossing snap, MFA_NO_REUSE=1 & agree() full reset.
    {
        ScopedEnv e_snaps("MFA_SWA_SNAPS", "4");
        ScopedEnv e_noreuse("MFA_NO_REUSE", nullptr);
        mock_litert::g_stats = mock_litert::RuntimeStats{};

        mfa::Engine eng(dir, dir + "/main.tflite", 0, 2, "", 0);
        eng.set_stops({TOK_EOS});
        mock_litert::g_stats.logit_fn = [](int, int, float* L, int) { L[TOK_TITLE_WORD] = 10.0f; };

        // Abl3 (35/600): prefill 600 (saves aligned snap at 512), decode 35 (fed=635).
        // Capture ground-truth SWA-512 bytes right at pos=512 via prefill-only first!
        auto shared600 = make_seq(600, 11);
        std::vector<int> shared512(shared600.begin(), shared600.begin() + 512);
        mfa::Stats st;
        eng.generate(shared512, /*max_new=*/0, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(eng.kv_pos() == 512);
        CHECK(eng.swa_snap_count() == 1);
        CHECK(eng.swa_snap_bytes() == kExpectedSwaSnapBytes);
        const std::vector<uint8_t> gt_swa_512 = read_live_swa_blob();

        // Extend to 601 and decode 35 TITLE tokens -> fed.size() = 635 (overwrites slots 0..122!).
        auto req1 = shared600;
        req1.push_back(TOK_TITLE_WORD);
        eng.generate(req1, /*max_new=*/35, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(st.reused == 512);
        CHECK(eng.kv_pos() == 635);
        const std::vector<uint8_t> dirty_swa_635 = read_live_swa_blob();
        CHECK(dirty_swa_635 != gt_swa_512);  // Proves SWA ring was physically overwritten!

        // Req2 shares 600 tokens + different suffix: MUST restore snap 512 bit-for-bit!
        std::vector<uint8_t> observed_first_prefill_swa;
        mock_litert::g_stats.on_main_run = [&](const std::string& key, const std::vector<uint8_t>& blob) {
            if (key == "prefill_64" && observed_first_prefill_swa.empty()) {
                observed_first_prefill_swa = blob;
            }
        };
        auto req2 = shared600;
        req2.push_back(TOK_CJK_10);
        eng.generate(req2, /*max_new=*/5, 0.f, 1, 1.f, 0, nullptr, &st);
        mock_litert::g_stats.on_main_run = nullptr;
        CHECK(st.reused == 512);
        CHECK(st.prefilled == 88);
        CHECK(eng.kv_state().invalidated_swa_slot_count() == 0);
        CHECK(observed_first_prefill_swa == gt_swa_512);  // Bitwise SWA-512 restoration verified!
        CHECK(eng.swa_snap_count() == 1);                 // Snap 512 preserved!

        // Abl5 multi-way fork (TITLE -> BRIEF -> RAG) on shared prefix of 1540 tokens
        // (aligned snaps at 512, 1024, 1536 -> 3 snaps).
        auto shared1540 = make_seq(1540, 22);
        std::vector<int> shared1536(shared1540.begin(), shared1540.begin() + 1536);
        eng.generate(shared1536, /*max_new=*/0, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(eng.kv_pos() == 1536);
        CHECK(eng.swa_snap_count() == 3);
        CHECK(eng.swa_snap_bytes() == 3 * kExpectedSwaSnapBytes);
        const std::vector<uint8_t> gt_swa_1536 = read_live_swa_blob();

        // Branch 1 (TITLE): shared1540 + TITLE suffix + 35 decode tokens -> kv_pos = 1575.
        auto br_title = shared1540;
        br_title.push_back(TOK_TITLE_WORD);
        eng.generate(br_title, /*max_new=*/35, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(st.reused == 1536);
        CHECK(eng.kv_pos() == 1575);

        // Branch 2 (BRIEF): shared1540 + BRIEF suffix + 60 decode tokens -> restores 1536 bit-for-bit!
        observed_first_prefill_swa.clear();
        mock_litert::g_stats.on_main_run = [&](const std::string& key, const std::vector<uint8_t>& blob) {
            if (key == "prefill_64" && observed_first_prefill_swa.empty()) {
                observed_first_prefill_swa = blob;
            }
        };
        auto br_brief = shared1540;
        br_brief.push_back(TOK_CJK_10);
        eng.generate(br_brief, /*max_new=*/60, 0.f, 1, 1.f, 0, nullptr, &st);
        mock_litert::g_stats.on_main_run = nullptr;
        CHECK(st.reused == 1536);
        CHECK(st.prefilled == 4);
        CHECK(observed_first_prefill_swa == gt_swa_1536);
        CHECK(eng.swa_snap_count() == 3);  // 512, 1024, 1536 ALL preserved!

        // Branch 3 (RAG): shared1540 + RAG suffix -> restores 1536 AGAIN bit-for-bit!
        observed_first_prefill_swa.clear();
        mock_litert::g_stats.on_main_run = [&](const std::string& key, const std::vector<uint8_t>& blob) {
            if (key == "prefill_64" && observed_first_prefill_swa.empty()) {
                observed_first_prefill_swa = blob;
            }
        };
        auto br_rag = shared1540;
        br_rag.push_back(TOK_RAG_FULL);
        eng.generate(br_rag, /*max_new=*/10, 0.f, 1, 1.f, 0, nullptr, &st);
        mock_litert::g_stats.on_main_run = nullptr;
        CHECK(st.reused == 1536);
        CHECK(st.prefilled == 4);
        CHECK(observed_first_prefill_swa == gt_swa_1536);
        CHECK(eng.swa_snap_count() == 3);

        // Verify snaps > reuse are invalidated while snaps <= reuse are preserved:
        // Fork at 1030 -> restores 1024 and invalidates 1536 (leaving 512, 1024 -> count == 2).
        std::vector<int> br_mid(shared1540.begin(), shared1540.begin() + 1030);
        br_mid.push_back(TOK_M2);
        br_mid.push_back(TOK_M1);
        eng.generate(br_mid, /*max_new=*/5, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(st.reused == 1024);
        CHECK(eng.swa_snap_count() == 2);

        // Verify MFA_NO_REUSE=1 does a full reset and clears all snapshots!
        {
            ScopedEnv e_no("MFA_NO_REUSE", "1");
            auto small = make_seq(128, 33);
            eng.generate(small, /*max_new=*/0, 0.f, 1, 1.f, 0, nullptr, &st);
            CHECK(st.reused == 0);
            CHECK(st.prefilled == 128);
            CHECK(eng.swa_snap_count() == 0);
            CHECK(eng.swa_snap_bytes() == 0);
        }

        // Verify step_split saves snapshot when decode crosses pos == 512 (prompt len 512, max_new > 0):
        auto p512_dec = make_seq(512, 44);
        eng.generate(p512_dec, /*max_new=*/10, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(eng.kv_pos() == 521);
        CHECK(eng.swa_snap_count() == 1);  // Saved at pos=512 during first decode step!
        auto p512_fork = p512_dec;
        p512_fork.push_back(TOK_M2);
        p512_fork.push_back(TOK_M1);
        // Shares all 512 tokens (512 < 521 - 1), should reuse snap 512!
        eng.generate(p512_fork, /*max_new=*/0, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(st.reused == 512);
        CHECK(st.prefilled == 2);

        // Verify Engine::agree() clears prior snapshots cleanly before running!
        auto ag_prompt = make_seq(16, 55);
        mock_litert::g_stats.logit_fn = [](int, int, float* L, int) { L[TOK_CJK_1] = 10.0f; };
        const int hits = eng.agree(ag_prompt, {TOK_CJK_1, TOK_CJK_1, TOK_CJK_1});
        CHECK(hits == 3);
        CHECK(eng.swa_snap_count() == 0);
    }

    // 5c. Explicit hot-KV rewind path (fork_kv_pos / rewind_kv_pos / generate_suffix) with MFA_SWA_SNAPS=4:
    //     - fork_kv_pos() snapshots SWA-512 at the explicit anchor N=600
    //     - rewind_kv_pos(600) restores SWA-512 bit-for-bit with 0 invalidated SWA slots
    //     - Even when BRIEF generates 550 tokens (delta=550 >= 512!), rewind_kv_pos(600) SUCCEEDS
    //       cleanly via the anchor snapshot and restores SWA-512 bit-for-bit for RAG!
    {
        ScopedEnv e_snaps("MFA_SWA_SNAPS", "4");
        ScopedEnv e_noreuse("MFA_NO_REUSE", nullptr);
        mock_litert::g_stats = mock_litert::RuntimeStats{};

        mfa::Engine eng(dir, dir + "/main.tflite", 0, 2, "", 0);
        eng.set_vocab_pieces(make_test_vocab());
        eng.set_stops({TOK_EOS});

        const int N = 600;
        auto shared = make_seq(N, 77);
        mfa::Stats st;
        eng.generate(shared, /*max_new=*/0, 0.f, 1, 1.f, 0, nullptr, &st);
        CHECK(eng.kv_pos() == N);
        CHECK(eng.swa_snap_count() == 1);  // Aligned snap at 512.

        // Capture anchor at N=600: saves SWA-512 snapshot at 600!
        const int cp = eng.fork_kv_pos();
        CHECK(cp == N);
        CHECK(eng.swa_snap_count() == 2);  // Snaps at 512 and 600.
        const std::vector<uint8_t> gt_swa_600 = read_live_swa_blob();

        // Run TITLE suffix (20 tokens -> kv_pos = 620).
        mock_litert::g_stats.logit_fn = [](int, int, float* L, int) { L[TOK_TITLE_WORD] = 10.0f; };
        mfa::GenerateConfig title_cfg;
        title_cfg.mode = mfa::TaskMode::TITLE;
        title_cfg.max_new = 20;
        title_cfg.title_max_tokens = 20;
        eng.generate_suffix({TOK_TITLE_WORD}, title_cfg, nullptr, &st);
        CHECK(eng.kv_pos() == N + 20);
        CHECK(read_live_swa_blob() != gt_swa_600);

        // Bounds checks still reject invalid targets!
        std::string err;
        CHECK(!eng.rewind_kv_pos(-1, &err));
        CHECK(!err.empty());
        err.clear();
        CHECK(!eng.rewind_kv_pos(N + 21, &err));
        CHECK(!err.empty());

        // Rewind to anchor 600: restores SWA-512 bit-for-bit with 0 invalidated slots!
        CHECK(eng.rewind_kv_pos(cp, &err));
        CHECK(eng.kv_pos() == N);
        CHECK(eng.kv_state().invalidated_swa_slot_count() == 0);
        CHECK(eng.swa_snap_count() == 2);  // Snaps 512 and 600 preserved!
        CHECK(read_live_swa_blob() == gt_swa_600);

        // Run BRIEF suffix generating 550 tokens (delta = 550 >= 512! Crosses 1024 and overwrites entire ring!).
        mock_litert::g_stats.logit_fn = [](int, int, float* L, int) { L[TOK_CJK_1] = 10.0f; };
        mfa::GenerateConfig brief_cfg;
        brief_cfg.mode = mfa::TaskMode::RAG_QA;  // No length cap so we generate all 550 tokens cleanly
        brief_cfg.max_new = 550;
        brief_cfg.eos_token_id = TOK_EOS;
        auto brief_out = eng.generate_suffix({TOK_CJK_10}, brief_cfg, nullptr, &st);
        CHECK(brief_out.size() == 550);
        CHECK(st.reused == N);
        CHECK(eng.kv_pos() == N + 550);
        CHECK(eng.swa_snap_count() == 3);  // 512, 600, 1024!
        CHECK(read_live_swa_blob() != gt_swa_600);

        // Rewind from 1150 -> 600 (delta = 550 >= 512!): SUCCEEDS via anchor snapshot 600,
        // invalidates snap 1024, restores SWA-512 bit-for-bit, 0 invalidated SWA slots!
        CHECK(eng.rewind_kv_pos(cp, &err));
        CHECK(eng.kv_pos() == N);
        CHECK(eng.kv_state().invalidated_swa_slot_count() == 0);
        CHECK(eng.swa_snap_count() == 2);  // 1024 invalidated, 512 & 600 preserved!
        CHECK(read_live_swa_blob() == gt_swa_600);

        // Verify RAG suffix immediately sees exact restored SWA-512 cache and 0 masked local slots!
        std::vector<uint8_t> rag_first_swa;
        bool checked_rag_masks = false;
        mock_litert::g_stats.on_main_run = [&](const std::string& key, const std::vector<uint8_t>& blob) {
            if (key == "decode" && rag_first_swa.empty()) rag_first_swa = blob;
        };
        int rag_step = 0;
        mock_litert::g_stats.logit_fn = [&](int ts, int, float* L, int) {
            ++rag_step;
            if (rag_step == 1) {
                CHECK(ts == N);
                // All 512 SWA slots are intact (0 invalidated slots masked out)!
                for (int s = 0; s < mock_litert::kLocalC; ++s) {
                    CHECK(mock_litert::g_stats.last_decode_mask_local[s] == 0.0f);
                }
                // Stale global columns >= N are STILL masked (< -50) because high_water_pos is preserved!
                for (int j = N; j < N + 32; ++j) {
                    CHECK(mock_litert::g_stats.last_decode_mask_global[j] < -50.0f);
                }
                checked_rag_masks = true;
            }
            L[rag_step == 3 ? TOK_EOS : TOK_RAG_FULL] = 10.0f;
        };
        mfa::GenerateConfig rag_cfg;
        rag_cfg.mode = mfa::TaskMode::RAG_QA;
        rag_cfg.max_new = 10;
        rag_cfg.eos_token_id = TOK_EOS;
        auto rag_out = eng.generate_suffix({TOK_RAG_FULL}, rag_cfg, nullptr, &st);
        mock_litert::g_stats.on_main_run = nullptr;
        CHECK(checked_rag_masks);
        CHECK(rag_first_swa == gt_swa_600);
        CHECK(rag_out.size() == 3);
        CHECK(st.reused == N);
        CHECK(st.prefilled == 0);
    }

    cleanup_mock_model_dir(dir);
}

}  // namespace

// =============================================================================
// dry_mfa_v3 parity unit tests: statutory DRY breakers + BriefStructGuard v3
// (heading cap, frame-clone stop, [446, 488] stripped-char EOS ramp / hard stop, 5-CJK blocker).
// Bit-exact parity against the Python reference is checked by parity/guard_v3_parity.py.
// =============================================================================
namespace v3t {
enum : int {
    PAD = 0, EOS = 1, PERIOD = 2, NL = 3, H2SP = 4, H2 = 5, HASH = 6, SPHASH = 7, NLHASH = 8,
    DI = 9, TIAO = 10, ZHI = 11, YI = 12, ER = 13, GONG = 14, SI = 15, FA = 16, XIU = 17, ZHENG = 18,
    CAO = 19, AN = 20, LONG7 = 21, TONG4 = 22, COMMA = 23, TITLE_T = 24, CITE = 25,
    B0 = 26, B1 = 27, B2 = 28, CJK10 = 29, CJK1 = 30, ASCII_A = 31, N = 32
};

struct Vocab {
    mfa::VocabTable vt;
    Vocab() {
        std::vector<std::string> p(N), t(N);
        std::vector<uint8_t> f(N, 0);
        auto set = [&](int id, const char* piece) { p[id] = piece; t[id] = piece; };
        set(PAD, "<pad>"); f[PAD] = 1; t[PAD] = "";
        set(EOS, "<eos>"); f[EOS] = 1; t[EOS] = "";
        set(PERIOD, "。"); set(NL, "\n"); set(H2SP, "## "); set(H2, "##"); set(HASH, "#"); set(SPHASH, " #");
        set(NLHASH, "\n#"); set(DI, "第"); set(TIAO, "條"); set(ZHI, "之"); set(YI, "一"); set(ER, "二");
        set(GONG, "公"); set(SI, "司"); set(FA, "法"); set(XIU, "修"); set(ZHENG, "正"); set(CAO, "草");
        set(AN, "案"); set(LONG7, "公司法修正草案"); set(TONG4, "審查通過"); set(COMMA, "，");
        set(TITLE_T, "標題"); set(CITE, "[12:34]");
        const char* bytes[3] = {"\xE5", "\x85", "\xAC"};  // "公" = E5 85 AC
        for (int i = 0; i < 3; ++i) {
            p[B0 + i] = "\xEF\xBF\xBD";  // single-token decode of a lone byte
            t[B0 + i] = bytes[i];
            f[B0 + i] = 2;
        }
        set(CJK10, "天地玄黃宇宙洪荒日月"); set(CJK1, "天"); set(ASCII_A, "a");
        vt.set_pieces(p);
        vt.set_text_pieces(t, f);
    }
};

mfa::GenerateConfig cfg_for(mfa::TaskMode mode, bool dry_on = true) {
    mfa::GenerateConfig c = mfa::make_brief500_v3_config(EOS);
    c.mode = mode;
    if (!dry_on) c.dry.multiplier = 0.0;
    return c;
}

std::vector<float> run(const mfa::GenerateConfig& cfg, const mfa::VocabTable& vt, const std::vector<int>& hist) {
    mfa::OutputGuard g;
    g.reset(cfg, vt);
    for (int id : hist) g.on_token(id, vt);
    std::vector<float> lg(N, 1.0f);
    g.apply_logits(lg.data(), N, vt);
    return lg;
}

void rep(std::vector<int>& h, int tok, int n) { for (int i = 0; i < n; ++i) h.push_back(tok); }

bool unchanged(const std::vector<float>& lg) {
    for (float v : lg) if (v != 1.0f) return false;
    return true;
}
bool all_blocked_except_eos(const std::vector<float>& lg, float eos_val) {
    for (int i = 0; i < N; ++i) {
        if (i == EOS ? lg[i] != eos_val : lg[i] != -1e9f) return false;
    }
    return true;
}
}  // namespace v3t

void test_brief_v3_guards() {
    printf("[TEST] dry_mfa_v3 port: statutory DRY breakers, heading cap, frame-clone, EOS ramp, 5-CJK blocker\n");
    using namespace v3t;
    const Vocab V;
    const mfa::VocabTable& vt = V.vt;
    const auto BR = mfa::TaskMode::SUMMARY_BRIEF_500;

    // ---- text model + stripped length (strip_citations_and_format) ----------------------------
    CHECK(mfa::decode_token_text({B0, B1, B2}, vt) == U"公");
    CHECK(mfa::decode_token_text({B0, PAD, B1, EOS, B2}, vt) == U"公");  // specials dropped before byte runs fuse
    CHECK(mfa::decode_token_text({B0, B1}, vt) == std::u32string(2, U'�'));  // 1 U+FFFD per invalid byte
    CHECK(mfa::decode_token_text({GONG, PAD, SI}, vt) == U"公司");
    CHECK(mfa::strip_citations_len(U"## 標題 [12:34]\n正文 內容") == 6);
    CHECK(mfa::strip_citations_len(U"審查［1:02, 3:04］完成 [1:05:09]") == 4);
    CHECK(mfa::strip_citations_len(U"[abc] [12:3]") == 11);   // not citations -> kept (whitespace removed)
    CHECK(mfa::strip_citations_len(U"第　一　條") == 3);
    CHECK(mfa::strip_citations_len(U"x [١:٠٢] y") == 2);  // Arabic-Indic digits are \d
    CHECK(mfa::strip_citations_len(U"### 三級\n## 二級 內文") == 9);  // only '## ' headings lose their marker
    CHECK(mfa::strip_citations_len(U"") == 0);

    // ---- 1. [446, 488] stripped-char EOS ramp, +18 tail, >= 496 hard stop -----------------------
    {
        std::vector<int> h;
        rep(h, CJK10, 44); rep(h, CJK1, 4); h.push_back(PERIOD);  // 445
        auto lg = run(cfg_for(BR), vt, h);
        CHECK(lg[EOS] == 1.0f);                                    // < 446: nothing
        rep(h, CJK1, 1); h.push_back(PERIOD);                      // 447
        lg = run(cfg_for(BR), vt, h);
        CHECK(lg[EOS] == 1.0f + static_cast<float>(14.0 * (447 - 446) / 42.0));
        rep(h, CJK10, 2); h.push_back(PERIOD);                     // 468
        lg = run(cfg_for(BR), vt, h);
        CHECK(lg[EOS] == 1.0f + static_cast<float>(14.0 * (468 - 446) / 42.0));
        rep(h, CJK10, 1); rep(h, CJK1, 9); h.push_back(PERIOD);    // 488
        lg = run(cfg_for(BR), vt, h);
        CHECK(lg[EOS] == 1.0f + 14.0f);
        rep(h, CJK1, 3); h.push_back(PERIOD);                      // 492 -> +18
        lg = run(cfg_for(BR), vt, h);
        CHECK(lg[EOS] == 1.0f + 18.0f);
        rep(h, CJK1, 3); h.push_back(PERIOD);                      // 496 -> forced EOS
        lg = run(cfg_for(BR), vt, h);
        CHECK(all_blocked_except_eos(lg, 1e4f));

        // Mid-sentence (no boundary): no boost, even inside the window.
        std::vector<int> m; rep(m, CJK10, 44); rep(m, CJK1, 6);    // 446 chars, ends mid-sentence
        CHECK(run(cfg_for(BR), vt, m)[EOS] == 1.0f);
        // Newline counts as a boundary (460 stripped chars + '\n').
        std::vector<int> n; rep(n, CJK10, 46); n.push_back(NL);
        CHECK(run(cfg_for(BR), vt, n)[EOS] == 1.0f + static_cast<float>(14.0 * (460 - 446) / 42.0));
        // Citations are stripped from the budget: 460 chars + a timestamp bracket token stay at 460.
        std::vector<int> c; rep(c, CJK10, 46); c.push_back(CITE); c.push_back(PERIOD);  // 461
        CHECK(run(cfg_for(BR), vt, c)[EOS] == 1.0f + static_cast<float>(14.0 * (461 - 446) / 42.0));
        // Legacy ramp / FSM are OFF in the v3 preset (reference has neither): pure v3 numbers above.
        CHECK(!cfg_for(BR).brief_guard.enable_period_eos_ramp && !cfg_for(BR).brief_guard.enable_timestamp_fsm);
    }

    // ---- 2. BriefStructGuard heading cap (max_h2 = 3) -----------------------------------------
    {
        std::vector<int> h2 = {H2SP, TITLE_T, NL, GONG, NL, H2SP, TITLE_T, NL, GONG, NL};  // 2 headings
        auto lg = run(cfg_for(BR, false), vt, h2);
        CHECK(unchanged(lg));
        std::vector<int> h3 = h2;
        for (int t : {H2SP, TITLE_T, NL}) h3.push_back(t);                                   // 3rd heading + '\n'
        lg = run(cfg_for(BR, false), vt, h3);
        CHECK(lg[H2SP] == -1e9f && lg[H2] == -1e9f && lg[NLHASH] == -1e9f);                // unconditional
        CHECK(lg[HASH] == -1e9f && lg[SPHASH] == -1e9f);                                   // line start ('\n' last)
        CHECK(lg[GONG] == 1.0f && lg[TITLE_T] == 1.0f && lg[EOS] == 1.0f);                 // others untouched
        h3.push_back(GONG);                                                                  // mid-line
        lg = run(cfg_for(BR, false), vt, h3);
        CHECK(lg[H2SP] == -1e9f && lg[H2] == -1e9f && lg[NLHASH] == -1e9f);
        CHECK(lg[HASH] == 1.0f && lg[SPHASH] == 1.0f);                                     // '#' alone is fine mid-line
    }

    // ---- 3. Frame-clone EOS stop ----------------------------------------------------------------
    {
        const std::vector<int> line = {LONG7, TONG4, PERIOD, NL};
        std::vector<int> h = {H2SP, TITLE_T, NL};
        for (int k = 0; k < 2; ++k) h.insert(h.end(), line.begin(), line.end());
        CHECK(unchanged(run(cfg_for(BR, false), vt, h)));                                    // only 2 clones
        h.insert(h.end(), line.begin(), line.end());
        CHECK(all_blocked_except_eos(run(cfg_for(BR, false), vt, h), 0.0f));                 // 3 -> EOS only
        std::vector<int> d = {H2SP, TITLE_T, NL, LONG7, TONG4, PERIOD, NL, LONG7, TONG4, PERIOD, NL,
                              LONG7, AN, PERIOD, NL};                                         // 3rd differs
        CHECK(!all_blocked_except_eos(run(cfg_for(BR, false), vt, d), 0.0f));
        // A '## ' heading resets the open section.
        std::vector<int> r = {LONG7, TONG4, PERIOD, NL, LONG7, TONG4, PERIOD, NL, H2SP, TITLE_T, NL,
                              LONG7, TONG4, PERIOD, NL};
        CHECK(!all_blocked_except_eos(run(cfg_for(BR, false), vt, r), 0.0f));
    }

    // ---- 4. Statutory-numeral DRY breakers (BRIEF_500 only) -----------------------------------
    {
        const std::vector<int> h = {ZHI, YI, GONG, ZHI, YI};   // "之一 公 之一": legacy DRY penalizes 公
        mfa::GenerateConfig legacy = cfg_for(BR);
        legacy.dry.brief_v3_breakers = false;
        legacy.brief_guard.v3.enabled = false;
        CHECK(run(legacy, vt, h)[GONG] == 1.0f - static_cast<float>(0.8 * std::pow(1.75, 0.0)));
        CHECK(run(cfg_for(BR), vt, h)[GONG] == 1.0f);          // v3 breakers: 之 / 一 reset the match
        // Non-numeral repetition is still penalized (exponent grows with the match length).
        const std::vector<int> r = {GONG, SI, FA, XIU, GONG, SI, FA};
        mfa::GenerateConfig d = cfg_for(BR); d.brief_guard.v3.enabled = false;
        CHECK(run(d, vt, r)[XIU] == 1.0f - static_cast<float>(0.8 * std::pow(1.75, 3 - 2)));
        // TITLE / RAG_QA keep their own breaker list even when the v3 flag is set.
        for (auto m : {mfa::TaskMode::TITLE, mfa::TaskMode::RAG_QA}) {
            CHECK(run(cfg_for(m), vt, h)[GONG] == 1.0f - static_cast<float>(0.8 * std::pow(1.75, 0.0)));
        }
    }

    // ---- 5. Intra-sentence duplicate 5-CJK blocker ---------------------------------------------
    {
        // 公司法修正草案 ， 公司法修  -> next '正' / the 7-CJK token would repeat "公司法修正".
        const std::vector<int> h = {GONG, SI, FA, XIU, ZHENG, CAO, AN, COMMA, GONG, SI, FA, XIU};
        auto lg = run(cfg_for(BR, false), vt, h);
        CHECK(lg[ZHENG] == 1.0f - 15.0f);
        CHECK(lg[LONG7] == 1.0f - 15.0f);                       // contains a seen 5-gram internally
        CHECK(lg[XIU] == 1.0f && lg[CJK10] == 1.0f && lg[EOS] == 1.0f);
        // Sentence boundary resets the window: "...案。公司法修" has < 5 CJK in the open sentence.
        std::vector<int> b = {GONG, SI, FA, XIU, ZHENG, CAO, AN, PERIOD, GONG, SI, FA, XIU};
        CHECK(unchanged(run(cfg_for(BR, false), vt, b)));
        // Statutory spans are exempt: "第二條之一 第二條之" repeats nothing penalizable.
        const std::vector<int> s = {DI, ER, TIAO, ZHI, YI, DI, ER, TIAO, ZHI};
        CHECK(unchanged(run(cfg_for(BR, false), vt, s)));
        // ... and a trailing partial statute "第三百" (here 第 二) is exempt as well.
        const std::vector<int> p = {XIU, ZHENG, CAO, AN, DI, ER};
        CHECK(unchanged(run(cfg_for(BR, false), vt, p)));
    }

    // ---- 6. Strict mode isolation: TITLE and RAG_QA see none of the v3 behaviours --------------
    {
        std::vector<int> ramp; rep(ramp, CJK10, 44); rep(ramp, CJK1, 4); ramp.push_back(PERIOD);
        rep(ramp, CJK1, 1); ramp.push_back(PERIOD);
        std::vector<int> fl = ramp; rep(fl, CJK10, 5);                                       // >= 496
        std::vector<int> hd = {H2SP, TITLE_T, NL, H2SP, TITLE_T, NL, H2SP, TITLE_T, NL};
        std::vector<int> cl = {LONG7, TONG4, PERIOD, NL, LONG7, TONG4, PERIOD, NL, LONG7, TONG4, PERIOD, NL};
        std::vector<int> du = {GONG, SI, FA, XIU, ZHENG, CAO, AN, COMMA, GONG, SI, FA, XIU};
        for (auto m : {mfa::TaskMode::TITLE, mfa::TaskMode::RAG_QA}) {
            for (const auto* hist : {&ramp, &fl, &hd, &cl, &du}) {
                // DRY off: the only remaining candidate for a logit change is the v3 guard.
                CHECK(unchanged(run(cfg_for(m, false), vt, *hist)));
            }
        }
        // Same histories in BRIEF_500 do trigger the guard (sanity: the isolation test is not vacuous).
        CHECK(!unchanged(run(cfg_for(BR, false), vt, ramp)));
        CHECK(all_blocked_except_eos(run(cfg_for(BR, false), vt, fl), 1e4f));
        CHECK(!unchanged(run(cfg_for(BR, false), vt, hd)));
        CHECK(!unchanged(run(cfg_for(BR, false), vt, du)));
        // Default-constructed config (legacy behaviour): v3 OFF => untouched in BRIEF_500 too.
        mfa::GenerateConfig legacy; legacy.mode = BR; legacy.eos_token_id = EOS;
        CHECK(unchanged(run(legacy, vt, fl)));
    }
}

void test_p1_regressions() {
    printf("[TEST] P1 regressions: step() rewind refusal (delta>=swa), v3 vocab precondition, record_write negatives\n");
    // OutputGuard::reset must throw for v3 without text pieces / empty vocab, pass with both.
    {
        auto cfg = mfa::make_brief500_v3_config(1);
        mfa::VocabTable pieces_only(std::vector<std::string>{"a", "b"});
        CHECK(!pieces_only.has_text_pieces());
        bool threw = false;
        try { mfa::OutputGuard g; g.reset(cfg, pieces_only); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
        mfa::VocabTable empty_vt;
        threw = false;
        try { mfa::OutputGuard g; g.reset(cfg, empty_vt); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
        pieces_only.set_text_pieces({"a", "b"}, {0, 0});
        CHECK(pieces_only.has_text_pieces());
        threw = false;
        try { mfa::OutputGuard g; g.reset(cfg, pieces_only); } catch (...) { threw = true; }
        CHECK(!threw);
        // Non-v3 modes unaffected by empty vocab.
        auto cfg2 = cfg; cfg2.brief_guard.v3.enabled = false;
        threw = false;
        try { mfa::OutputGuard g; g.reset(cfg2, empty_vt); } catch (...) { threw = true; }
        CHECK(!threw);
    }
    // record_write negatives throw instead of silently swallowing.
    {
        mfa::KvCacheState st(4096, 512);
        bool threw = false;
        try { st.record_write(-1, 1); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
        threw = false;
        try { st.record_write(0, -1); } catch (const std::exception&) { threw = true; }
        CHECK(threw);
    }
    // Engine::step re-feed with delta >= swa_window must fail loudly, not decode stale.
    {
        const std::string dir = create_mock_model_dir();
        mock_litert::g_stats = mock_litert::RuntimeStats{};
        {
            mfa::Engine eng(dir, dir + "/main.tflite", 0, 2, "", 0);
            eng.set_vocab_pieces(make_test_vocab());
            const int N = 600;
            std::vector<int> ids(N, TOK_CJK_1); ids[0] = 2;
            mfa::Stats st;
            eng.generate(ids, 0, 0.f, 1, 1.f, 0, nullptr, &st);
            CHECK(eng.kv_pos() == N);
            bool threw = false;
            try { (void)eng.step(TOK_CJK_1, 10); } catch (const std::exception&) { threw = true; }
            CHECK(threw);  // delta 590 >= 512 SWA window
            CHECK(eng.kv_pos() == N);  // unchanged on refusal
        }
        cleanup_mock_model_dir(dir);
    }
}


void test_carbon_r2_pr10() {
    printf("[TEST] Carbon R2 PR10: stops_ retention, fork@505 crossing 512, softcap -inf\n");
    // (a) make_brief500_v3_config: empty stop_token_ids; generate stops on stops_ token AND on cfg.eos
    {
        auto c106 = mfa::make_brief500_v3_config(106);
        CHECK(c106.eos_token_id == 106);
        CHECK(c106.stop_token_ids.empty());
        auto c999 = mfa::make_brief500_v3_config(999);
        CHECK(c999.eos_token_id == 999);
        CHECK(c999.stop_token_ids.empty());
        const std::string dir = create_mock_model_dir();
        mock_litert::g_stats = mock_litert::RuntimeStats{};
        {
            mfa::Engine eng(dir, dir + "/main.tflite", 0, 2, "", 0);
            eng.set_vocab_pieces(make_test_vocab());
            eng.set_stops({TOK_NL});  // stand-in for default stops_ {106,1,50} (106 not emittable in 40-token mock vocab)
            // stops_ token emitted -> stop (cfg.stop_token_ids empty, from make_brief-style config)
            mock_litert::g_stats.logit_fn = [](int,int,float* L,int){ L[TOK_NL]=10.0f; };
            auto cfg1 = mfa::make_brief500_v3_config(TOK_CJK_1);
            cfg1.mode = mfa::TaskMode::RAG_QA; cfg1.max_new = 50; cfg1.temp = 0.0f; cfg1.top_k = 1;
            CHECK(cfg1.stop_token_ids.empty());
            mfa::Stats st1;
            auto out1 = eng.generate(make_seq(10,5), cfg1, nullptr, &st1);
            CHECK(out1.size()==1 && out1.back()==TOK_NL && std::string(st1.reason)=="stop");
            // cfg.eos_token_id (not in stops_) emitted -> stop via union
            mock_litert::g_stats.logit_fn = [](int,int,float* L,int){ L[TOK_CJK_1]=10.0f; };
            mfa::Stats st2;
            auto out2 = eng.generate(make_seq(10,6), cfg1, nullptr, &st2);
            CHECK(out2.size()==1 && out2.back()==TOK_CJK_1 && std::string(st2.reason)=="stop");
        }
        cleanup_mock_model_dir(dir);
    }
    // (b) fork at N=505 (<=512), decode 15 across 512 to 520, rewind cleanly; refusal without snapshot when kv_pos>512
    {
        const std::string dir = create_mock_model_dir();
        mock_litert::g_stats = mock_litert::RuntimeStats{};
        {
            ScopedEnv e_snaps("MFA_SWA_SNAPS", "0");
            mfa::Engine eng(dir, dir + "/main.tflite", 0, 2, "", 0);
            eng.set_vocab_pieces(make_test_vocab());
            eng.set_stops({TOK_EOS});
            const int N = 505;
            eng.generate(make_seq(N, 11), 0, 0.f, 1, 1.f, 0, nullptr, nullptr);
            CHECK(eng.kv_pos()==N);
            const int cp = eng.fork_kv_pos();
            CHECK(cp==N);
            CHECK(eng.swa_snap_count()>=1);  // snapshot even though pos<=C_swa (R2-P1-2)
            mock_litert::g_stats.logit_fn = [](int,int,float* L,int){ L[TOK_TITLE_WORD]=10.0f; };
            mfa::GenerateConfig tc; tc.mode=mfa::TaskMode::TITLE; tc.max_new=15; tc.title_max_tokens=15; tc.eos_token_id=TOK_EOS;
            eng.generate_suffix({TOK_TITLE_WORD}, tc, nullptr, nullptr);
            CHECK(eng.kv_pos()==N+15);  // 520, crossed 512
            std::string err;
            CHECK(eng.rewind_kv_pos(cp, &err));
            CHECK(eng.kv_pos()==cp);
            CHECK(eng.swa_snap_count()>=1);  // fork snap not evicted by crossing
        }
        cleanup_mock_model_dir(dir);
    }
    {
        const std::string dir = create_mock_model_dir();
        mock_litert::g_stats = mock_litert::RuntimeStats{};
        {
            ScopedEnv e_snaps("MFA_SWA_SNAPS", "0");
            mfa::Engine eng(dir, dir + "/main.tflite", 0, 2, "", 0);
            eng.set_vocab_pieces(make_test_vocab());
            eng.set_stops({TOK_EOS});
            eng.generate(make_seq(520, 12), 0, 0.f, 1, 1.f, 0, nullptr, nullptr);
            CHECK(eng.kv_pos()==520);
            std::string err;
            CHECK(!eng.rewind_kv_pos(500, &err));  // kv_pos>512, pos<=512, no snapshot -> refuse (R2-P1-2)
            CHECK(!err.empty());
            CHECK(eng.kv_pos()==520);
        }
        cleanup_mock_model_dir(dir);
    }
    // (c) softcap preserves -INFINITY (reduced-vocab .ids excluded entries)
    {
        const std::string dir = create_mock_model_dir();
        mock_litert::g_stats = mock_litert::RuntimeStats{};
        {
            mfa::Engine eng(dir, dir + "/main.tflite", 0, 2, "", 0);
            eng.set_vocab_pieces(make_test_vocab());
            eng.set_stops({TOK_EOS});
            mock_litert::g_stats.logit_fn = [](int,int,float* L,int V){
                for (int i=0;i<V;++i) L[i] = -100.0f;
                L[TOK_CJK_1] = -INFINITY;  // excluded token: buggy softcap would resurrect to -30 (argmax)
            };
            mfa::GenerateConfig cfg; cfg.mode=mfa::TaskMode::RAG_QA; cfg.max_new=1; cfg.temp=0.0f; cfg.top_k=1;
            cfg.eos_token_id = 999; cfg.final_logit_softcap = 30.0f;
            auto out = eng.generate(make_seq(10,7), cfg, nullptr, nullptr);
            CHECK(out.size()==1);
            CHECK(out.back()!=TOK_CJK_1);
        }
        cleanup_mock_model_dir(dir);
    }
}

void test_carbon_r1_pr10() {
    printf("[TEST] Carbon R1 PR10: EOS stop union, softcap, SWA rewind refusal\n");
    // (a) KvCacheState-level: mask-only rewind semantics kept; Engine-level refusal tested via mock engine below in e2e style if available.
    // Softcap config field
    {
        mfa::GenerateConfig c = mfa::make_brief500_v3_config(999);
        CHECK(c.eos_token_id == 999);
        CHECK(c.final_logit_softcap == 0.0f);
        c.final_logit_softcap = 30.0f;
        // softcap math: 30*tanh(x/30) bounded
        float v = 30.0f * std::tanh(120.0f/30.0f);
        CHECK(v < 30.0f && v > 29.0f);
        CHECK(c.stop_token_ids.empty());  // R2-P1-1: empty so Engine stops_ {106,1,50} retained; eos unioned in generate
    }
    // (b) Engine e2e: cfg.eos differs from stops_ -> generate stops on eos (hard_stop/eos union)
    {
        const std::string dir = create_mock_model_dir();
        mock_litert::g_stats = mock_litert::RuntimeStats{};
        {
            mfa::Engine eng(dir, dir + "/main.tflite", 0, 2, "", 0);
            eng.set_vocab_pieces(make_test_vocab());
            eng.set_stops({TOK_EOS});  // stops_ = {TOK_EOS}
            // NIE: eos boost union check via generate with eos=TOK_CJK_1 forced by logit_fn
            mock_litert::g_stats.logit_fn = [](int,int,float* L,int){ L[TOK_CJK_1]=10.0f; };
            mfa::GenerateConfig cfg;
            cfg.mode = mfa::TaskMode::RAG_QA;
            cfg.max_new = 50;
            cfg.eos_token_id = TOK_CJK_1;  // not in stops_
            cfg.temp = 0.0f; cfg.top_k = 1;
            auto ids = make_seq(10, 5);
            mfa::Stats st;
            auto out = eng.generate(ids, cfg, nullptr, &st);
            CHECK(out.size() == 1);
            CHECK(out.back() == TOK_CJK_1);
            CHECK(std::string(st.reason) == "stop");
        }
        cleanup_mock_model_dir(dir);
    }
    // (c) SWA rewind refusal without snapshot at N>512, recovery with fork snapshot
    {
        const std::string dir = create_mock_model_dir();
        mock_litert::g_stats = mock_litert::RuntimeStats{};
        {
            ScopedEnv e_snaps("MFA_SWA_SNAPS", "0");
            mfa::Engine eng(dir, dir + "/main.tflite", 0, 2, "", 0);
            eng.set_vocab_pieces(make_test_vocab());
            eng.set_stops({TOK_EOS});
            const int N = 600;
            auto ids = make_seq(N, 9);
            eng.generate(ids, 0, 0.f, 1, 1.f, 0, nullptr, nullptr);
            CHECK(eng.kv_pos() == N);
            // decode a few TITLE tokens via step? use generate_suffix
            mock_litert::g_stats.logit_fn = [](int,int,float* L,int){ L[TOK_TITLE_WORD]=10.0f; };
            mfa::GenerateConfig tc; tc.mode=mfa::TaskMode::TITLE; tc.max_new=5; tc.title_max_tokens=5; tc.eos_token_id=TOK_EOS;
            eng.generate_suffix({TOK_TITLE_WORD}, tc, nullptr, nullptr);
            CHECK(eng.kv_pos() > N);
            std::string err;
            bool ok = eng.rewind_kv_pos(N, &err);
            // With on-demand fork not called, no snapshot at N -> refusal expected.
            // (If a periodic snap at 512 exists it does not match N.)
            CHECK(!ok);
            CHECK(!err.empty());
            // Now fork at current pos? Instead test snapshot recovery: fork at kv_pos then decode then rewind to fork pos
            const int cp = eng.fork_kv_pos();
            CHECK(cp == eng.kv_pos());
            CHECK(eng.swa_snap_count() >= 1);
            eng.generate_suffix({TOK_TITLE_WORD}, tc, nullptr, nullptr);
            CHECK(eng.rewind_kv_pos(cp, &err));
            CHECK(eng.kv_pos() == cp);
        }
        cleanup_mock_model_dir(dir);
    }
}

int main() {
    test_kv_cache_state_and_swa_ring();
    test_engine_hot_kv_rewind_e2e();
    test_mode_scoped_brief_guards();
    test_dry_citation_sequence_breakers();
    test_swa512_prefix_reuse_and_snapshots();
    test_brief_v3_guards();
    test_p1_regressions();
    test_carbon_r1_pr10();
    test_carbon_r2_pr10();

    printf("\nSummary: %d assertions, %d failures\n", g_assertions, g_failures);
    return g_failures == 0 ? 0 : 1;
}
