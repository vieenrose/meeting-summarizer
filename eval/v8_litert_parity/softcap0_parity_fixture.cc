// softcap0_parity_fixture.cc - CPU mock-LiteRT fixture proving mfap_generate(softcap=0)
// reproduces mfa::Engine::generate(cfg) token-for-token (PR #13 P1-3), no GPU weights.
// Mock LiteRT + mock-model-dir + test vocab copied from PR #10 test_v8_guards.cc (mfa5_v8).
// Build/run: see run_softcap0_parity.sh. Exits 0 iff outputs are identical.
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
#include "mfa_engine.h"
#include "mfa_guards.h"
#include "split_attn.h"
extern "C" {
// mfap_* ABI from mfa_capi_v3_shim.cc
void* mfap_open(const char*, const char*, int, int, const char*);
void mfap_close(void*);
int mfap_set_vocab_text_pieces(void*, int, const char* const*, const int*, const char* const*, const int*, const uint8_t*);
int mfap_generate(void*, int, int, const int*, int, int, float, int, float, unsigned, int, const int*, int, float, int*, int, void*);
int mfap_get_stops(void*, int*, int);
int mfap_set_stops(void*, const int*, int);
const char* mfap_last_error();
}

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
namespace {
int g_failures=0; int g_assertions=0;
#define CHECK(cond) do { ++g_assertions; if(!(cond)){fprintf(stderr,"FAIL [%s:%d]: %s\n",__FILE__,__LINE__,#cond); ++g_failures;} } while(0)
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

}  // namespace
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
static void set_deterministic_logits(int pos, int tok, float* L, int V) {
    for (int i = 0; i < V; ++i) {
        unsigned h = (unsigned)(pos * 131 + tok * 17 + i * 7) % 23u;
        L[i] = (float)h - 11.0f + 0.25f * (float)(i % 5);
    }
    L[1] = -100.0f;  // never emit EOS/stop in this length-bound fixture
    int hero = 2 + (int)(((unsigned)(pos * 3 + tok * 5)) % (unsigned)(V - 3));
    if (hero == 1) hero = 2;
    L[hero] += 20.0f;
}

// Deterministic logits that make EOS (id 1) the argmax from position kStopPos on. Prompt {2,5,5,5,5} prefills
// positions 0..3, so the first decode step runs at pos 4: EOS is emitted as the 9th generated token, well
// before max_new. This is the ONLY shape that reaches a stop-token termination, which is exactly where
// P1-1 (does the shim use the engine's stop set?) and the shared "stop token is emitted, then break"
// contract with Engine::generate live. A fixture that never emits a stop token cannot see either.
constexpr int kStopPos = 12;
static void set_stop_after_logits(int pos, int tok, float* L, int V) {
    set_deterministic_logits(pos, tok, L, V);
    if (pos >= kStopPos) {
        for (int i = 0; i < V; ++i) L[i] = -50.0f + 0.01f * (float)(i % 7);
        L[1] = 50.0f;  // TOK_EOS
    }
}

static void set_neginf_logits(int pos, int tok, float* L, int V) {
    (void)pos; (void)tok;
    for (int i = 0; i < V; ++i) L[i] = -100.0f + 0.01f * (float)(i % 7);
    L[5] = -INFINITY;  // excluded reduced-vocab token: must stay -INFINITY under softcap=30
}

struct CaseResult {
    std::vector<int> out;
    std::string reason;
    std::vector<int> stops_after;  // mfap_get_stops() after the case (shim runs only)
};

static const char* kMainSuffix = "/main.tflite";

// Engine::generate(prompt, cfg) on the mock model; empty stop_ids means "Engine::stops_ default".
static CaseResult run_engine(const std::string& dir, const std::vector<std::string>& pieces,
                             const std::vector<std::string>& texts, const std::vector<uint8_t>& flags,
                             const std::vector<int>& prompt, int maxn, float temp, int top_k, float top_p,
                             unsigned seed, const std::vector<int>& stop_ids,
                             void (*logits)(int, int, float*, int), float softcap = 0.0f) {
    CaseResult r;
    mock_litert::g_stats = mock_litert::RuntimeStats{};
    mock_litert::g_stats.logit_fn = logits;
    mfa::Engine eng(dir, dir + kMainSuffix, 0, 2, "", 0);
    eng.set_vocab_pieces(pieces);
    eng.set_vocab_text_pieces(texts, flags);
    auto cfg = mfa::make_brief500_v3_config(1);
    cfg.max_new = maxn; cfg.temp = temp; cfg.top_k = top_k; cfg.top_p = top_p; cfg.seed = seed;
    cfg.stop_token_ids = stop_ids;
    cfg.final_logit_softcap = softcap;
    mfa::Stats st;
    r.out = eng.generate(prompt, cfg, nullptr, &st);
    r.reason = st.reason;
    return r;
}

// The same request through mfap_generate (softcap 0). preset_n >= 0 calls mfap_set_stops() first
// (preset_stops == nullptr + preset_n == 0 must restore the engine defaults, never clear them).
static CaseResult run_shim(const std::string& dir, const std::vector<std::string>& pieces,
                           const std::vector<std::string>& texts, const std::vector<uint8_t>& flags,
                           const std::vector<int>& prompt, int maxn, float temp, int top_k, float top_p,
                           unsigned seed, const int* preset_stops, int preset_n, const int* stops, int nstops,
                           float softcap, void (*logits)(int, int, float*, int)) {
    CaseResult r;
    mock_litert::g_stats = mock_litert::RuntimeStats{};
    mock_litert::g_stats.logit_fn = logits;
    void* h = mfap_open(dir.c_str(), (dir + kMainSuffix).c_str(), 0, 2, "");
    if (!h) { fprintf(stderr, "mfap_open failed: %s\n", mfap_last_error()); r.reason = "open-failed"; return r; }
    std::vector<const char*> pp, tp;
    std::vector<int> pl, tl;
    for (auto& x : pieces) { pp.push_back(x.c_str()); pl.push_back((int)x.size()); }
    for (auto& x : texts) { tp.push_back(x.c_str()); tl.push_back((int)x.size()); }
    if (mfap_set_vocab_text_pieces(h, (int)pieces.size(), pp.data(), pl.data(), tp.data(), tl.data(),
                                   flags.data()) != 0) {
        fprintf(stderr, "set_vocab_text_pieces failed: %s\n", mfap_last_error());
        mfap_close(h); r.reason = "vocab-failed"; return r;
    }
    if (preset_n >= 0 && mfap_set_stops(h, preset_stops, preset_n) != 0) {
        fprintf(stderr, "mfap_set_stops failed: %s\n", mfap_last_error());
        mfap_close(h); r.reason = "set-stops-failed"; return r;
    }
    int buf[64] = {0};
    const int ns = mfap_get_stops(h, buf, 64);
    if (ns < 0) { fprintf(stderr, "mfap_get_stops failed: %s\n", mfap_last_error()); mfap_close(h); r.reason = "get-stops-failed"; return r; }
    r.stops_after.assign(buf, buf + std::min(ns, 64));
    std::vector<int> out((size_t)maxn, -1);
    struct StatsShim { int prefilled, reused, generated; double a, b; char reason[16]; int mode, v3, soft; };
    StatsShim st{};
    const int n = mfap_generate(h, 0, 1, prompt.data(), (int)prompt.size(), maxn, temp, top_k, top_p, seed, 1,
                                stops, nstops, softcap, out.data(), maxn, &st);
    mfap_close(h);
    if (n < 0) { fprintf(stderr, "mfap_generate failed: %s\n", mfap_last_error()); r.reason = "generate-failed"; return r; }
    out.resize((size_t)n);
    r.out = out;
    r.reason = st.reason;
    return r;
}

static std::string vec_s(const std::vector<int>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) { if (i) s += ","; s += std::to_string(v[i]); }
    return s;
}

static int g_fail = 0;
static void check(bool ok, const char* name, const std::string& detail) {
    printf("%s %s %s\n", name, ok ? "PASS" : "FAIL", detail.c_str());
    if (!ok) ++g_fail;
}

int main() {
    const std::string dir = create_mock_model_dir();
    auto pieces = make_test_vocab();
    std::vector<std::string> texts = pieces;
    std::vector<uint8_t> flags(pieces.size(), 0);
    flags[0] = 1; flags[1] = 1;  // PAD/EOS special
    const std::vector<int> prompt = {2, 5, 5, 5, 5};
    const int MAXN = 24;

    // 1. softcap = 0, temp 0.8 / top_k 40 / top_p 0.95, nstops = 0, logits that never hit a stop token:
    //    mfap_generate == Engine::generate token-for-token (P1-3, and the P1-2 sampler mirror at temp > 0).
    auto A = run_engine(dir, pieces, texts, flags, prompt, MAXN, 0.8f, 40, 0.95f, 42u, {}, set_deterministic_logits);
    auto B = run_shim(dir, pieces, texts, flags, prompt, MAXN, 0.8f, 40, 0.95f, 42u, nullptr, -1, nullptr, 0, 0.0f,
                      set_deterministic_logits);
    check(!A.out.empty() && A.out == B.out, "SOFTCAP0_PARITY",
          "n=" + std::to_string(A.out.size()) + " engine_reason=" + A.reason + " shim_reason=" + B.reason +
          (A.out == B.out ? "" : " shim_n=" + std::to_string(B.out.size()) + " engine=[" + vec_s(A.out) +
                                   "] shim=[" + vec_s(B.out) + "]"));

    // 2. Greedy + EOS from pos kStopPos, nstops = 0: both must stop on the ENGINE DEFAULT stop set, the stop
    //    token must be the last token in BOTH outputs, and the loop must end before max_new. The old shim
    //    (no stop set at all when nstops == 0) ran to max_new here; the pre-mfap-2 shim also dropped the
    //    stop token that Engine::generate emits, so both halves of this check fail on the old code.
    auto C = run_engine(dir, pieces, texts, flags, prompt, MAXN, 0.0f, 1, 1.0f, 7u, {}, set_stop_after_logits);
    auto D = run_shim(dir, pieces, texts, flags, prompt, MAXN, 0.0f, 1, 1.0f, 7u, nullptr, -1, nullptr, 0, 0.0f,
                      set_stop_after_logits);
    check(C.out == D.out && D.reason == "stop" && C.reason == "stop" && D.out.size() < (size_t)MAXN &&
          !D.out.empty() && D.out.back() == 1 && C.out.back() == 1,
          "STOPTOKEN_PARITY",
          "engine_n=" + std::to_string(C.out.size()) + " shim_n=" + std::to_string(D.out.size()) +
          " max_new=" + std::to_string(MAXN) + " reasons=" + C.reason + "/" + D.reason +
          " engine=[" + vec_s(C.out) + "] shim=[" + vec_s(D.out) + "]");

    // 3. mfap_get_stops() on a fresh handle == the engine default stop set {106, 1, 50}; the harness stop
    //    sets (lt_server_v8_guardv3.py, test_litert_parity.py) are asserted supersets of it in Python.
    check(D.stops_after == std::vector<int>({106, 1, 50}), "DEFAULT_STOPS",
          "fresh_handle=[" + vec_s(D.stops_after) + "] expected=[106,1,50]");

    // 4. mfap_set_stops({50}) replaces the handle's set: 50 is an engine default stop token that this mock
    //    vocabulary can never emit (vocab = 40), so EOS is no longer a stop and the run goes past the point
    //    where case 2 stopped - while still matching Engine::generate(cfg.stop_token_ids = {50}) exactly.
    const int tok50[1] = {50};
    auto E = run_engine(dir, pieces, texts, flags, prompt, MAXN, 0.0f, 1, 1.0f, 7u, {50}, set_stop_after_logits);
    auto F = run_shim(dir, pieces, texts, flags, prompt, MAXN, 0.0f, 1, 1.0f, 7u, tok50, 1, nullptr, 0, 0.0f,
                      set_stop_after_logits);
    check(F.stops_after == std::vector<int>({50}) && E.out == F.out && F.reason == E.reason,
          "SETSTOPS_OVERRIDE",
          "stops=[" + vec_s(F.stops_after) + "] engine_n=" + std::to_string(E.out.size()) +
          " shim_n=" + std::to_string(F.out.size()) + " default_stop_case_n=" + std::to_string(D.out.size()) +
          " reason=" + F.reason + " shim=[" + vec_s(F.out) + "]");

    // 5. mfap_set_stops(h, nullptr, 0) restores the engine defaults instead of leaving the handle with no
    //    stop token at all (Engine::generate falls back to stops_ the same way).
    auto G = run_shim(dir, pieces, texts, flags, prompt, MAXN, 0.0f, 1, 1.0f, 7u, nullptr, 0, nullptr, 0, 0.0f,
                      set_stop_after_logits);
    check(G.stops_after == std::vector<int>({106, 1, 50}) && G.out == D.out && G.reason == "stop",
          "SETSTOPS_RESTORE_DEFAULT",
          "stops=[" + vec_s(G.stops_after) + "] n=" + std::to_string(G.out.size()) + " reason=" + G.reason);

    // 6. An explicit per-call stops list still wins over the handle's set (caller contract unchanged): the
    //    handle is preset to {2} (newline, emitted 7th) but the call asks for {50}, so the output must match
    //    case 4 rather than stopping on the newline.
    const int nl[1] = {2};
    auto H = run_shim(dir, pieces, texts, flags, prompt, MAXN, 0.0f, 1, 1.0f, 7u, nl, 1, tok50, 1, 0.0f,
                      set_stop_after_logits);
    check(H.stops_after == std::vector<int>({2}) && H.out == F.out, "CALLER_STOPS_WIN",
          "handle_stops=[" + vec_s(H.stops_after) + "] n=" + std::to_string(H.out.size()) +
          " reason=" + H.reason);

    // 7. softcap=30 parity: mfap_generate(softcap=30) == Engine::generate(cfg.final_logit_softcap=30) token-for-token
    auto I = run_engine(dir, pieces, texts, flags, prompt, MAXN, 0.8f, 40, 0.95f, 42u, {}, set_deterministic_logits, 30.0f);
    auto J = run_shim(dir, pieces, texts, flags, prompt, MAXN, 0.8f, 40, 0.95f, 42u, nullptr, -1, nullptr, 0, 30.0f,
                      set_deterministic_logits);
    check(!I.out.empty() && I.out == J.out, "SOFTCAP30_PARITY",
          "n=" + std::to_string(I.out.size()) + " engine_reason=" + I.reason + " shim_reason=" + J.reason +
          (I.out == J.out ? "" : " shim_n=" + std::to_string(J.out.size())));

    // 8. softcap=30 preserves -INFINITY: engine and shim agree, and the -inf token is never chosen
    auto K = run_engine(dir, pieces, texts, flags, prompt, 4, 0.0f, 1, 1.0f, 3u, {}, set_neginf_logits, 30.0f);
    auto Lr = run_shim(dir, pieces, texts, flags, prompt, 4, 0.0f, 1, 1.0f, 3u, nullptr, -1, nullptr, 0, 30.0f,
                       set_neginf_logits);
    bool no_neginf = !K.out.empty() && !Lr.out.empty();
    for (int tk : K.out) no_neginf = no_neginf && tk != 5;
    for (int tk : Lr.out) no_neginf = no_neginf && tk != 5;
    check(K.out == Lr.out && no_neginf, "SOFTCAP30_NEG_INF_PARITY",
          "engine=[" + vec_s(K.out) + "] shim=[" + vec_s(Lr.out) + "] (token 5 is -INFINITY, must never appear)");

    cleanup_mock_model_dir(dir);
    if (g_fail) { printf("SOFTCAP0_FIXTURE FAIL failed_checks=%d\n", g_fail); return 1; }
    printf("SOFTCAP0_FIXTURE OK checks=8\n");
    return 0;
}
