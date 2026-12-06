// voxsum.i8_attention custom op (see i8_attn.cc).
#ifndef I8_ATTN_H
#define I8_ATTN_H

#include "litert/c/litert_custom_op_kernel.h"

#ifdef __cplusplus
extern "C" {
#endif

// Fill the kernel and user_data to register with LiteRtAddCustomOpKernelOption
// ("voxsum.i8_attention", version 1). threads <= 0: OpenMP default.
void i8_attn_kernel(int threads, LiteRtCustomOpKernel* kernel, void** user_data);

// What the kernel read from each KV cache since the previous call of i8_attn_uses: one entry per
// distinct K buffer. [lo, hi) is the union of the live columns over those runs (lo == hi: not
// run). A sliding-window layer has lo > 0 once the prompt is longer than its window: the engine
// may then give the pages of the columns below lo back to the system (they are never read again
// as long as positions only grow). Returns the number of entries written (at most cap).
typedef struct {
  const void* k;   // (1,KV,C,d) int8
  const void* v;   // (1,KV,d,C) int8
  int kv, d, c;
  int lo, hi;
} I8AttnUse;
int i8_attn_uses(I8AttnUse* out, int cap);

#ifdef __cplusplus
}
#endif
#endif
