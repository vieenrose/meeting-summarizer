// Host driver for mfa::Engine: mfa_host DIR MAIN IDS_FILE [max_new] [threads] [cache]
// IDS_FILE: one prompt per line, space-separated token ids. Prints greedy ids + timings per prompt.
#include <stdio.h>
#include <stdlib.h>
#include <fstream>
#include <sstream>
#include "mfa_engine.h"
int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: mfa_host DIR MAIN IDS_FILE [max_new] [threads] [cache]\n"); return 2; }
    const int max_new = argc > 4 ? atoi(argv[4]) : 64, threads = argc > 5 ? atoi(argv[5]) : 4;
    try {
        mfa::Engine e(argv[1], argv[2], 0, threads, argc > 6 ? argv[6] : "", 0);
        fprintf(stderr, "context %d\n", e.context());
        std::ifstream f(argv[3]); std::string line;
        while (std::getline(f, line)) {
            std::istringstream is(line); std::vector<int> ids; int x;
            while (is >> x) ids.push_back(x);
            if (ids.empty()) continue;
            mfa::Stats st;
            auto out = e.generate(ids, max_new, 0.f, 1, 1.f, 0, nullptr, &st);
            for (int t : out) printf("%d ", t);
            printf("\n"); fflush(stdout);
            fprintf(stderr, "prompt %zu: prefill %.2fs (%.1f tok/s), %d gen %.2fs (%.2f tok/s) %s\n", ids.size(), st.prefill_s,
                    st.prefilled / std::max(1e-9, st.prefill_s), st.generated, st.decode_s,
                    st.generated / std::max(1e-9, st.decode_s), st.reason.c_str());
        }
    } catch (std::exception& ex) { fprintf(stderr, "error: %s\n", ex.what()); return 1; }
}
