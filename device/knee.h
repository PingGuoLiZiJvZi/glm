#pragma once
#include "common.h"

namespace glm {
// G4: return an effective row count. curve holds whole-batch nanoseconds
// in ascending bucket order. Zero means no measurement for this workload.
DEV U choose_rows(U decode, U limit, IP curve) {
    if (!curve || limit <= decode || limit < 128) return limit;
    U sizes[7], count = 0, fastest = 0;
    float rates[7], base = 0.f;
    for (U i=0; i<7; ++i) {
        U n = 128u << i;
        if (n > limit) break;
        if (n <= decode) continue;
        I ns = curve[i];
        if (ns <= 0) continue;
        // A common time unit cancels in normalization. Equal durations
        // produce q=N exactly, avoiding a spurious bend on a straight line.
        if (!count) base = float(ns);
        sizes[count] = n;
        rates[count] = float(I(n)) * (base / float(ns));
        if (rates[count] > rates[fastest]) fastest = count;
        ++count;
    }
    if (!count) return limit;
    U best = sizes[fastest];
    if (count < 3) return best;
    float dq = rates[count-1] - rates[0];
    if (dq <= 0.f) return best;
    float dn = float(I(sizes[count-1] - sizes[0]));
    // Endpoints have zero gap. Strict comparisons retain the smaller
    // feasible row count on ties, including the maximum-rate fallback.
    float largest = 1.e-12f;
    for (U i=1; i+1<count; ++i) {
        float gap = (rates[i]-rates[0])/dq - float(I(sizes[i]-sizes[0]))/dn;
        if (gap > largest) {
            best = sizes[i];
            largest = gap;
        }
    }
    return best;
}
}
