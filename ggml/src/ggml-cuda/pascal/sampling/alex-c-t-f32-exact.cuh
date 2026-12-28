#pragma once
// Alex_C.T: exact single precision for the sampler (local patch 0140). Pascal runs 64-bit floating point at 1/32 of the speed, so
// everything here is FP32: correctly rounded operations (also in a fast-math translation unit), and pairs of floats
// (h + l, about 48 bits) where a sum or an exponential needs more than 24 bits. Results below 2^-126 are 0.
// Checked against 64-bit arithmetic for every input by tests/pascal/sampling/f32-exact.cu.

struct Alex_C_T_f2 { float h, l; };

#define ACT_FN static __device__ __forceinline__

ACT_FN float r_add(float a, float b) { return __fadd_rn(a, b); }
ACT_FN float r_sub(float a, float b) { return __fadd_rn(a, -b); }
ACT_FN float r_mul(float a, float b) { return __fmul_rn(a, b); }
ACT_FN float r_div(float a, float b) { return __fdiv_rn(a, b); }

// a + b exactly
ACT_FN Alex_C_T_f2 f2_sum(float a, float b) {
    const float s = __fadd_rn(a, b), t = __fadd_rn(s, -a);
    return { s, __fadd_rn(__fadd_rn(a, -__fadd_rn(s, -t)), __fadd_rn(b, -t)) };
}
// a + b exactly, |a| >= |b|
ACT_FN Alex_C_T_f2 f2_norm(float a, float b) {
    const float s = __fadd_rn(a, b);
    return { s, __fadd_rn(b, -__fadd_rn(s, -a)) };
}
ACT_FN Alex_C_T_f2 f2_add(Alex_C_T_f2 a, Alex_C_T_f2 b) {
    const Alex_C_T_f2 s = f2_sum(a.h, b.h), t = f2_sum(a.l, b.l);
    const Alex_C_T_f2 v = f2_norm(s.h, __fadd_rn(s.l, t.h));
    return f2_norm(v.h, __fadd_rn(v.l, t.l));
}
// a sum of positive values, one float at a time
ACT_FN Alex_C_T_f2 f2_add(Alex_C_T_f2 a, float b) {
    const Alex_C_T_f2 s = f2_sum(a.h, b);
    return f2_norm(s.h, __fadd_rn(s.l, a.l));
}
ACT_FN Alex_C_T_f2 f2_mul(Alex_C_T_f2 a, Alex_C_T_f2 b) {
    const float p = __fmul_rn(a.h, b.h);
    return f2_norm(p, __fmaf_rn(a.h, b.l, __fmaf_rn(a.l, b.h, __fmaf_rn(a.h, b.h, -p))));
}
// a/b rounded once to float
ACT_FN float f2_div(float a, Alex_C_T_f2 b) {
    const float q = __fdiv_rn(a, b.h);
    return __fadd_rn(q, __fmaf_rn(-q, b.l, __fmaf_rn(-q, b.h, a))/b.h);
}

// 2^(j/32)
static const __constant__ Alex_C_T_f2 Alex_C_T_exp_tab[32] = {
    { 0x1.0000000000000p+0f, 0x0.0p+0f }, { 0x1.059b0e0000000p+0f, -0x1.9d4f520000000p-25f },
    { 0x1.0b55860000000p+0f, 0x1.9f31220000000p-25f }, { 0x1.11301e0000000p+0f, -0x1.fdb4960000000p-25f },
    { 0x1.172b840000000p+0f, -0x1.c157420000000p-27f }, { 0x1.1d48740000000p+0f, -0x1.d2e8ca0000000p-25f },
    { 0x1.2387a60000000p+0f, 0x1.ceac480000000p-25f }, { 0x1.29e9e00000000p+0f, -0x1.5c04240000000p-25f },
    { 0x1.306fe00000000p+0f, 0x1.4636e20000000p-25f }, { 0x1.371a740000000p+0f, -0x1.18aac60000000p-25f },
    { 0x1.3dea640000000p+0f, 0x1.8246840000000p-25f }, { 0x1.44e0860000000p+0f, 0x1.8624b40000000p-30f },
    { 0x1.4bfdae0000000p+0f, -0x1.593abc0000000p-25f }, { 0x1.5342b60000000p+0f, -0x1.2c56100000000p-25f },
    { 0x1.5ab07e0000000p+0f, -0x1.5bd5ec0000000p-27f }, { 0x1.6247ec0000000p+0f, -0x1.f8b5500000000p-25f },
    { 0x1.6a09e60000000p+0f, 0x1.9fcef40000000p-26f }, { 0x1.71f75e0000000p+0f, 0x1.1d8bee0000000p-25f },
    { 0x1.7a11480000000p+0f, -0x1.829fd00000000p-25f }, { 0x1.82589a0000000p+0f, -0x1.accc7c0000000p-26f },
    { 0x1.8ace540000000p+0f, 0x1.15506e0000000p-27f }, { 0x1.93737c0000000p+0f, -0x1.e647440000000p-25f },
    { 0x1.9c49180000000p+0f, 0x1.51f8480000000p-27f }, { 0x1.a5503c0000000p+0f, -0x1.b83b540000000p-25f },
    { 0x1.ae89fa0000000p+0f, -0x1.a94b140000000p-26f }, { 0x1.b7f7700000000p+0f, -0x1.a094380000000p-25f },
    { 0x1.c199be0000000p+0f, -0x1.3d56b20000000p-27f }, { 0x1.cb720e0000000p+0f, -0x1.8837cc0000000p-27f },
    { 0x1.d5818e0000000p+0f, -0x1.822dbc0000000p-27f }, { 0x1.dfc9740000000p+0f, -0x1.908c940000000p-25f },
    { 0x1.ea4afa0000000p+0f, 0x1.52486c0000000p-27f }, { 0x1.f507660000000p+0f, -0x1.246eb00000000p-26f }
};

// exp(a - b), the difference taken exactly: a - b = k*ln2/32 + r, |r| < 0.011; exp = 2^(k/32) * (1 + r + r^2/2 + r^3/6 + r^4/24)
ACT_FN Alex_C_T_f2 f2_exp(float a, float b) {
    const Alex_C_T_f2 x = f2_sum(a, -b);
    if (!(x.h > -87.3f)) { return { 0.0f, 0.0f }; }
    if (x.h > 88.7f)     { return { INFINITY, 0.0f }; }
    const float k = rintf(x.h*0x1.7154760000000p+5f);
    const float p = __fmul_rn(k, 0x1.217f7e0000000p-17f);
    const Alex_C_T_f2 r = f2_sum(__fmaf_rn(-k, 0x1.62c0000000000p-6f, x.h), -p);
    const float rl = __fadd_rn(__fadd_rn(r.l, x.l), -__fmaf_rn(k, -0x1.c610ca0000000p-42f, __fmaf_rn(k, 0x1.217f7e0000000p-17f, -p)));
    const float q = __fmul_rn(__fmul_rn(r.h, r.h), __fmaf_rn(r.h, __fmaf_rn(r.h, 1.0f/24, 1.0f/6), 0.5f));
    const Alex_C_T_f2 m = f2_norm(r.h, __fadd_rn(q, __fmaf_rn(r.h, rl, rl)));
    const int i = (int) k;
    const Alex_C_T_f2 t = Alex_C_T_exp_tab[i & 31];
    const float g = __fmul_rn(t.h, m.h);
    const float gl = __fmaf_rn(t.h, m.l, __fmaf_rn(t.l, m.h, __fmaf_rn(t.h, m.h, -g)));
    const Alex_C_T_f2 s = f2_norm(t.h, g);
    const Alex_C_T_f2 e = f2_norm(s.h, __fadd_rn(s.l, __fadd_rn(gl, t.l)));
    const float w = __int_as_float(((i >> 5) + 127) << 23);
    return { e.h*w, e.l*w };
}
ACT_FN float r_exp(float x) { return f2_exp(x, 0.0f).h; }
