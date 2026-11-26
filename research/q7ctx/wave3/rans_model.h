// rans_model.h - static per-group word-rANS models + scalar backwards encoder.
// Scheme taken from rc64 (github vovach777/rc64, rans16x16_codec.h): 32-bit state,
// L = 2^16, at most one 16-bit renorm word per symbol, division-free encoder with
// branchless word emission. Escape = a normal rANS symbol ESC followed by a raw
// n-bit step (put: renorm with freq 2^(SCALE-n), then x = (x<<n)|val;
// get: val = x & (2^n-1), x >>= n, renorm) - exactly rc64 RansEncPutBits/get_bits.
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cmath>

namespace wrans {

constexpr uint32_t L = 1u << 16;
#ifndef WRANS_SCALE
#define WRANS_SCALE 12
#endif
constexpr int SCALE = WRANS_SCALE;
constexpr uint32_t M = 1u << SCALE;
constexpr int NL = 32;                 // rANS states = wavefront lanes
constexpr int MAXSYM = 256;            // symbols 0..E, E <= 255 (stride 256 for the fs gather)

struct EncSym { uint32_t rcp, bias; uint16_t cmpl, shift; uint32_t freq; };
static inline void enc_sym_init(EncSym& s, uint32_t start, uint32_t freq){
    s.freq = freq;
    s.cmpl = uint16_t(M - freq);
    if(freq < 2){ s.rcp = ~0u; s.shift = 0; s.bias = start + M - 1; }
    else{
        uint32_t sh = 0; while(freq > (1u << sh)) sh++;
        s.rcp = uint32_t(((1ull << (sh + 31)) + freq - 1) / freq);
        s.shift = uint16_t(sh - 1); s.bias = start;
    }
}
static inline void enc_put(uint32_t& x, const EncSym& s, uint16_t*& head){
    const uint64_t x_max = (uint64_t(L >> SCALE) << 16) * s.freq;
    const uint32_t e = uint32_t(x >= x_max);
    head[-1] = uint16_t(x); head -= e; x >>= (e << 4);
    uint32_t q = uint32_t((uint64_t(x) * s.rcp) >> 32) >> s.shift;
    // rc64's 32-bit reciprocal is exact only for x < 2^31; with L=2^16 and SCALE<=14 the
    // renormalised state can reach 2^32, where q may come out one too high (measured:
    // 16 hits in 3e6 random (x,freq) pairs, all of them +1, never -1). One branchless fix.
    q -= uint32_t((uint64_t)q * s.freq > x);
    x = x + s.bias + q * s.cmpl;
}
static inline void enc_put_bits(uint32_t& x, uint32_t val, int n, uint16_t*& head){
    const uint32_t freq = 1u << (SCALE - n);
    const uint64_t x_max = (uint64_t(L >> SCALE) << 16) * freq;
    const uint32_t e = uint32_t(x >= x_max);
    head[-1] = uint16_t(x); head -= e; x >>= (e << 4);
    x = (x << n) | val;
}

struct Model {
    int E = 63;            // symbols 0..E-1 direct, E = escape
    int n = 8;             // raw tail bits
    int ALPH = 64;         // E+1
    int zmax = 256;        // 256 for Y, 512 for U/V
    alignas(64) uint8_t lut[8 * M + 64];   // flat, stride exactly M (gather overread padding at the end)
    alignas(64) uint32_t fs[8][MAXSYM];
    uint16_t freq[8][MAXSYM];
    EncSym es[8][MAXSYM];
    size_t header_bytes() const { return 8 * (size_t)ALPH * 2 + NL * 4 + 8; }
};

// normalise counts to M with min 1 for every symbol that occurred; ESC always >= 1
static void normalise(const uint64_t* cnt, int alph, uint16_t* out){
    uint64_t tot = 0; for(int i = 0; i < alph; i++) tot += cnt[i];
    if(!tot){ for(int i = 0; i < alph; i++) out[i] = 0; out[alph-1] = (uint16_t)M; return; }
    uint32_t sum = 0; int best = 0; uint64_t bestc = 0;
    for(int i = 0; i < alph; i++){
        uint32_t f = cnt[i] ? std::max<uint64_t>(1, (cnt[i] * M) / tot) : 0;
        out[i] = (uint16_t)f; sum += f;
        if(cnt[i] > bestc){ bestc = cnt[i]; best = i; }
    }
    // fix rounding on the most frequent symbol (it can absorb the difference)
    int32_t diff = (int32_t)M - (int32_t)sum;
    if(diff > 0) out[best] = (uint16_t)(out[best] + diff);
    else{
        int32_t need = -diff;
        while(need > 0){
            int j = 0; uint16_t mx = 0;
            for(int i = 0; i < alph; i++) if(out[i] > mx){ mx = out[i]; j = i; }
            int32_t take = std::min<int32_t>(need, out[j] - 1);
            if(take <= 0) break;
            out[j] = (uint16_t)(out[j] - take); need -= take;
        }
    }
}

static void build(Model& m, const uint64_t hist[8][512], int E, int zmax){
    m.E = E; m.zmax = zmax; m.ALPH = E + 1;
    int tail = zmax - E; int n = 0; while((1 << n) < tail) n++;
    m.n = n;
    for(int g = 0; g < 8; g++){
        uint64_t cnt[MAXSYM] = {0};
        for(int z = 0; z < E && z < zmax; z++) cnt[z] = hist[g][z];
        uint64_t esc = 0; for(int z = E; z < zmax; z++) esc += hist[g][z];
        cnt[E] = esc ? esc : 1;                       // escape symbol always present
        normalise(cnt, m.ALPH, m.freq[g]);
        uint32_t start = 0;
        for(int s = 0; s < m.ALPH; s++){
            uint32_t f = m.freq[g][s];
            m.fs[g][s] = (f << 16) | start;
            enc_sym_init(m.es[g][s], start, f ? f : 1);
            for(uint32_t v = start; v < start + f; v++) m.lut[g * M + v] = (uint8_t)s;
            start += f;
        }
        
        memset(m.lut + 8 * M, 0, 64);
    }
}

// wave order: (band, step, lane) -> raster offset, only active pixels.
// step_begin[s] = first entry of step s; one step = one vector instruction group.
struct WaveOrder {
    std::vector<int32_t> idx; std::vector<uint8_t> lane_of;
    std::vector<uint32_t> step_begin; int nl;
    std::vector<uint16_t> v;                 // packed (group,z) in wave order, filled by pack()
    void pack(const uint16_t* pk){
        v.resize(idx.size() + 64);
        for(size_t k = 0; k < idx.size(); k++) v[k] = pk[idx[k]];
    }
};
static WaveOrder wave_order(int W, int H, int nl){
    WaveOrder o; o.nl = nl; o.idx.reserve((size_t)W * H); o.lane_of.reserve((size_t)W * H);
    int bands = (H + nl - 1) / nl;
    for(int b = 0; b < bands; b++){
        int y0 = b * nl, rows = std::min(nl, H - y0), steps = W + 2 * (rows - 1);
        for(int T = 0; T < steps; T++){
            o.step_begin.push_back((uint32_t)o.idx.size());
            for(int i = 0; i < rows; i++){
                int x = T - 2 * i; if(x < 0 || x >= W) continue;
                o.idx.push_back((int32_t)((size_t)(y0 + i) * W + x)); o.lane_of.push_back((uint8_t)i);
            }
        }
    }
    o.step_begin.push_back((uint32_t)o.idx.size());
    return o;
}

struct Block { std::vector<uint16_t> words; size_t begin = 0;
    size_t bytes() const { return (words.size() - begin) * 2; }
    void reserve(size_t n){ if(words.size() < n) words.resize(n); }   // no re-zeroing between images
};

// Scalar backwards rANS. States = lanes, one block per plane (states persist across bands).
// Decode order inside a step is: all 32 symbol steps (lanes ascending), then the raw-bit
// steps of the escaped lanes (ascending). The encoder therefore walks steps backwards and,
// inside a step, emits raw bits first (lanes descending), then symbols (lanes descending).
static void encode(const WaveOrder& o, const Model& m, Block& b){
    size_t N = o.idx.size();
    const uint16_t* wv = o.v.data(); const uint8_t* wl = o.lane_of.data();
    b.reserve(N * 2 + 4096 + NL * 2);
    uint16_t* head = b.words.data() + b.words.size();
    uint32_t x[NL]; for(int l = 0; l < NL; l++) x[l] = L;
    for(size_t s = o.step_begin.size() - 1; s-- > 0;){
        size_t a = o.step_begin[s], b = o.step_begin[s + 1];
        for(size_t k = b; k-- > a;){
            uint16_t v = wv[k]; int z = v >> 4;
            if(z >= m.E) enc_put_bits(x[wl[k]], (uint32_t)(z - m.E), m.n, head);
        }
        for(size_t k = b; k-- > a;){
            uint16_t v = wv[k]; int g = v & 7, z = v >> 4;
            enc_put(x[wl[k]], m.es[g][z >= m.E ? m.E : z], head);
        }
    }
    for(int l = NL - 1; l >= 0; l--){ *--head = uint16_t(x[l] >> 16); *--head = uint16_t(x[l]); }
    b.begin = (size_t)(head - b.words.data());
}
static Block encode(const uint16_t* pk, const WaveOrder& o, const Model& m){
    WaveOrder q = o; q.pack(pk); Block b; encode(q, m, b); return b;
}

// Scalar reference decoder for the rANS layer only: the group of each symbol is supplied
// by the caller (the vector decoder gets it from the context; here it comes from the encoder).
static void decode_ref(const Block& blk, const Model& m, const WaveOrder& o,
                       const uint8_t* grp, uint16_t* zout){
    const uint16_t* wp = blk.words.data() + blk.begin;
    uint32_t x[NL];
    for(int l = 0; l < NL; l++){ x[l] = (uint32_t)wp[2*l] | ((uint32_t)wp[2*l+1] << 16); }
    wp += 2 * NL;
    for(size_t s = 0; s + 1 < o.step_begin.size(); s++){
        size_t a = o.step_begin[s], b = o.step_begin[s + 1];
        for(size_t k = a; k < b; k++){
            int l = o.lane_of[k], g = grp[k];
            uint32_t slot = x[l] & (M - 1);
            uint32_t sym = m.lut[g * M + slot];
            uint32_t e = m.fs[g][sym], f = e >> 16, st = e & 0xFFFF;
            uint32_t v = f * (x[l] >> SCALE) + slot - st;
            if(v < L) v = (v << 16) | *wp++;
            x[l] = v; zout[k] = (uint16_t)sym;
        }
        for(size_t k = a; k < b; k++){
            if(zout[k] != (uint16_t)m.E) continue;
            int l = o.lane_of[k];
            uint32_t val = x[l] & ((1u << m.n) - 1);
            uint32_t v = x[l] >> m.n;
            if(v < L) v = (v << 16) | *wp++;
            x[l] = v; zout[k] = (uint16_t)(m.E + val);
        }
    }
}

// histogram over the packed plane in RASTER order: same counts as wave order, but a linear
// scan instead of a skewed gather (5.0 -> 0.9 ns/px measured). Returns zero-order entropy in bits.
static double histogram_raster(const uint16_t* pk, size_t N, uint64_t hist[8][512]){
    for(int g=0;g<8;g++) memset(hist[g],0,512*sizeof(uint64_t));
    for(size_t j=0;j<N;j++){ uint16_t v=pk[j]; hist[v&7][v>>4]++; }
    double bits=0;
    for(int g=0;g<8;g++){ uint64_t tot=0; for(int z=0;z<512;z++) tot+=hist[g][z];
        if(!tot) continue;
        for(int z=0;z<512;z++) if(hist[g][z]) bits += (double)hist[g][z]*log2((double)tot/(double)hist[g][z]); }
    return bits;
}

// histogram in wave order (the context pass writes it); returns zero-order entropy in bits
static double histogram(const uint16_t* pk, const WaveOrder& o, uint64_t hist[8][512]){
    for(int g=0;g<8;g++) memset(hist[g],0,512*sizeof(uint64_t));
    for(size_t k=0;k<o.idx.size();k++){ uint16_t v=pk[o.idx[k]]; hist[v&7][v>>4]++; }
    double bits=0;
    for(int g=0;g<8;g++){ uint64_t tot=0; for(int z=0;z<512;z++) tot+=hist[g][z];
        if(!tot) continue;
        for(int z=0;z<512;z++) if(hist[g][z]) bits += (double)hist[g][z]*log2((double)tot/(double)hist[g][z]); }
    return bits;
}

} // namespace wrans
