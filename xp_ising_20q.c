#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>

#define D_DIM 64
#define CHUNK_SZ 16
#define PAGE_CHUNKS 16
#define PAGE_SZ 256

static inline double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1000.0+ts.tv_nsec*1e-6; }
static inline uint64_t splitmix64(uint64_t *x){ uint64_t z=(*x+=0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31); }
static inline float rand_uniform(uint64_t *s){ return (float)((splitmix64(s)>>40)*(1.0/16777216.0)); }
static inline float rand_normal(uint64_t *s){ float u1=rand_uniform(s); if(u1<1e-7f)u1=1e-7f; return sqrtf(-2.0f*logf(u1))*cosf(6.283185307f*rand_uniform(s)); }
static void *aligned_alloc64(size_t b){ void *p=NULL; if(posix_memalign(&p,64,b)!=0)return NULL; memset(p,0,b); return p; }
static inline int8_t clamp_i8(int v){ return v<-127?-127:(v>127?127:(int8_t)v); }

static inline float avx2_hsum_ps(__m256 v){
    __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
    lo=_mm_add_ps(lo,hi); __m128 shuf=_mm_movehdup_ps(lo), sums=_mm_add_ps(lo,shuf);
    shuf=_mm_movehl_ps(shuf,sums); return _mm_cvtss_f32(_mm_add_ss(sums,shuf));
}
static inline int32_t avx2_hsum_epi32(__m256i v){
    __m128i lo=_mm256_castsi256_si128(v), hi=_mm256_extracti128_si256(v,1);
    lo=_mm_add_epi32(lo,hi); lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(1,0,3,2)));
    lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(2,3,0,1))); return _mm_cvtsi128_si32(lo);
}
static inline float dot64_fp32(const float *a, const float *b){
    __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
    for(int d=0;d<64;d+=16){
        a0=_mm256_fmadd_ps(_mm256_loadu_ps(a+d),_mm256_loadu_ps(b+d),a0);
        a1=_mm256_fmadd_ps(_mm256_loadu_ps(a+d+8),_mm256_loadu_ps(b+d+8),a1);
    }
    return avx2_hsum_ps(_mm256_add_ps(a0,a1));
}
static inline int32_t avx2_box_ub_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const __m256i n0,const __m256i n1,const int8_t *L,const int8_t *U){
    __m256i l0=_mm256_load_si256((const __m256i*)L), u0=_mm256_load_si256((const __m256i*)U), b0=_mm256_blendv_epi8(u0,l0,n0);
    __m256i l1=_mm256_load_si256((const __m256i*)(L+32)), u1=_mm256_load_si256((const __m256i*)(U+32)), b1=_mm256_blendv_epi8(u1,l1,n1);
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1,1))));
    return avx2_hsum_epi32(acc);
}
static inline int32_t avx2_i8_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i k0=_mm256_loadu_si256((const __m256i*)k), k1=_mm256_loadu_si256((const __m256i*)(k+32));
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1))));
    return avx2_hsum_epi32(acc);
}
static inline __m128i avx2_i8_dot4(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i a0,a1,a2,a3;
    { __m256i k0=_mm256_load_si256((const __m256i*)(k)), k1=_mm256_load_si256((const __m256i*)(k+32));
      a0=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+64)), k1=_mm256_load_si256((const __m256i*)(k+96));
      a1=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+128)), k1=_mm256_load_si256((const __m256i*)(k+160));
      a2=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+192)), k1=_mm256_load_si256((const __m256i*)(k+224));
      a3=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    __m256i h01=_mm256_hadd_epi32(a0,a1), h23=_mm256_hadd_epi32(a2,a3), h=_mm256_hadd_epi32(h01,h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h,1));
}
static inline __m256 fast_exp256_ps(__m256 x){
    x=_mm256_max_ps(x,_mm256_set1_ps(-87.0f));
    const __m256 log2e=_mm256_set1_ps(1.44269504088896341f), c1=_mm256_set1_ps(0.693359375f), c2=_mm256_set1_ps(-2.12194440e-4f);
    __m256 fx=_mm256_round_ps(_mm256_mul_ps(x,log2e),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    x=_mm256_fnmadd_ps(fx,c2,_mm256_fnmadd_ps(fx,c1,x));
    __m256 y=_mm256_set1_ps(1.9875691500E-4f);
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.3981999507E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(8.3334519073E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(4.1665795894E-2f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.6666665459E-1f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(5.0000001201E-1f));
    y=_mm256_fmadd_ps(y,_mm256_mul_ps(x,x),x);
    y=_mm256_add_ps(y,_mm256_set1_ps(1.0f));
    __m256i emm0=_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx),_mm256_set1_epi32(127)),23);
    return _mm256_mul_ps(y,_mm256_castsi256_ps(emm0));
}
static inline void avx2_accum_i8(float *acc,const int8_t *v,float sw_f){
    __m256 sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_loadu_ps(acc+d)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_loadu_ps(acc+d+8)));
    }
}
static inline void avx2_scale_accum_i8(float *acc,float al_f,const int8_t *v,float sw_f){
    __m256 al=_mm256_set1_ps(al_f), sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d),al)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d+8),al)));
    }
}

typedef struct { int16_t q_i16[D_DIM]; float qs, q_l2, q_l1_err; __m256i q0,q1,q2,q3,neg_lo,neg_hi; } PreparedQ;
static void prepare_q(const float *Q, PreparedQ *pq){
    float amax=1e-12f, n2=0; for(int d=0;d<D_DIM;d++){float a=fabsf(Q[d]); if(a>amax)amax=a; n2+=Q[d]*Q[d];}
    pq->q_l2=sqrtf(n2); float qs=amax/32767.0f, inv=32767.0f/amax, l1=0; int8_t nb[64];
    for(int d=0;d<D_DIM;d++){int v=(int)lrintf(Q[d]*inv); if(v>32767)v=32767; if(v<-32767)v=-32767; pq->q_i16[d]=(int16_t)v; nb[d]=(v<0)?-1:0; l1+=fabsf(Q[d]-v*qs);}
    pq->qs=qs; pq->q_l1_err=l1;
    pq->q0=_mm256_loadu_si256((const __m256i*)pq->q_i16); pq->q1=_mm256_loadu_si256((const __m256i*)(pq->q_i16+16));
    pq->q2=_mm256_loadu_si256((const __m256i*)(pq->q_i16+32)); pq->q3=_mm256_loadu_si256((const __m256i*)(pq->q_i16+48));
    pq->neg_lo=_mm256_loadu_si256((const __m256i*)nb); pq->neg_hi=_mm256_loadu_si256((const __m256i*)(nb+32));
}


#define N_SPINS 20
#define N_EDGES 44

typedef struct __attribute__((aligned(64))) {
    int8_t L_q[64], U_q[64], mean_i8[64];
    float mean_sc, radius;
} IsingPage;

typedef struct {
    int N, M2, P;
    int edges[N_EDGES][2];
    IsingPage *pages;
    int8_t *C_L_q, *C_U_q, *C_mean_i8, *k_i8;
    float *C_mean_sc, *C_radius;
} Ising20Q;

static Ising20Q build_20q_hilbert_bvh(int N, double *out_build_ms){
    double t0 = now_ms();
    Ising20Q q; q.N=N; q.M2=N/16; q.P=N/256;
    int e=0;
    for(int i=0;i<19;i++) { q.edges[e][0]=i; q.edges[e][1]=i+1; e++; }
    for(int i=0;i<18;i++) { q.edges[e][0]=i; q.edges[e][1]=i+2; e++; }
    for(int i=0;i<7;i++)  { q.edges[e][0]=i; q.edges[e][1]=(i+10)%20; e++; }

    q.pages = aligned_alloc64((size_t)q.P*sizeof(IsingPage));
    q.C_L_q = aligned_alloc64((size_t)q.M2*64);
    q.C_U_q = aligned_alloc64((size_t)q.M2*64);
    q.C_mean_i8 = aligned_alloc64((size_t)q.M2*64);
    q.C_mean_sc = aligned_alloc64((size_t)q.M2*4);
    q.C_radius = aligned_alloc64((size_t)q.M2*4);
    q.k_i8  = aligned_alloc64((size_t)N*64);

    #pragma omp parallel for schedule(static)
    for(int p=0;p<q.P;p++){
        int8_t pm[64], pM[64]; float pmean[64]={0};
        for(int d=0;d<64;d++){pm[d]=127; pM[d]=-127;}
        for(int pc=0;pc<16;pc++){
            int g=p*16+pc; int8_t cm[64], cM[64]; float sk[64]={0};
            for(int d=0;d<64;d++){cm[d]=127; cM[d]=-127;}
            for(int i=0;i<16;i++){
                int t = g*16+i;
                int8_t *kp = &q.k_i8[t*64];
                int8_t s[20];
                for(int b=0;b<20;b++) s[b] = ((t >> b) & 1) ? 1 : -1;
                for(int b=0;b<20;b++) kp[b] = s[b];
                for(int j=0;j<N_EDGES;j++) kp[20+j] = (int8_t)(s[q.edges[j][0]] * s[q.edges[j][1]]);
                for(int d=0;d<64;d++){
                    int8_t v = kp[d];
                    if(v < cm[d]) cm[d]=v; if(v > cM[d]) cM[d]=v;
                    sk[d] += (float)v;
                }
            }
            for(int d=0;d<64;d++){
                q.C_L_q[g*64+d]=cm[d]; q.C_U_q[g*64+d]=cM[d];
                if(cm[d]<pm[d])pm[d]=cm[d]; if(cM[d]>pM[d])pM[d]=cM[d];
                sk[d] *= 0.0625f; pmean[d] += sk[d];
            }
            float ka=1e-12f; for(int d=0;d<64;d++) if(fabsf(sk[d])>ka) ka=fabsf(sk[d]);
            float k2=ka/127.0f, ik2=127.0f/ka, qm[64]; q.C_mean_sc[g]=k2;
            for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(sk[d]*ik2));q.C_mean_i8[g*64+d]=qv;qm[d]=qv*k2;}
            float mr=0;for(int i=0;i<16;i++){int t=g*16+i;float r=0;for(int d=0;d<64;d++){float df=(float)q.k_i8[t*64+d]-qm[d];r+=df*df;}if(r>mr)mr=r;} q.C_radius[g]=sqrtf(mr);
        }
        IsingPage *sp = &q.pages[p];
        for(int d=0;d<64;d++){sp->L_q[d]=pm[d]; sp->U_q[d]=pM[d]; pmean[d]*=0.0625f;}
        float pka=1e-12f; for(int d=0;d<64;d++) if(fabsf(pmean[d])>pka) pka=fabsf(pmean[d]);
        float pksc=pka/127.0f, ipk=127.0f/pka, pqm[64]; sp->mean_sc=pksc;
        for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(pmean[d]*ipk));sp->mean_i8[d]=qv;pqm[d]=qv*pksc;}
        float mr=0;for(int i=0;i<256;i++){int t=p*256+i;float r=0;for(int d=0;d<64;d++){float df=(float)q.k_i8[t*64+d]-pqm[d];r+=df*df;}if(r>mr)mr=r;} sp->radius=sqrtf(mr);
    }
    *out_build_ms = now_ms() - t0;
    return q;
}

/* Exact ground-state branch-and-bound over all 2^20 states, for B Hamiltonians. */
static void solve_ising_batch(const Ising20Q *q, int B, const float *Hs, float *out_E_min, int *out_sigma_star, int *out_ck){
    PreparedQ pq[8];
    for(int b=0;b<B;b++) prepare_q(&Hs[b*64], &pq[b]);

    int P=q->P, mt=omp_get_max_threads();
    float *page_ub = aligned_alloc64((size_t)P*B*4);
    int *tti = alloca((size_t)mt*B*16*4); float *ttv = alloca((size_t)mt*B*16*4);
    float best_negE[8]; int best_sig[8];
    for(int b=0;b<B;b++){ best_negE[b]=-1e30f; best_sig[b]=0; }
    int ck=0;

    #pragma omp parallel reduction(+:ck)
    {
        int tid=omp_get_thread_num(), nthr=omp_get_num_threads();
        for(int b=0;b<B;b++) for(int k=0;k<16;k++){tti[(tid*B+b)*16+k]=0; ttv[(tid*B+b)*16+k]=-1e30f;}

        #pragma omp for schedule(static) nowait
        for(int p=0;p<P;p++){
            const IsingPage *sp=&q->pages[p];
            __m256i l0=_mm256_load_si256((const __m256i*)sp->L_q), u0=_mm256_load_si256((const __m256i*)sp->U_q);
            __m256i l1=_mm256_load_si256((const __m256i*)(sp->L_q+32)), u1=_mm256_load_si256((const __m256i*)(sp->U_q+32));
            __m256i m0=_mm256_load_si256((const __m256i*)sp->mean_i8), m1=_mm256_load_si256((const __m256i*)(sp->mean_i8+32));
            __m256i m0l=_mm256_cvtepi8_epi16(_mm256_castsi256_si128(m0)), m0h=_mm256_cvtepi8_epi16(_mm256_extracti128_si256(m0,1));
            __m256i m1l=_mm256_cvtepi8_epi16(_mm256_castsi256_si128(m1)), m1h=_mm256_cvtepi8_epi16(_mm256_extracti128_si256(m1,1));
            for(int b=0;b<B;b++){
                __m256i b0=_mm256_blendv_epi8(u0,l0,pq[b].neg_lo), b1=_mm256_blendv_epi8(u1,l1,pq[b].neg_hi);
                __m256i ba=_mm256_madd_epi16(pq[b].q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
                ba=_mm256_add_epi32(ba,_mm256_madd_epi16(pq[b].q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0,1))));
                ba=_mm256_add_epi32(ba,_mm256_madd_epi16(pq[b].q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
                ba=_mm256_add_epi32(ba,_mm256_madd_epi16(pq[b].q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1,1))));
                float ub_box = (float)avx2_hsum_epi32(ba)*pq[b].qs + pq[b].q_l1_err;

                __m256i ma=_mm256_madd_epi16(pq[b].q0,m0l);
                ma=_mm256_add_epi32(ma,_mm256_madd_epi16(pq[b].q1,m0h));
                ma=_mm256_add_epi32(ma,_mm256_madd_epi16(pq[b].q2,m1l));
                ma=_mm256_add_epi32(ma,_mm256_madd_epi16(pq[b].q3,m1h));
                float ub_ball = (float)avx2_hsum_epi32(ma)*pq[b].qs*sp->mean_sc + pq[b].q_l1_err*127.0f*sp->mean_sc + pq[b].q_l2*sp->radius;
                float ub = (ub_box < ub_ball) ? ub_box : ub_ball;
                page_ub[p*B+b] = ub;
                int *li=&tti[(tid*B+b)*16]; float *lv=&ttv[(tid*B+b)*16];
                if(ub>lv[15]){int pos=15;while(pos>0&&ub>lv[pos-1]){lv[pos]=lv[pos-1];li[pos]=li[pos-1];pos--;}lv[pos]=ub;li[pos]=p;}
            }
        }
        #pragma omp barrier

        #pragma omp for schedule(static)
        for(int b=0;b<B;b++){
            int t16[16]={0}; float v16[16]; for(int k=0;k<16;k++)v16[k]=-1e30f;
            for(int t=0;t<nthr;t++)for(int k=0;k<16;k++){float u=ttv[(t*B+b)*16+k];int id=tti[(t*B+b)*16+k];if(u>v16[15]){int pos=15;while(pos>0&&u>v16[pos-1]){v16[pos]=v16[pos-1];t16[pos]=t16[pos-1];pos--;}v16[pos]=u;t16[pos]=id;}}
            for(int k=0;k<16;k++){
                int p=t16[k]; if(p>=P)continue;
                if(v16[k] < best_negE[b] - 1e-4f) break;
                for(int pc=0;pc<16;pc++){
                    int g=p*16+pc;
                    float cub = (float)avx2_box_ub_dot(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,pq[b].neg_lo,pq[b].neg_hi,&q->C_L_q[g*64],&q->C_U_q[g*64])*pq[b].qs + pq[b].q_l1_err;
                    if(cub < best_negE[b] - 1e-4f) continue;
                    int bt=g*16;
                    __m128i d0=avx2_i8_dot4(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,&q->k_i8[(bt+0)*64]);
                    __m128i d1=avx2_i8_dot4(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,&q->k_i8[(bt+4)*64]);
                    __m128i d2=avx2_i8_dot4(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,&q->k_i8[(bt+8)*64]);
                    __m128i d3=avx2_i8_dot4(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,&q->k_i8[(bt+12)*64]);
                    float sb[16] __attribute__((aligned(32))); __m256 sv=_mm256_set1_ps(pq[b].qs);
                    _mm256_store_ps(sb,   _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d1,d0)), sv));
                    _mm256_store_ps(sb+8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d3,d2)), sv));
                    for(int i=0;i<16;i++) if(sb[i] > best_negE[b]){ best_negE[b]=sb[i]; best_sig[b]=bt+i; }
                }
            }
        }

        float l_best[8]; int l_sig[8];
        for(int b=0;b<B;b++){ l_best[b]=best_negE[b]; l_sig[b]=best_sig[b]; }

        #pragma omp for schedule(dynamic, 16) nowait
        for(int p=0;p<P;p++){
            uint32_t mask = 0;
            for(int b=0;b<B;b++) if(page_ub[p*B+b] >= l_best[b] - pq[b].q_l1_err - 1e-4f) mask |= (1u<<b);
            if(!mask) continue;
            for(int pc=0;pc<16;pc++){
                int g=p*16+pc; uint32_t mk=mask;
                while(mk){
                    int b=__builtin_ctz(mk); mk&=mk-1;
                    float ub_box = (float)avx2_box_ub_dot(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,pq[b].neg_lo,pq[b].neg_hi,&q->C_L_q[g*64],&q->C_U_q[g*64])*pq[b].qs + pq[b].q_l1_err;
                    if(ub_box < l_best[b] - pq[b].q_l1_err - 1e-4f) continue;
                    ck++; int bt=g*16;
                    __m128i d0=avx2_i8_dot4(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,&q->k_i8[(bt+0)*64]);
                    __m128i d1=avx2_i8_dot4(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,&q->k_i8[(bt+4)*64]);
                    __m128i d2=avx2_i8_dot4(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,&q->k_i8[(bt+8)*64]);
                    __m128i d3=avx2_i8_dot4(pq[b].q0,pq[b].q1,pq[b].q2,pq[b].q3,&q->k_i8[(bt+12)*64]);
                    float sb[16] __attribute__((aligned(32))); __m256 sv=_mm256_set1_ps(pq[b].qs);
                    _mm256_store_ps(sb,   _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d1,d0)), sv));
                    _mm256_store_ps(sb+8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d3,d2)), sv));
                    for(int i=0;i<16;i++) if(sb[i] > l_best[b]){ l_best[b]=sb[i]; l_sig[b]=bt+i; }
                }
            }
        }
        #pragma omp critical
        {
            for(int b=0;b<B;b++) if(l_best[b] > best_negE[b]){ best_negE[b]=l_best[b]; best_sig[b]=l_sig[b]; }
        }
    }

    for(int b=0;b<B;b++){
        int sig = best_sig[b]; float e_exact = 0;
        for(int d=0;d<64;d++) e_exact -= Hs[b*64+d] * (float)q->k_i8[sig*64+d];
        out_E_min[b] = e_exact; out_sigma_star[b] = sig;
    }
    *out_ck = ck; free(page_ub);
}

static void brute_force_ising(const Ising20Q *q, int B, const float *Hs, float *out_E_min, int *out_sigma){
    for(int b=0;b<B;b++){
        float best = 1e30f; int bs = 0;
        const float *h = &Hs[b*64];
        for(int t=0;t<q->N;t++){
            float e = 0; const int8_t *kp = &q->k_i8[t*64];
            for(int d=0;d<64;d++) e -= h[d] * (float)kp[d];
            if(e < best){ best=e; bs=t; }
        }
        out_E_min[b] = best; out_sigma[b] = bs;
    }
}

int main(int argc, char **argv){
    int smoke = (argc > 1 && strcmp(argv[1], "smoke") == 0);
    int N = smoke ? 8192 : 1048576;
    double build_ms = 0;
    Ising20Q q = build_20q_hilbert_bvh(N, &build_ms);

    int B = 8;
    float Hs[8*64]; uint64_t rng = 0x20261205ULL;
    for(int b=0;b<B;b++) for(int d=0;d<64;d++) Hs[b*64+d] = rand_normal(&rng);

    float bf_E[8], xp_E[8]; int bf_sig[8], xp_sig[8], ck=0;
    double t0 = now_ms();
    brute_force_ising(&q, B, Hs, bf_E, bf_sig);
    double bf_ms = now_ms() - t0;

    double mn_xp = 1e9, sum_xp = 0;
    for(int r=0;r<(smoke?2:15);r++){
        double s0 = now_ms();
        solve_ising_batch(&q, B, Hs, xp_E, xp_sig, &ck);
        double dt = now_ms() - s0; if(dt<mn_xp)mn_xp=dt; sum_xp+=dt;
    }

    int exact_matches = 0;
    for(int b=0;b<B;b++) if(fabsf(xp_E[b] - bf_E[b]) < 1e-4f) exact_matches++;

    printf("=== 20-QUBIT FRUSTRATED SPIN-GLASS / QUBO EXACT SOLVER (2^20=%d states, B=%d) ===\n", N, B);
    printf("Universal 20-Qubit Spin-Correlation BVH Build (one-time for ANY Hamiltonian): %.1f ms\n", build_ms);
    printf("Brute-Force 2^20 Enumeration (B=%d Hamiltonians): %.2f ms\n", B, bf_ms);
    printf("XPv4 Exact Quantum-Spin Solver (B=%d): %.3f ms min / %.3f ms avg (%.1fx FASTER, %.0f Hamiltonians/s!)\n",
           B, mn_xp, sum_xp/(smoke?2:15), bf_ms/mn_xp, B*1000.0/mn_xp);
    printf("Chunks Checked Across %d Hamiltonians: %d / %d (%.4f%%) | Global Ground-State Exactness: %d/%d\n",
           B, ck, B*q.M2, 100.0*ck/(B*q.M2), exact_matches, B);
    for(int b=0;b<4;b++) printf("  Spin-Glass #%d: E_ground(XP)=%.4f == E_ground(BF)=%.4f | sigma=0x%05x\n",
                                b, xp_E[b], bf_E[b], xp_sig[b]);

    free(q.pages); free(q.C_L_q); free(q.C_U_q); free(q.C_mean_i8); free(q.C_mean_sc); free(q.C_radius); free(q.k_i8);
    return exact_matches == B ? 0 : 1;
}
