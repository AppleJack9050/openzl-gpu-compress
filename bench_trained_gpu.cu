// GPU-ACCELERATED "trained" OpenZL pipeline (v2: + GPU dictionary + bitpack).
//
// Trained OpenZL (CPU) wins ratio but runs at ~0.2 GB/s. Its per-column plans are
// numeric transforms (delta_int / transpose_split / zigzag / tokenize_numeric /
// range_pack) feeding an LZ+entropy backend. This runs that recipe on the GPU:
//   [transform kernels: delta/zigzag/transpose/bitpack + a Thrust dictionary]
//   -> [nvCOMP fast GPU entropy/LZ: Zstd/ANS/Bitcomp]
// all device-resident, greedily picking the best chain per column (a GPU trainer).
// Every chain is CUDA-event timed (data on GPU, excl PCIe) and round-trip verified.

#include <nvcomp/nvcompManagerFactory.hpp>
#include "transforms.cuh"
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/copy.h>
#include <thrust/sort.h>
#include <thrust/unique.h>
#include <thrust/binary_search.h>
#include <thrust/gather.h>
#include <thrust/execution_policy.h>
#include <thrust/system/cuda/execution_policy.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cstdlib>

using namespace nvcomp;
namespace gz = gpuzl;

// E2E: when set, throughput is measured END-TO-END host->host (wall-clock, incl PCIe
// H2D+D2H), the SAME measure as the CPU baseline. Unset = device-resident kernel time.
static bool E2E = false;

#define CK(x) do{ cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); std::exit(1);} }while(0)

static const size_t CHUNK = 64*1024;
static const int    K = 10;
static cudaStream_t S;
static cudaEvent_t  EA, EB;

template<class F> static float ev_best(F body){
  body(); CK(cudaStreamSynchronize(S));
  float best=1e30f;
  for(int i=0;i<K;i++){
    CK(cudaEventRecord(EA,S)); body(); CK(cudaEventRecord(EB,S)); CK(cudaEventSynchronize(EB));
    float ms; CK(cudaEventElapsedTime(&ms,EA,EB)); if(ms<best) best=ms;
  }
  return best;
}

static std::shared_ptr<nvcompManagerBase> mk(const std::string& a){
  if(a=="Zstd")    return std::make_shared<ZstdManager>(CHUNK);
  if(a=="GDeflate")return std::make_shared<GdeflateManager>(CHUNK);
  if(a=="ANS")     return std::make_shared<ANSManager>(CHUNK);
  if(a=="Bitcomp") return std::make_shared<BitcompManager>(CHUNK);
  return nullptr;
}

// ---- GPU dictionary (tokenize_numeric analog) via Thrust --------------------
// pack layout: [ dict: nuniq*sizeof(T) ][ idx: ne*Wi ]   Wi = 2 if nuniq<=65536 else 4
template<class T>
static size_t tok_build(uint8_t* src,size_t ne,uint8_t* dSort,uint32_t* dIdx32,
                        uint8_t* dPack,size_t& nuniq,int& Wi,cudaStream_t s){
  auto pol=thrust::cuda::par.on(s);
  thrust::device_ptr<T> S0((T*)src), SB((T*)dSort);
  thrust::copy(pol,S0,S0+ne,SB);
  thrust::sort(pol,SB,SB+ne);
  nuniq=thrust::unique(pol,SB,SB+ne)-SB;
  thrust::device_ptr<T> D((T*)dPack);
  thrust::copy(pol,SB,SB+nuniq,D);
  thrust::device_ptr<uint32_t> I(dIdx32);
  thrust::lower_bound(pol,D,D+nuniq,S0,S0+ne,I);
  Wi=(nuniq<=65536)?2:4;
  size_t dictBytes=nuniq*sizeof(T);
  if(Wi==2){ thrust::device_ptr<uint16_t> O((uint16_t*)(dPack+dictBytes)); thrust::copy(pol,I,I+ne,O); }
  else     { thrust::device_ptr<uint32_t> O((uint32_t*)(dPack+dictBytes)); thrust::copy(pol,I,I+ne,O); }
  return dictBytes+ne*Wi;
}
template<class T>
static void tok_unpack(uint8_t* buf,size_t ne,size_t nuniq,int Wi,uint8_t* dOut,cudaStream_t s){
  auto pol=thrust::cuda::par.on(s);
  thrust::device_ptr<T> D((T*)buf), O((T*)dOut);
  size_t dictBytes=nuniq*sizeof(T);
  if(Wi==2){ thrust::device_ptr<uint16_t> I((uint16_t*)(buf+dictBytes)); thrust::gather(pol,I,I+ne,D,O); }
  else     { thrust::device_ptr<uint32_t> I((uint32_t*)(buf+dictBytes)); thrust::gather(pol,I,I+ne,D,O); }
}

struct Row{ std::string chain,algo; double ratio,comp,decomp; bool ok; };

int main(int argc,char**argv){
  if(argc<2){ fprintf(stderr,"usage: %s <file> [elt_width=8]\n",argv[0]); return 1; }
  const int W = argc>2 ? std::atoi(argv[2]) : 8;
  // knee = pick fastest-decompress chain whose ratio >= KNEE*max-ratio.
  // arg can be a number, or "dp"/"decompress" preset (wider band -> faster decompress).
  double KNEE = 0.90; std::string mode = "balanced";
  if(argc>3){ std::string k=argv[3];
    if(k=="dp"||k=="decompress"){ KNEE=0.70; mode="decompress-priority"; }
    else KNEE=std::atof(k.c_str()); }
  std::ifstream f(argv[1],std::ios::binary|std::ios::ate);
  if(!f){ fprintf(stderr,"open fail\n"); return 1; }
  size_t n=f.tellg(); f.seekg(0); std::vector<uint8_t> host(n);
  f.read(reinterpret_cast<char*>(host.data()),n);
  const size_t ne = (W>0) ? n/W : n;
  const bool typed = (W>=1 && n%W==0);

  cudaDeviceProp p; int d; CK(cudaGetDevice(&d)); CK(cudaGetDeviceProperties(&p,d));
  CK(cudaStreamCreate(&S)); CK(cudaEventCreate(&EA)); CK(cudaEventCreate(&EB));
  const double GB=n/1e9;

  uint8_t *d_src,*dA,*dB,*dSort,*dPack,*dBig,*dOut,*dTmp; uint32_t* dIdx32;
  CK(cudaMalloc(&d_src,n)); CK(cudaMalloc(&dA,n)); CK(cudaMalloc(&dB,n));
  CK(cudaMalloc(&dSort,n)); CK(cudaMalloc(&dIdx32,ne*4+4));
  CK(cudaMalloc(&dPack,2*n+64)); CK(cudaMalloc(&dBig,2*n+64)); CK(cudaMalloc(&dOut,n));
  CK(cudaMalloc(&dTmp,2*n+64));  // composed-chain scratch (tokenize+transpose output)
  CK(cudaMemcpy(d_src,host.data(),n,cudaMemcpyHostToDevice));
  std::vector<uint8_t> back(n);
  std::vector<Row> rows;

  // ---- end-to-end (same-measure) timing setup ----
  E2E = std::getenv("E2E") != nullptr;
  const size_t XCAP = 2*n + 4096;
  uint8_t* d_xfer=nullptr; std::vector<uint8_t> hxfer;
  if(E2E){ CK(cudaMalloc(&d_xfer,XCAP)); hxfer.resize(XCAP); }
  // time a body in SECONDS. E2E => host wall-clock around H2D(inB)+body+D2H(outB)
  // (PCIe included, matches the CPU baseline); else CUDA-event kernel time.
  auto secs=[&](size_t inB,size_t outB,auto body)->double{
    if(!E2E) return ev_best(body)/1e3;
    inB=std::min(inB,XCAP); outB=std::min(outB,XCAP);
    auto run=[&]{ CK(cudaMemcpyAsync(d_xfer,hxfer.data(),inB,cudaMemcpyHostToDevice,S)); body();
                  CK(cudaMemcpyAsync(hxfer.data(),d_xfer,outB,cudaMemcpyDeviceToHost,S)); };
    run(); CK(cudaStreamSynchronize(S));
    double best=1e30;
    for(int i=0;i<K;i++){ auto t0=std::chrono::steady_clock::now(); run(); CK(cudaStreamSynchronize(S));
      double s=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(); if(s<best)best=s; }
    return best;
  };

  printf("GPU: %s   file: %s   %.2f MB   W=%d\n", p.name, argv[1], n/1e6, W);
  printf(E2E ? "GPU-trained v4 = [transforms+dict+composed chains -> nvCOMP], END-TO-END host->host (wall-clock, incl PCIe), best of %d.\n"
             : "GPU-trained v4 = [transforms+dict+composed chains on GPU, decompress-aware] -> [nvCOMP], device-resident, best of %d.\n", K);
  printf("selection: %s (knee=%.2f)\n\n", mode.c_str(), KNEE);

  // bench one chain: encode() returns ptr to transformed bytes of size nT;
  // decode_inv(buf) reconstructs dOut from decompressed buffer (size nT). ratio = n/csz.
  auto bench=[&](const std::string& chain,const std::string& algo,size_t nT,
                 std::function<uint8_t*()> encode,std::function<void(uint8_t*)> decode_inv){
    auto m=mk(algo); auto cc=m->configure_compression(nT);
    uint8_t* d_c; CK(cudaMalloc(&d_c,cc.max_compressed_buffer_size));
    { uint8_t* dT=encode(); m->compress(dT,d_c,cc); } CK(cudaStreamSynchronize(S));   // prime -> csz
    size_t csz=m->get_compressed_output_size(d_c);
    // E2E models the real column trip: upload original n bytes, transform+compress, download csz.
    double ct=secs(n,csz,[&]{ uint8_t* dT=encode(); m->compress(dT,d_c,cc); });
    auto dc=m->configure_decompression(d_c);
    double dt=secs(csz,n,[&]{ m->decompress(dBig,d_c,dc); decode_inv(dBig); });
    bool ok=(dc.decomp_data_size==nT);
    if(ok){ CK(cudaMemcpy(back.data(),dOut,n,cudaMemcpyDeviceToHost)); ok=std::memcmp(back.data(),host.data(),n)==0; }
    rows.push_back({chain,algo,(double)n/csz,GB/ct,GB/dt,ok});
    CK(cudaFree(d_c));
  };

  // transform closures (scratch dA/dB)
  auto enc_none =[&]()->uint8_t*{ return d_src; };
  auto dec_none =[&](uint8_t* b){ CK(cudaMemcpyAsync(dOut,b,n,cudaMemcpyDeviceToDevice,S)); };
  auto enc_delta=[&]()->uint8_t*{ gz::delta_encode(d_src,dA,ne,W,S); return dA; };
  auto dec_delta=[&](uint8_t* b){ gz::delta_decode(b,dOut,ne,W,S); };
  auto enc_dz   =[&]()->uint8_t*{ gz::delta_encode(d_src,dA,ne,W,S); gz::zigzag_encode(dA,dB,ne,W,S); return dB; };
  auto dec_dz   =[&](uint8_t* b){ gz::zigzag_decode(b,dA,ne,W,S); gz::delta_decode(dA,dOut,ne,W,S); };
  auto enc_tr   =[&]()->uint8_t*{ gz::transpose_encode(d_src,dA,ne,W,S); return dA; };
  auto dec_tr   =[&](uint8_t* b){ gz::transpose_decode(b,dOut,ne,W,S); };
  // composed: delta then byte-plane transpose (groups the mostly-zero high bytes of small deltas)
  auto enc_dtr  =[&]()->uint8_t*{ gz::delta_encode(d_src,dA,ne,W,S); gz::transpose_encode(dA,dB,ne,W,S); return dB; };
  auto dec_dtr  =[&](uint8_t* b){ gz::transpose_decode(b,dA,ne,W,S); gz::delta_decode(dA,dOut,ne,W,S); };

  // run a transform chain across several nvCOMP backends (Zstd=ratio, GDeflate=balance,
  // ANS=fast entropy, Bitcomp=fast) so selection can trade a little ratio for decompress.
  auto CB=[&](const std::string& ch,size_t nT,auto enc,auto dec,std::initializer_list<const char*> bks){
    for(auto b:bks) bench(ch,b,nT,enc,dec);
  };

  // ---- baseline + transform chains ----
  CB("none", n, enc_none, dec_none, {"Zstd","GDeflate","ANS","Bitcomp"});
  if(typed && W>1){
    CB("delta",        n, enc_delta, dec_delta, {"Zstd","GDeflate","ANS","Bitcomp"});
    CB("delta+zigzag", n, enc_dz,    dec_dz,    {"Zstd","GDeflate"});
    CB("transpose",    n, enc_tr,    dec_tr,    {"Zstd","GDeflate","ANS","Bitcomp"});
    CB("delta+transp", n, enc_dtr,   dec_dtr,   {"Zstd","GDeflate","ANS","Bitcomp"});

    // ---- bitpack (range_pack analog): delta -> bitpack -> backend ----
    { int nb=gz::bitpack_compute_nbits((gz::delta_encode(d_src,dA,ne,W,S),dA),ne,W,S);
      size_t outb=((ne*(size_t)nb)+7)/8;
      CB("delta+bitpack", outb,
        [&]()->uint8_t*{ gz::delta_encode(d_src,dA,ne,W,S); gz::bitpack_encode(dA,dPack,ne,W,nb,S); return dPack; },
        [&](uint8_t* b){ gz::bitpack_decode(b,dA,ne,W,nb,S); gz::delta_decode(dA,dOut,ne,W,S); },
        {"Zstd","GDeflate","ANS","Bitcomp"}); }

    // ---- GPU dictionary (tokenize) -> backend, only if it dedups meaningfully ----
    if(W==8 || W==4){
      size_t nuniq=0; int Wi=4;
      size_t packSz = (W==8) ? tok_build<uint64_t>(d_src,ne,dSort,dIdx32,dPack,nuniq,Wi,S)
                             : tok_build<uint32_t>(d_src,ne,dSort,dIdx32,dPack,nuniq,Wi,S);
      CK(cudaStreamSynchronize(S));
      if((double)nuniq/ne < 0.5){
        char tag[48]; snprintf(tag,sizeof tag,"tokenize(u%d)",Wi*8);
        CB(tag, packSz,
          [&]()->uint8_t*{ size_t u; int w; if(W==8) tok_build<uint64_t>(d_src,ne,dSort,dIdx32,dPack,u,w,S);
                           else tok_build<uint32_t>(d_src,ne,dSort,dIdx32,dPack,u,w,S); return dPack; },
          [&](uint8_t* b){ if(W==8) tok_unpack<uint64_t>(b,ne,nuniq,Wi,dOut,S);
                           else tok_unpack<uint32_t>(b,ne,nuniq,Wi,dOut,S); },
          {"Zstd","GDeflate","ANS"});

        // composed: tokenize then transpose the index stream (CPU trainer's
        // tokenize_numeric+transpose_split for clustered floats like price/quantity).
        // pack = [dict (nuniq*W)][transposed idx (ne*Wi)]; dict left as-is.
        const size_t dictB = nuniq*(size_t)W;
        char tag2[56]; snprintf(tag2,sizeof tag2,"tokenize+transp(u%d)",Wi*8);
        CB(tag2, packSz,
          [&]()->uint8_t*{ size_t u; int w;
            if(W==8) tok_build<uint64_t>(d_src,ne,dSort,dIdx32,dPack,u,w,S);
            else     tok_build<uint32_t>(d_src,ne,dSort,dIdx32,dPack,u,w,S);
            CK(cudaMemcpyAsync(dTmp,dPack,dictB,cudaMemcpyDeviceToDevice,S));
            gz::transpose_encode(dPack+dictB,dTmp+dictB,ne,w,S); return dTmp; },
          [&](uint8_t* b){
            CK(cudaMemcpyAsync(dPack,b,dictB,cudaMemcpyDeviceToDevice,S));
            gz::transpose_decode(b+dictB,dPack+dictB,ne,Wi,S);
            if(W==8) tok_unpack<uint64_t>(dPack,ne,nuniq,Wi,dOut,S);
            else     tok_unpack<uint32_t>(dPack,ne,nuniq,Wi,dOut,S); },
          {"Zstd","GDeflate","ANS"});
      }
    }
  }
  if(typed && W==1) CB("delta", n, enc_delta, dec_delta, {"Zstd","GDeflate","ANS"});

  // ---- report + pick best ratio (round-trip OK) ----
  printf("%-17s| %-8s| %7s | %12s | %12s | %s\n","transform","backend","ratio","compress","decompress","rt");
  printf("-----------------+---------+---------+--------------+--------------+---\n");
  double maxR=0; for(auto&r:rows) if(r.ok && r.ratio>maxR) maxR=r.ratio;
  // byte/string columns (W=1) decode fast already and ratio is the scarce resource
  // (no GPU string-LZ to recover it) -> never trade their ratio for decompress speed.
  const double kneeEff = (W==1) ? std::max(KNEE,0.90) : KNEE;
  // knee band = round-trip-OK chains with ratio >= kneeEff*max. Find the fastest
  // decompress in the band, then pick the HIGHEST-RATIO chain whose decompress is
  // within 10% of it: ignores decompress noise, never gives up ratio for free.
  double bandD=0; for(auto&r:rows) if(r.ok && r.ratio>=kneeEff*maxR && r.decomp>bandD) bandD=r.decomp;
  int best=-1, bestR=-1;   // best = knee pick; bestR = pure max ratio
  for(size_t i=0;i<rows.size();i++){
    auto&r=rows[i];
    printf("%-17s| %-8s| %6.2fx | %7.1f GB/s | %7.1f GB/s | %s\n",
           r.chain.c_str(),r.algo.c_str(),r.ratio,r.comp,r.decomp,r.ok?"OK":"X");
    if(r.ok && (bestR<0 || r.ratio>rows[bestR].ratio)) bestR=(int)i;
    if(r.ok && r.ratio>=kneeEff*maxR && r.decomp>=0.90*bandD &&
       (best<0 || r.ratio>rows[best].ratio)) best=(int)i;
  }
  if(best>=0)
    printf("\nBEST GPU-trained: %s -> nvCOMP %s  =  %.2fx  @ %.1f / %.1f GB/s  (%s, knee=%.2f)\n",
           rows[best].chain.c_str(),rows[best].algo.c_str(),
           rows[best].ratio,rows[best].comp,rows[best].decomp,mode.c_str(),KNEE);
  if(bestR>=0 && bestR!=best)
    printf("  max-ratio alt: %s -> nvCOMP %s = %.2fx @ %.1f / %.1f GB/s\n",
           rows[bestR].chain.c_str(),rows[bestR].algo.c_str(),
           rows[bestR].ratio,rows[bestR].comp,rows[bestR].decomp);
  return 0;
}
