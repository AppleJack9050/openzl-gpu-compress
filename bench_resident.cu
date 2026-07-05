// nvCOMP vs OpenZL-GPU, DEVICE-RESIDENT throughput + ratio.
//
// Data already lives on the GPU; only the GPU work is CUDA-event timed (H2D/D2H
// excluded). This is the GPU's true processing rate -- the same methodology
// nvcomp's and OpenZL's own benchmarks use -- so the throughput reflects the
// compressors, not the PCIe bus. Ratio is the real frame size; every row is
// round-trip verified against the original bytes.

#include <nvcomp/nvcompManagerFactory.hpp>
#include "pipeline.cuh"
#include "transforms.cuh"
#include "rans.cuh"
#include "common.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <fstream>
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
static const int    K = 10;                 // timed iterations (best-of)
static cudaStream_t S;
static cudaEvent_t  EA, EB;

// CUDA-event time a device-resident body, best of K (returns ms)
template<class F> static float ev_best(F body){
  body(); CK(cudaStreamSynchronize(S));     // warm
  float best=1e30f;
  for(int i=0;i<K;i++){
    CK(cudaEventRecord(EA,S)); body(); CK(cudaEventRecord(EB,S)); CK(cudaEventSynchronize(EB));
    float ms; CK(cudaEventElapsedTime(&ms,EA,EB)); if(ms<best) best=ms;
  }
  return best;
}

struct Row{ std::string engine,algo; double ratio,comp,decomp; bool ok; };

// ---------- nvCOMP ----------
static std::shared_ptr<nvcompManagerBase> mk(const std::string& a){
  if(a=="LZ4")     return std::make_shared<LZ4Manager>(CHUNK);
  if(a=="Snappy")  return std::make_shared<SnappyManager>(CHUNK);
  if(a=="GDeflate")return std::make_shared<GdeflateManager>(CHUNK);
  if(a=="Deflate") return std::make_shared<DeflateManager>(CHUNK);
  if(a=="Zstd")    return std::make_shared<ZstdManager>(CHUNK);
  if(a=="ANS")     return std::make_shared<ANSManager>(CHUNK);
  if(a=="Bitcomp") return std::make_shared<BitcompManager>(CHUNK);
  return nullptr;
}

int main(int argc,char**argv){
  if(argc<2){ fprintf(stderr,"usage: %s <file> [elt_width=8]\n",argv[0]); return 1; }
  const int Wt = argc>2 ? std::atoi(argv[2]) : 8;     // element width for OpenZL transforms
  std::ifstream f(argv[1],std::ios::binary|std::ios::ate);
  if(!f){ fprintf(stderr,"open fail\n"); return 1; }
  size_t n=f.tellg(); f.seekg(0); std::vector<uint8_t> host(n);
  f.read(reinterpret_cast<char*>(host.data()),n);

  cudaDeviceProp p; int d; CK(cudaGetDevice(&d)); CK(cudaGetDeviceProperties(&p,d));
  CK(cudaStreamCreate(&S)); CK(cudaEventCreate(&EA)); CK(cudaEventCreate(&EB));
  const double GB=n/1e9;

  uint8_t* d_src; CK(cudaMalloc(&d_src,n)); CK(cudaMemcpy(d_src,host.data(),n,cudaMemcpyHostToDevice));
  std::vector<uint8_t> back(n);
  std::vector<Row> rows;

  // ---- end-to-end (same-measure) timing setup ----
  E2E = std::getenv("E2E") != nullptr;
  const size_t XCAP = 2*n + 4096;                 // transfer-scratch capacity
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

  printf("GPU: %s   file: %s   %.2f MB\n", p.name, argv[1], n/1e6);
  printf(E2E ? "END-TO-END host->host (wall-clock, incl PCIe), best of %d.  ratio = real frame size.\n\n"
             : "Device-resident (data on GPU, CUDA-event timed, best of %d).  ratio = real frame size.\n\n", K);

  // ===== nvCOMP =====
  for(const char* a:{"LZ4","Snappy","GDeflate","Deflate","Zstd","ANS","Bitcomp"}){
    auto m=mk(a);
    auto cc=m->configure_compression(n);
    uint8_t* d_c; CK(cudaMalloc(&d_c,cc.max_compressed_buffer_size));
    m->compress(d_src,d_c,cc); CK(cudaStreamSynchronize(S));            // prime -> csz
    size_t csz=m->get_compressed_output_size(d_c);
    double ct=secs(n,csz,[&]{ m->compress(d_src,d_c,cc); });
    auto dc=m->configure_decompression(d_c);
    uint8_t* d_o; CK(cudaMalloc(&d_o,dc.decomp_data_size));
    double dt=secs(csz,n,[&]{ m->decompress(d_o,d_c,dc); });
    bool ok=dc.decomp_data_size==n;
    if(ok){ CK(cudaMemcpy(back.data(),d_o,n,cudaMemcpyDeviceToHost)); ok=std::memcmp(back.data(),host.data(),n)==0; }
    rows.push_back({"nvCOMP",a,(double)n/csz,GB/ct,GB/dt,ok});
    CK(cudaFree(d_c)); CK(cudaFree(d_o));
  }

  // ===== OpenZL GPU prototype (device-resident stage chains) =====
  uint8_t *dA,*dB; CK(cudaMalloc(&dA,n)); CK(cudaMalloc(&dB,n));
  auto ozl_ratio=[&](const gz::PipelineConfig& cfg)->double{      // accurate frame size
    auto fr=gz::gpu_compress(host.data(),n,cfg); return (double)n/fr.size();
  };

  // -- rans-only (works on any input) --
  {
    double rr=ozl_ratio(gz::cfg_rans_only()); size_t csz=(size_t)(n/rr); if(!csz)csz=1;
    gz::RansEncoded enc;
    double ct=secs(n,csz,[&]{ gz::RansEncoded e; gz::rans_encode(d_src,n,e,S); if(e.d_packed) cudaFreeAsync(e.d_packed,S); });
    gz::rans_encode(d_src,n,enc,S); CK(cudaStreamSynchronize(S));   // keep one for decode
    double dt=secs(csz,n,[&]{ gz::rans_decode(enc.d_packed,enc.total,enc.table,enc.seg_len,enc.seg_size,enc.nb_seg,n,dA,S); });
    CK(cudaMemcpy(back.data(),dA,n,cudaMemcpyDeviceToHost));
    bool ok=std::memcmp(back.data(),host.data(),n)==0;
    rows.push_back({"OpenZL-GPU","rans",rr,GB/ct,GB/dt,ok});
    if(enc.d_packed) CK(cudaFree(enc.d_packed));
  }

  // -- typed pipelines (need elt-width-aligned input) --
  const std::string sw = "/"+std::to_string(Wt);
  if(Wt>=1 && Wt<=8 && n%Wt==0){
    const int W=Wt; const size_t ne=n/W;

    // delta + zigzag + rans
    {
      double rr=ozl_ratio(gz::cfg_delta_zigzag_rans(W)); size_t csz=(size_t)(n/rr); if(!csz)csz=1;
      auto enc_chain=[&]{ gz::delta_encode(dA,dB,ne,W,S); gz::zigzag_encode(dB,dA,ne,W,S); };
      gz::RansEncoded enc;
      double ct=secs(n,csz,[&]{ CK(cudaMemcpyAsync(dA,d_src,n,cudaMemcpyDeviceToDevice,S)); enc_chain();
                            gz::RansEncoded e; gz::rans_encode(dA,n,e,S); if(e.d_packed) cudaFreeAsync(e.d_packed,S); });
      CK(cudaMemcpy(dA,d_src,n,cudaMemcpyDeviceToDevice)); enc_chain(); gz::rans_encode(dA,n,enc,S); CK(cudaStreamSynchronize(S));
      double dt=secs(csz,n,[&]{ gz::rans_decode(enc.d_packed,enc.total,enc.table,enc.seg_len,enc.seg_size,enc.nb_seg,n,dA,S);
                            gz::zigzag_decode(dA,dB,ne,W,S); gz::delta_decode(dB,dA,ne,W,S); });
      CK(cudaMemcpy(back.data(),dA,n,cudaMemcpyDeviceToHost));
      bool ok=std::memcmp(back.data(),host.data(),n)==0;
      rows.push_back({"OpenZL-GPU","delta+zz+rans"+sw,rr,GB/ct,GB/dt,ok});
      if(enc.d_packed) CK(cudaFree(enc.d_packed));
    }

    // delta + zigzag + bitpack
    {
      double rr=ozl_ratio(gz::cfg_delta_zigzag_bitpack(W)); size_t csz=(size_t)(n/rr); if(!csz)csz=1;
      CK(cudaMemcpy(dA,d_src,n,cudaMemcpyDeviceToDevice));
      gz::delta_encode(dA,dB,ne,W,S); gz::zigzag_encode(dB,dA,ne,W,S);
      int nbits=gz::bitpack_compute_nbits(dA,ne,W,S);
      size_t outb=ceil_div(ne*(size_t)nbits,8);
      uint8_t* d_bp; CK(cudaMalloc(&d_bp,outb?outb:1));
      double ct=secs(n,csz,[&]{ CK(cudaMemcpyAsync(dA,d_src,n,cudaMemcpyDeviceToDevice,S));
                            gz::delta_encode(dA,dB,ne,W,S); gz::zigzag_encode(dB,dA,ne,W,S);
                            int nb=gz::bitpack_compute_nbits(dA,ne,W,S); gz::bitpack_encode(dA,dB,ne,W,nb,S); });
      gz::bitpack_encode(dA,d_bp,ne,W,nbits,S); CK(cudaStreamSynchronize(S));   // stable packed copy
      double dt=secs(csz,n,[&]{ gz::bitpack_decode(d_bp,dA,ne,W,nbits,S);
                            gz::zigzag_decode(dA,dB,ne,W,S); gz::delta_decode(dB,dA,ne,W,S); });
      CK(cudaMemcpy(back.data(),dA,n,cudaMemcpyDeviceToHost));
      bool ok=std::memcmp(back.data(),host.data(),n)==0;
      rows.push_back({"OpenZL-GPU","delta+zz+bitpk"+sw,rr,GB/ct,GB/dt,ok});
      CK(cudaFree(d_bp));
    }
  } else {
    printf("  (OpenZL typed pipelines need %d-byte-aligned input; only rans shown)\n\n", Wt);
  }

  printf("%-11s| %-16s| %7s | %12s | %12s | %s\n","engine","algo","ratio","compress","decompress","rt");
  printf("-----------+-----------------+---------+--------------+--------------+---\n");
  for(auto&r:rows)
    printf("%-11s| %-16s| %6.2fx | %7.1f GB/s | %7.1f GB/s | %s\n",
           r.engine.c_str(),r.algo.c_str(),r.ratio,r.comp,r.decomp,r.ok?"OK":"X");
  return 0;
}
