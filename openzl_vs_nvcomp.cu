// nvCOMP (GPU) vs OpenZL GPU-prototype on a parquet file.
//
// Both are timed END-TO-END host->host (std::chrono wall clock): upload the
// host bytes, compress on the GPU, bring the compressed frame back to host;
// then upload it, decompress on the GPU, bring the bytes back. This matches
// OpenZL's public gpu_compress/gpu_decompress API (which is host->host, incl.
// PCIe + per-call allocation), so nvCOMP is measured the same way for fairness.
//
// Build: see build command in the run script.

#include <nvcomp/nvcompManagerFactory.hpp>
#include "pipeline.cuh"                 // OpenZL GPU prototype (namespace gpuzl)
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace nvcomp;
namespace gz = gpuzl;
using clk = std::chrono::high_resolution_clock;

#define CK(x) do{ cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); std::exit(1);} }while(0)

static const size_t CHUNK = 64*1024;
static const int    ITERS = 3;

template<class F> static double best_ms(F f){
  double best=1e30;
  for(int i=0;i<ITERS;i++){ auto a=clk::now(); f(); auto b=clk::now();
    double ms=std::chrono::duration<double,std::milli>(b-a).count(); if(ms<best) best=ms; }
  return best;
}

// ---- nvCOMP managers -------------------------------------------------------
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

// one full host->host nvCOMP compress; returns the compressed frame on host
static std::vector<uint8_t> nvc_compress(nvcompManagerBase* m, const std::vector<uint8_t>& h){
  size_t n=h.size();
  uint8_t *d_in,*d_c; CK(cudaMalloc(&d_in,n)); CK(cudaMemcpy(d_in,h.data(),n,cudaMemcpyHostToDevice));
  auto cc=m->configure_compression(n);
  CK(cudaMalloc(&d_c,cc.max_compressed_buffer_size));
  m->compress(d_in,d_c,cc); CK(cudaDeviceSynchronize());
  size_t csz=m->get_compressed_output_size(d_c);
  std::vector<uint8_t> out(csz); CK(cudaMemcpy(out.data(),d_c,csz,cudaMemcpyDeviceToHost));
  CK(cudaFree(d_in)); CK(cudaFree(d_c));
  return out;
}
static std::vector<uint8_t> nvc_decompress(nvcompManagerBase* m, const std::vector<uint8_t>& c){
  uint8_t *d_c,*d_o; CK(cudaMalloc(&d_c,c.size())); CK(cudaMemcpy(d_c,c.data(),c.size(),cudaMemcpyHostToDevice));
  auto dc=m->configure_decompression(d_c);
  CK(cudaMalloc(&d_o,dc.decomp_data_size));
  m->decompress(d_o,d_c,dc); CK(cudaDeviceSynchronize());
  std::vector<uint8_t> out(dc.decomp_data_size); CK(cudaMemcpy(out.data(),d_o,out.size(),cudaMemcpyDeviceToHost));
  CK(cudaFree(d_c)); CK(cudaFree(d_o));
  return out;
}

struct Row{ std::string engine,algo; double ratio,comp,decomp; bool ok; };

int main(int argc,char**argv){
  if(argc<2){ fprintf(stderr,"usage: %s <file>\n",argv[0]); return 1; }
  std::ifstream f(argv[1],std::ios::binary|std::ios::ate);
  if(!f){ fprintf(stderr,"open fail\n"); return 1; }
  size_t n=f.tellg(); f.seekg(0); std::vector<uint8_t> host(n);
  f.read(reinterpret_cast<char*>(host.data()),n);

  cudaDeviceProp p; int d; CK(cudaGetDevice(&d)); CK(cudaGetDeviceProperties(&p,d));
  printf("GPU: %s   file: %s   %.2f MB\n", p.name, argv[1], n/1e6);
  printf("End-to-end host->host (incl. PCIe + alloc), best of %d.\n\n", ITERS);

  std::vector<Row> rows;
  const double GB = n/1e9;

  // ---- nvCOMP ----
  for(const char* a:{"LZ4","Snappy","GDeflate","Deflate","Zstd","ANS","Bitcomp"}){
    auto m=mk(a);
    auto comp=nvc_compress(m.get(),host);                 // warm + result
    auto rec =nvc_decompress(m.get(),comp);
    bool ok = rec.size()==n && std::memcmp(rec.data(),host.data(),n)==0;
    double ct=best_ms([&]{ nvc_compress(m.get(),host); });
    double dt=best_ms([&]{ nvc_decompress(m.get(),comp); });
    rows.push_back({"nvCOMP",a,(double)n/comp.size(),GB/(ct/1e3),GB/(dt/1e3),ok});
  }

  // ---- OpenZL GPU prototype ----
  struct P{ const char* name; gz::PipelineConfig cfg; };
  std::vector<P> ps = {
    {"rans",             gz::cfg_rans_only()},
    {"delta+zz+rans/8",  gz::cfg_delta_zigzag_rans(8)},
    {"delta+zz+bitpk/8", gz::cfg_delta_zigzag_bitpack(8)},
    {"transpose+rans/8", gz::cfg_transpose_rans(8)},
    {"store",            gz::cfg_store()},
  };
  for(auto& pc:ps){
    size_t W=1; for(auto&s:pc.cfg.stages) if(s.elt_width>W) W=s.elt_width;
    if(n % W){ printf("  (skip OpenZL %-16s needs %zu-byte-aligned input -- transforms are for typed columns, not an opaque file)\n",pc.name,W); continue; }
    bool ok=false; std::string err;
    auto frame=gz::gpu_compress(host.data(),n,pc.cfg);     // warm + result
    auto rec  =gz::gpu_decompress(frame.data(),frame.size(),&ok,&err);
    bool rt = ok && rec.size()==n && std::memcmp(rec.data(),host.data(),n)==0;
    double ct=best_ms([&]{ auto fr=gz::gpu_compress(host.data(),n,pc.cfg); (void)fr; });
    double dt=best_ms([&]{ bool o; auto r=gz::gpu_decompress(frame.data(),frame.size(),&o); (void)r; });
    rows.push_back({"OpenZL-GPU",pc.name,(double)n/frame.size(),GB/(ct/1e3),GB/(dt/1e3),rt});
  }

  printf("%-11s| %-16s| %7s | %11s | %11s | %s\n","engine","algo","ratio","compress","decompress","rt");
  printf("-----------+-----------------+---------+-------------+-------------+---\n");
  for(auto&r:rows)
    printf("%-11s| %-16s| %6.2fx | %6.1f GB/s | %6.1f GB/s | %s\n",
           r.engine.c_str(),r.algo.c_str(),r.ratio,r.comp,r.decomp,r.ok?"OK":"X");
  return 0;
}
