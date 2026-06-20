// Probe optimization headroom for GPU-trained v3:
//  (1) chunk-size sweep on a column with one backend (does bigger LZ window help text ratio?)
//  (2) per-backend ratio+decompress on raw bytes (float decompress alternatives)
#include <nvcomp/nvcompManagerFactory.hpp>
#include <cuda_runtime.h>
#include <cstdio>
#include <fstream>
#include <vector>
#include <string>
#include <memory>
using namespace nvcomp;
#define CK(x) do{cudaError_t e=(x); if(e){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));std::exit(1);} }while(0)

static cudaStream_t S; static cudaEvent_t EA,EB;
template<class F> static float ev(F body){ body(); CK(cudaStreamSynchronize(S)); float best=1e30f;
  for(int i=0;i<7;i++){ CK(cudaEventRecord(EA,S)); body(); CK(cudaEventRecord(EB,S)); CK(cudaEventSynchronize(EB));
    float ms; CK(cudaEventElapsedTime(&ms,EA,EB)); if(ms<best)best=ms;} return best; }

static std::shared_ptr<nvcompManagerBase> mk(const std::string&a,size_t cs){
  if(a=="Zstd")return std::make_shared<ZstdManager>(cs);
  if(a=="GDeflate")return std::make_shared<GdeflateManager>(cs);
  if(a=="ANS")return std::make_shared<ANSManager>(cs);
  if(a=="Bitcomp")return std::make_shared<BitcompManager>(cs);
  return nullptr;
}

int main(int argc,char**argv){
  std::string file=argv[1];
  std::ifstream f(file,std::ios::binary|std::ios::ate); size_t n=f.tellg(); f.seekg(0);
  std::vector<uint8_t> host(n); f.read((char*)host.data(),n);
  CK(cudaStreamCreate(&S)); CK(cudaEventCreate(&EA)); CK(cudaEventCreate(&EB));
  uint8_t*d_src,*dBig; CK(cudaMalloc(&d_src,n)); CK(cudaMalloc(&dBig,2*n+64));
  CK(cudaMemcpy(d_src,host.data(),n,cudaMemcpyHostToDevice));
  double GB=n/1e9;
  printf("file %s  %.1f MB\n",file.c_str(),n/1e6);
  printf("%-9s %-9s %8s %10s %10s\n","backend","chunkKB","ratio","comp GB/s","decomp GB/s");
  size_t chunks[]={64*1024,256*1024,1024*1024,4*1024*1024,16*1024*1024};
  const char* backs[]={"Zstd","GDeflate","ANS"};
  for(auto b:backs){
    for(auto cs:chunks){
      // ANS/GDeflate may cap chunk size; guard with try via max buffer call
      std::shared_ptr<nvcompManagerBase> m;
      try{ m=mk(b,cs); }catch(...){ continue; }
      decltype(m->configure_compression(n)) cc;
      try{ cc=m->configure_compression(n); }catch(...){ printf("%-9s %-9zu  (unsupported)\n",b,cs/1024); continue; }
      uint8_t*d_c; if(cudaMalloc(&d_c,cc.max_compressed_buffer_size)!=cudaSuccess){ printf("%-9s %-9zu  (oom)\n",b,cs/1024); continue;}
      float ct=ev([&]{ m->compress(d_src,d_c,cc); });
      size_t csz=m->get_compressed_output_size(d_c);
      auto dc=m->configure_decompression(d_c);
      float dt=ev([&]{ m->decompress(dBig,d_c,dc); });
      printf("%-9s %-9zu %7.2fx %9.1f %10.1f\n",b,cs/1024,(double)n/csz,GB/(ct/1e3),GB/(dt/1e3));
      cudaFree(d_c);
    }
  }
  return 0;
}
