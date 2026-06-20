// nvCOMP high-level-interface benchmark.
// Reads a file into GPU memory and round-trips it through every nvCOMP
// compressor: compression ratio, GPU compress/decompress throughput, and a
// byte-exact round-trip correctness check.
//
// Build: nvcc -O3 -std=c++17 nvcomp_bench.cu -o nvcomp_bench \
//             -I/usr/include/nvcomp -lnvcomp -lcudart
// Run:   ./nvcomp_bench <file> [chunk_kb] [iters]

#include <nvcomp/nvcompManagerFactory.hpp>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace nvcomp;

#define CK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"CUDA error %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); \
  std::exit(1);} } while(0)

static std::shared_ptr<nvcompManagerBase>
make_manager(const std::string& a, size_t chunk, cudaStream_t s)
{
  if (a=="LZ4")      return std::make_shared<LZ4Manager>(chunk, nvcompBatchedLZ4CompressDefaultOpts,      nvcompBatchedLZ4DecompressDefaultOpts,      s);
  if (a=="Snappy")   return std::make_shared<SnappyManager>(chunk, nvcompBatchedSnappyCompressDefaultOpts, nvcompBatchedSnappyDecompressDefaultOpts,   s);
  if (a=="GDeflate") return std::make_shared<GdeflateManager>(chunk, nvcompBatchedGdeflateCompressDefaultOpts, nvcompBatchedGdeflateDecompressDefaultOpts, s);
  if (a=="Deflate")  return std::make_shared<DeflateManager>(chunk, nvcompBatchedDeflateCompressDefaultOpts, nvcompBatchedDeflateDecompressDefaultOpts, s);
  if (a=="Zstd")     return std::make_shared<ZstdManager>(chunk, nvcompBatchedZstdCompressDefaultOpts,    nvcompBatchedZstdDecompressDefaultOpts,     s);
  if (a=="ANS")      return std::make_shared<ANSManager>(chunk, nvcompBatchedANSCompressDefaultOpts,      nvcompBatchedANSDecompressDefaultOpts,      s);
  if (a=="Bitcomp")  return std::make_shared<BitcompManager>(chunk, nvcompBatchedBitcompCompressDefaultOpts, nvcompBatchedBitcompDecompressDefaultOpts, s);
  if (a=="Cascaded") {
    // Default Cascaded opts type the buffer as NVCOMP_TYPE_INT (4B); on an opaque
    // byte stream whose length isn't a multiple of 4 that corrupts the round-trip.
    // Type it as bytes for a lossless (if low-ratio) result on arbitrary data.
    nvcompBatchedCascadedCompressOpts_t co = nvcompBatchedCascadedCompressDefaultOpts;
    co.type = NVCOMP_TYPE_UCHAR;
    return std::make_shared<CascadedManager>(chunk, co, nvcompBatchedCascadedDecompressDefaultOpts, s);
  }
  if (a=="Gzip")     return std::make_shared<GzipManager>(chunk, nvcompBatchedGzipCompressDefaultOpts,    nvcompBatchedGzipDecompressDefaultOpts,     s);
  return nullptr;
}

int main(int argc, char** argv)
{
  if (argc < 2) { fprintf(stderr,"usage: %s <file> [chunk_kb=64] [iters=5]\n",argv[0]); return 1; }
  const std::string path = argv[1];
  const size_t chunk = (argc>2 ? std::stoul(argv[2]) : 64) * 1024;
  const int iters    = (argc>3 ? std::stoi(argv[3])  : 5);

  // --- read the file into host memory --------------------------------------
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) { fprintf(stderr,"cannot open %s\n",path.c_str()); return 1; }
  const size_t n = f.tellg();
  f.seekg(0);
  std::vector<uint8_t> host(n);
  f.read(reinterpret_cast<char*>(host.data()), n);

  cudaDeviceProp prop; int dev; CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&prop, dev));
  printf("GPU            : %s\n", prop.name);
  printf("Input file     : %s\n", path.c_str());
  printf("Input size     : %.2f MB (%zu bytes)\n", n/1e6, n);
  printf("Chunk size     : %zu KB   iters: %d\n\n", chunk/1024, iters);

  // --- upload once ---------------------------------------------------------
  cudaStream_t stream; CK(cudaStreamCreate(&stream));
  uint8_t *d_in=nullptr; CK(cudaMalloc(&d_in, n));
  CK(cudaMemcpy(d_in, host.data(), n, cudaMemcpyHostToDevice));

  cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  std::vector<uint8_t> back(n);

  printf("%-9s | %8s | %7s | %12s | %12s | %s\n",
         "algo","comp MB","ratio","compress","decompress","roundtrip");
  printf("%-9s-+-%8s-+-%7s-+-%12s-+-%12s-+-%s\n",
         "---------","--------","-------","------------","------------","---------");

  const char* algos[] = {"LZ4","Snappy","GDeflate","Deflate","Zstd","ANS","Bitcomp","Cascaded","Gzip"};
  for (const char* name : algos) {
    try {
      auto mgr = make_manager(name, chunk, stream);

      CompressionConfig cc = mgr->configure_compression(n);
      uint8_t* d_comp=nullptr; CK(cudaMalloc(&d_comp, cc.max_compressed_buffer_size));

      // warm-up + best-of-iters compress timing
      mgr->compress(d_in, d_comp, cc); CK(cudaStreamSynchronize(stream));
      float ct=1e30f;
      for (int i=0;i<iters;i++){
        CK(cudaEventRecord(a,stream));
        mgr->compress(d_in, d_comp, cc);
        CK(cudaEventRecord(b,stream)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms,a,b)); if(ms<ct) ct=ms;
      }
      const size_t comp_sz = mgr->get_compressed_output_size(d_comp);

      // decompress timing
      DecompressionConfig dc = mgr->configure_decompression(d_comp);
      uint8_t* d_dec=nullptr; CK(cudaMalloc(&d_dec, dc.decomp_data_size));
      mgr->decompress(d_dec, d_comp, dc); CK(cudaStreamSynchronize(stream));
      float dt=1e30f;
      for (int i=0;i<iters;i++){
        CK(cudaEventRecord(a,stream));
        mgr->decompress(d_dec, d_comp, dc);
        CK(cudaEventRecord(b,stream)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms,a,b)); if(ms<dt) dt=ms;
      }

      // round-trip correctness
      bool ok = (dc.decomp_data_size==n);
      if (ok){ CK(cudaMemcpy(back.data(), d_dec, n, cudaMemcpyDeviceToHost));
               ok = (std::memcmp(back.data(), host.data(), n)==0); }

      const double cgbs = n/(ct/1e3)/1e9, dgbs = n/(dt/1e3)/1e9;
      printf("%-9s | %8.2f | %6.2fx | %6.1f GB/s | %6.1f GB/s | %s\n",
             name, comp_sz/1e6, (double)n/comp_sz, cgbs, dgbs, ok?"OK":"MISMATCH");

      CK(cudaFree(d_comp)); CK(cudaFree(d_dec));
    } catch (const std::exception& e) {
      std::string msg = e.what();
      if (msg.find("code=11") != std::string::npos)        // nvcompErrorNotSupported
        msg = "compress unsupported on this build (decompress-only)";
      printf("%-9s | %s\n", name, msg.c_str());
    }
  }

  CK(cudaFree(d_in)); CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
  CK(cudaStreamDestroy(stream));
  return 0;
}
