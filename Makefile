# openzl-gpu-compress — top-level build
#
# Builds the GPU-trained benchmark engine + comparison tools against the vendored
# OpenZL GPU prototype kernels (openzl_gpu/) and system nvCOMP.
#
#   make                 # build everything
#   make bench_trained_gpu
#   make ozl             # build + run the vendored prototype's own correctness tests
#   make clean
#
# Override as needed:
#   make ARCH=sm_90                         # H100 (default sm_120 = RTX 5090/Blackwell)
#   make NVCOMP_INC=/path NVCOMP_LIB=/path  # non-standard nvCOMP install

NVCC       ?= nvcc
ARCH       ?= sm_120
NVCCFLAGS  ?= -O3 -std=c++17 -arch=$(ARCH) --expt-relaxed-constexpr
NVCOMP_INC ?= /usr/include/nvcomp
NVCOMP_LIB ?= /usr/lib/x86_64-linux-gnu
NVCOMP     := -I$(NVCOMP_INC) -L$(NVCOMP_LIB) -lnvcomp -lcudart

OZL   := openzl_gpu
OZLSRC:= $(OZL)/src
BUILD := build
HDR   := $(wildcard $(OZLSRC)/*.cuh $(OZLSRC)/*.h)
OBJ   := $(BUILD)/transforms.o $(BUILD)/rans.o $(BUILD)/pipeline.o $(BUILD)/checksum.o

BINS  := bench_trained_gpu probe_opt nvcomp_bench bench_resident openzl_vs_nvcomp

.PHONY: all clean ozl
all: $(BINS)

$(BUILD):
	@mkdir -p $(BUILD)

# vendored OpenZL GPU kernels -> objects
$(BUILD)/%.o: $(OZLSRC)/%.cu $(HDR) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# primary engine: GPU transforms (transforms.o) + nvCOMP backends
bench_trained_gpu: bench_trained_gpu.cu $(BUILD)/transforms.o
	$(NVCC) $(NVCCFLAGS) -I$(OZLSRC) $< $(BUILD)/transforms.o $(NVCOMP) -o $@

# optimization-headroom probe (nvCOMP only)
probe_opt: probe_opt.cu
	$(NVCC) $(NVCCFLAGS) $< $(NVCOMP) -o $@

# raw nvCOMP all-codecs bench (nvCOMP only)
nvcomp_bench: nvcomp_bench.cu
	$(NVCC) $(NVCCFLAGS) $< $(NVCOMP) -o $@

# device-resident nvCOMP vs OpenZL-GPU (needs full prototype pipeline)
bench_resident: bench_resident.cu $(OBJ)
	$(NVCC) $(NVCCFLAGS) -I$(OZLSRC) $< $(OBJ) $(NVCOMP) -o $@

# end-to-end (incl PCIe) nvCOMP vs OpenZL-GPU
openzl_vs_nvcomp: openzl_vs_nvcomp.cu $(OBJ)
	$(NVCC) $(NVCCFLAGS) -I$(OZLSRC) $< $(OBJ) $(NVCOMP) -o $@

# build + run the vendored prototype's standalone test/bench harness
ozl:
	$(MAKE) -C $(OZL) ARCH=$(ARCH) test

clean:
	rm -rf $(BUILD) $(BINS)
	$(MAKE) -C $(OZL) clean 2>/dev/null || true
