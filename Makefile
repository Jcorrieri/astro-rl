# sm_89 targets L4 GPU; requires CUDA 11.8 or newer.

NVCC ?= nvcc
ARCH ?= sm_86
PREFIX ?= $(CONDA_PREFIX)

SRC_CU  = $(wildcard src/*.cu)
SRC_CPP = $(wildcard src/*.cpp)
HEADERS = $(wildcard include/*.h) $(wildcard src/*.cuh)

NVFLAGS = -O3 -std=c++20 -arch=$(ARCH) -lineinfo -Iinclude -I$(PREFIX)/include -L$(PREFIX)/lib
LDFLAGS = -lCCfits -lcfitsio

rl_deconv: $(SRC_CU) $(SRC_CPP) $(HEADERS)
	$(NVCC) $(NVFLAGS) -o $@ $(SRC_CU) $(SRC_CPP) $(LDFLAGS)

clean:
	rm -f rl_deconv

.PHONY: clean
