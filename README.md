# Astro RL (Richardson-Lucy)

I extended a class project to benchmark GPU-accelerated [Richardson-Lucy Deconvolution](https://www.strollswithmydog.com/richardson-lucy-algorithm/).
Alongside several refactors, I added basic support for
[FITS (Flexible Image Transport System)](https://science.data.nasa.gov/fits).
All commits in this repository are my own. [REPORT.pdf](REPORT.pdf) describes the original
contributions and analysis. 


## Quick Start

You can access a read-only notebook for use with a GPU-enabled session in
[Google Colab](https://colab.research.google.com/drive/166q_Y9tu_JyzJI-NIPLuKYgwQeaCTj7b).

## Local Project Setup

### System Requirements

I tested the project on Ubuntu 24.04. Building requires `nvcc` and a C++20 host compiler.
Running the GPU kernels requires an NVIDIA GPU and a compatible driver.

The Makefile defaults to `ARCH=sm_86`. Check your GPU's
[compute capability](https://developer.nvidia.com/cuda/gpus) before building.
For example, use `make ARCH=sm_75` for compute capability 7.5 (NVIDIA T4).
When switching targets, run `make clean` first because Make does not track changes to `ARCH`.

### Environment Setup

Install Conda and a compatible NVIDIA driver, then run these commands from the repository root.

```bash
conda create -n astro-rl --override-channels -c conda-forge \
    python=3.12 astropy numpy pillow matplotlib scipy \
    cuda-toolkit cxx-compiler make ccfits cfitsio
conda activate astro-rl
make
```

In each new shell, run `conda activate astro-rl` before building or running the project.
For GPUs other than the default `sm_86` target, set `ARCH` as described under System Requirements.

### Local Quick Start with FITS

The generator scales the M51 image to `[0, 1]` and blurs it with a Gaussian point spread
function (PSF) to simulate an observation. The solver saves the restored image as a
32-bit floating-point FITS file in `data/`. The viewer displays both images side by side.

```bash
python scripts/gen_data.py data/M51.fits --img-type fits
./rl_deconv data/M51_obs.fits data/M51_psf.npy
python scripts/viewer.py data/M51_obs.fits data/M51_obs_out.fits
```

### Dependencies

**C++ and CUDA**

- The NVIDIA CUDA Toolkit provides `nvcc` to compile kernels and the CUDA runtime to launch
  them, manage GPU memory, and time benchmarks.
- A C++20 host compiler builds the CPU reference solver and host code through `nvcc`.
- GNU Make runs the build and links the executable.
- [CCfits](https://heasarc.gsfc.nasa.gov/fitsio/ccfits/) provides the C++ interface to FITS files.
- CFITSIO performs the underlying FITS file operations for CCfits.

**Python**

- Python runs the data generation and image viewing scripts.
- [Astropy](https://www.astropy.org/) reads FITS files and normalizes images for display.
- NumPy handles image arrays and saves test data in `.npy` format.
- Pillow loads source images for test data generation.
- Matplotlib displays images in `scripts/viewer.py`.
- SciPy provides the 2D convolution used to generate reference solutions for correctness tests.

### Building without Conda

The Makefile looks for CCfits and CFITSIO headers in `$(PREFIX)/include` and libraries in
`$(PREFIX)/lib`. It defaults to `PREFIX=$(CONDA_PREFIX)`. For a system installation under
`/usr/local`, run `make PREFIX=/usr/local`.

## SciPy Correctness Test

Generate a blurred observation, its PSF, and a SciPy reference for each sample JPEG.
Run the following from the repository root in Bash.

```bash
for image in nebula_01 pillars stars; do
    python scripts/gen_data.py "data/${image}.jpg" --solve
    ./rl_deconv "data/${image}_obs.pgm" "data/${image}_psf.npy" --unit "data/${image}_ref.npy"
done
```

`--unit` compares the C++ CPU solver with the SciPy reference in FP64. Both run 30 iterations
by default. The reference uses `scipy.signal.convolve2d` with symmetric boundaries.
The check passes when the relative L2 error is below `1e-4`.

| Image | C++ FP64 vs. SciPy relative L2 error |
| --- | ---: |
| `nebula_01` | 2.528293e-15 |
| `pillars` | 2.523227e-15 |
| `stars` | 2.579154e-15 |

The CLI prints `VERIFY UNIT PASSED` before running the optimized GPU solver. 

## GPU Benchmark

The [timing log](logs/timing.log) records two runs on an NVIDIA T4 in Google Colab.
Both used 30 iterations and a 15 × 15 Gaussian PSF with the generator's default σ of 2 pixels.

Build with `make ARCH=sm_75` for the T4. The following commands regenerate both inputs
and run the SciPy check and GPU benchmark together.

JPG/PGM:
```bash
python scripts/gen_data.py data/nebula_01.jpg
./rl_deconv data/nebula_01_obs.pgm data/nebula_01_psf.npy --benchmark
```

FITS:
```bash
python scripts/gen_data.py data/M51.fits --img-type fits
./rl_deconv data/M51_obs.fits data/M51_psf.npy --benchmark
```

`--benchmark` runs both GPU paths and checks each result against the C++ FP64 CPU
output. Each path gets five warmup runs and ten timed runs, with the estimate reset
before each run. CUDA events time the iteration loop. The input and output transfers,
estimate reset, and CPU reference calculation occur outside the timing interval.
The reported speedup divides the baseline median by the optimized median.

Times are medians for all 30 iterations. Each error is the relative L2 error of the FP32
GPU result against the FP64 CPU result.

| Image (px) | Baseline (ms) | Optimized (ms) | Speedup | Baseline error | Optimized error |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nebula_01` (450 × 450) | 18.3386 | 5.2764 | 3.48× | 1.717284e-06 | 1.717284e-06 |
| `M51` (512 × 512) | 16.7152 | 6.5889 | 2.54× | 1.568362e-06 | 1.568362e-06 |

## Limitations

- The Python generator rescales FITS intensities to `[0, 1]` before blurring, changing the
  original intensity scale. The C++ loader preserves the input scale and requires a 2D
  primary image with nonnegative pixels.
- Testing has covered only centered, odd-width Gaussian PSFs that are constant across the image.
- Benchmarks and verification used the generator's default settings without added Poisson noise.
  Use `--add-noise` to simulate Poisson noise.
- The solver loads the full image and uses three full-size GPU image buffers, limiting the
  image size that fits in GPU memory.

## Future Work

See the [Project Scope issue](https://github.com/Jcorrieri/astro-rl/issues/1).
