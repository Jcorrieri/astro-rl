# image-processing-cuda

## Data Generation

```bash
$ python gen_data.py path/to/input.jpg -o <output_dir> --kernel-size <size> --sigma <sigma> --seed <seed>
```

This produces:
- `<stem>_blurred.pgm` — the blurred 8-bit grayscale image.
- `<stem>_blurred.txt` — the PSF kernel saved as a 2D text array (`<width> <height>` header followed by full-precision values).

### Optional Flags

- `--add-noise` — add Poisson background noise (controlled by `--seed`, default `42`).
- `--solve` — run a `float64` Richardson-Lucy reference solver and save the raw output to `<stem>_deconvolved_ref.txt` for unit testing.
- `--iters <n>` — number of Richardson-Lucy iterations when `--solve` is passed (default: `30`).

Example (generating test data + reference solution):
```bash
$ python gen_data.py data/nebula_01.jpg --kernel-size 9 --sigma 2 --solve --iters 100
```

### Environment Creation

With conda:

```bash
$ conda create -n myenv python numpy scipy pillow
```

Or, with pip:

```bash
$ python -m venv /path/to/venv
$ source /path/to/venv/bin/activate$ pip install numpy scipy pillow
```

## Usage

### Build

```bash
$ make clean && make
```

### Run

```bash
$ ./rl_deconv <input.pgm> <kernel.txt> [--iters <n>] [--unit <ref.txt>]
```

- `--iters <n>` — number of Richardson-Lucy iterations (default: `30`).
- `--unit <ref.txt>` — verify the `double`-precision CPU output against a reference `.txt` array using relative L2 error (`MAX_TOL = 1e-5`).
- `--bench-e2e` — use if you want to measure end-to-end gpu vs cpu speed without kernel benchmarks.

The deconvolved 8-bit image is written to `data/<stem>_deconvolved.pgm` (currently disabled).

Example:
```bash
$ ./rl_deconv data/nebula_01_blurred.pgm data/nebula_01_blurred.txt --iters 100 --unit data/nebula_01_deconvolved_ref.txt
```
