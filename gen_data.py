import argparse
from pathlib import Path, PureWindowsPath

import numpy as np
from PIL import Image
from scipy import signal


def gaussian_blur_iso(size: int, sigma: float) -> np.ndarray:
    if size <= 0 or size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd integer")
    if sigma <= 0.0:
        raise ValueError("Sigma must be positive")

    x = np.arange(-(size // 2), (size // 2) + 1, dtype=np.float32)
    xx, yy = np.meshgrid(x, x)
    psf = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    psf /= np.sum(psf)

    return psf


def read_image(img_path: str) -> np.ndarray:
    print(f"[LOG] Reading image from: {img_path}")

    with Image.open(img_path) as raw_img:
        orig_format = raw_img.format
        img = raw_img.convert("L")

    print(f"[LOG] Loaded image: format={orig_format}, size={img.size}, mode={img.mode}")

    if img.size[0] < 64 or img.size[1] < 64:
        raise ValueError(f"Image must be at least 64x64 pixels (got {img.size})")

    return np.array(img, dtype=np.float32)


def solve(blurred: np.ndarray, psf: np.ndarray, iters: int = 30, mode: str = "symm"):
    est = blurred.astype(np.float64).copy()
    psf_flip = psf[::-1, ::-1]

    for _ in range(iters):
        reblurred = signal.convolve2d(est, psf, mode="same", boundary=mode, fillvalue=0)
        ratio = blurred / (reblurred + 1e-12)
        est *= signal.convolve2d(ratio, psf_flip, mode="same", boundary=mode, fillvalue=0)

    return est


def save_array(path: Path, arr: np.ndarray) -> None:
    if arr.ndim != 2:
        raise ValueError(f"arr must be 2D (got shape {arr.shape})")
    h, w = arr.shape
    np.savetxt(path, arr, fmt="%.17g", header=f"{w} {h}", comments="")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="gen_data.py",
        description="Generate blurred PGM data for the CUDA image processor.",
    )
    parser.add_argument("filename", help="Input image path")
    parser.add_argument("-o", "--out-dir", default="data", help="Output directory")
    parser.add_argument("--kernel-size", type=int, default=15, help="Odd PSF kernel size")
    parser.add_argument("--sigma", type=float, default=2.0, help="Gaussian sigma")
    parser.add_argument("--add-noise", action="store_true", help="Add Poisson background noise")
    parser.add_argument("--solve", action="store_true", help="Run the Richardson Lucy solver for comparison")
    parser.add_argument("--iters", type=int, default=30, help="Number of iterations used when --solve is passed")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility")
    args = parser.parse_args()

    img = read_image(args.filename)
    psf = gaussian_blur_iso(args.kernel_size, args.sigma)

    print(f"[LOG] Convolving image {img.shape} with PSF {psf.shape}")
    blurred = signal.convolve2d(img, psf, mode="same")

    if args.add_noise:
        rng = np.random.default_rng(args.seed)
        blurred = rng.poisson(np.clip(blurred, 0, None)).astype(np.float32)

    out_arr = np.clip(np.rint(blurred), 0, 255).astype(np.uint8)
    out_img = Image.fromarray(out_arr, mode="L")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = PureWindowsPath(args.filename).stem
    out_path = out_dir / f"{stem}_blurred.pgm"
    psf_path = out_dir / f"{stem}_blurred.txt"

    print(f"[LOG] Saving image to: {out_path}")
    out_img.save(out_path)

    print(f"[LOG] Saving PSF to: {psf_path}")
    save_array(psf_path, psf)

    if args.solve:
        out_path = out_dir / f"{stem}_deconvolved_ref.txt";
        solved = solve(out_arr, psf, args.iters)

        print(f"[LOG] Saving solved reference to: {out_path}")

        save_array(out_path, solved)

    print("[LOG] Image and PSF saved successfully")


if __name__ == "__main__":
    main()
