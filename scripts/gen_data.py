import argparse
from astropy.io import fits
from pathlib import Path, PureWindowsPath

import numpy as np
from PIL import Image
from scipy import signal


def gaussian_blur_iso(size: int, sigma: float) -> np.ndarray:
    if size <= 0 or size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd integer")
    if sigma <= 0.0:
        raise ValueError("Sigma must be positive")

    x = np.arange(-(size // 2), (size // 2) + 1, dtype=np.float64)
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

    return np.array(img, dtype=np.float64)


def read_fits(fits_path: str) -> tuple[fits.Header | None, np.ndarray | None]:
    with fits.open(fits_path) as hdul:
        for hdu in hdul:
            if getattr(hdu, "header", {}).get('NAXIS') == 2:
                hdr = getattr(hdu, "header", None)
                data = getattr(hdu, "data", None)

                image = np.asarray(data, dtype=np.float64)
                if not np.isfinite(image).all():
                    raise ValueError("Image contains NaN or Inf")

                vmin, vmax = image.min(), image.max()
                if vmax == vmin:
                    raise ValueError("Constant image")

                image = (image - vmin) / (vmax - vmin) # normalize to [0, 1] to eliminate negative values
                return hdr, image

    raise ValueError("Expected 2D image data in fits object")


def save_array(path: Path, arr: np.ndarray) -> None:
    if arr.ndim != 2:
        raise ValueError(f"arr must be 2D (got shape {arr.shape})")
    np.save(path, arr)


def save_pgm(out_path: Path, arr: np.ndarray):
    out_img = Image.fromarray(arr, mode="L")
    out_img.save(out_path)


def save_fits(path: Path, arr: np.ndarray, hdr: fits.Header):
    fits.writeto(path, arr, hdr, overwrite=True)


def solve(blurred: np.ndarray, psf: np.ndarray, iters: int = 30, mode: str = "symm"):
    est = blurred.astype(np.float64).copy()
    psf_flip = psf[::-1, ::-1]

    for _ in range(iters):
        reblurred = signal.convolve2d(est, psf, mode="same", boundary=mode, fillvalue=0)
        ratio = blurred / (reblurred + 1e-12)
        est *= signal.convolve2d(ratio, psf_flip, mode="same", boundary=mode, fillvalue=0)

    return est


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="gen_data.py",
        description="Generate blurred PGM data for the CUDA image processor.",
    )
    parser.add_argument("filename", help="Input image path")
    parser.add_argument("-o", "--out-dir", default="data", help="Output directory")
    parser.add_argument("--kernel-size", type=int, default=15, help="Odd PSF kernel size")
    parser.add_argument("--img-type", type=str, default="pgm", choices=["pgm", "fits"], help="Image file type")
    parser.add_argument("--sigma", type=float, default=2.0, help="Gaussian sigma")
    parser.add_argument("--add-noise", action="store_true", help="Add Poisson background noise")
    parser.add_argument("--solve", action="store_true", help="Run the Richardson Lucy solver for comparison")
    parser.add_argument("--iters", type=int, default=30, help="Number of iterations used when --solve is passed")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility")
    args = parser.parse_args()

    hdr = None
    if args.img_type == "fits":
        hdr, img = read_fits(args.filename)
    else:
        img = read_image(args.filename)

    img = np.asarray(img, dtype=np.float64)

    psf = gaussian_blur_iso(args.kernel_size, args.sigma)

    print(f"[LOG] Convolving image {img.shape} with PSF {psf.shape}")
    blurred = signal.convolve2d(img, psf, mode="same")

    if args.add_noise:
        rng = np.random.default_rng(args.seed)
        blurred = rng.poisson(np.clip(blurred, 0, None)).astype(np.float64)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = PureWindowsPath(args.filename).stem

    if args.img_type == "fits":
        assert(hdr is not None)
        hdr['comment'] = 'Synthetic observation -- 12/19/2026'
        hdr['BITPIX'] = -32 # fp32 bitpix
        out_path = out_dir / f"{stem}_obs.fits"
        blurred = blurred.astype(np.float32) # fits is fp32
        save_fits(out_path, blurred, hdr)
    else:
        blurred = np.clip(np.rint(blurred), 0, 255).astype(np.uint8)
        out_path = out_dir / f"{stem}_obs.pgm"
        save_pgm(out_path, blurred) 

    print(f"[LOG] Saved image to: {out_path}")

    psf_path = out_dir / f"{stem}_psf.npy"
    save_array(psf_path, psf)

    print(f"[LOG] Saved PSF to: {psf_path}")

    if args.solve:
        out_path = out_dir / f"{stem}_ref.npy";
        solved = solve(blurred, psf, args.iters)

        print(f"[LOG] Saving solved reference to: {out_path}")

        save_array(out_path, solved)


if __name__ == "__main__":
    main()
