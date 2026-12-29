import argparse
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.visualization import simple_norm


def main():
    parser = argparse.ArgumentParser(
        description="Display two FITS images side-by-side."
    )
    parser.add_argument("observation", help="Path to the observation FITS image")
    parser.add_argument("result", help="Path to the result FITS image")
    args = parser.parse_args()

    obs_img = fits.getdata(args.observation)
    res_img = fits.getdata(args.result)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    norm = simple_norm(obs_img, "asinh", percent=99.5)

    axes[0].imshow(obs_img, cmap="gray", origin="lower", norm=norm)
    axes[0].set_title("Observation")
    axes[0].axis("off")

    axes[1].imshow(res_img, cmap="gray", origin="lower", norm=norm)
    axes[1].set_title("Result")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
