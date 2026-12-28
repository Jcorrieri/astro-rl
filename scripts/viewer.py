import argparse
import matplotlib.pyplot as plt
from PIL import Image


def main():
    parser = argparse.ArgumentParser(
        description="Display two PGM images side-by-side."
    )
    parser.add_argument("observation", help="Path to the observation .pgm image")
    parser.add_argument("result", help="Path to the result .pgm image")
    args = parser.parse_args()

    obs_img = Image.open(args.observation)
    res_img = Image.open(args.result)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(obs_img, cmap="gray")
    axes[0].set_title("Observation")
    axes[0].axis("off")

    axes[1].imshow(res_img, cmap="gray")
    axes[1].set_title("Result")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

