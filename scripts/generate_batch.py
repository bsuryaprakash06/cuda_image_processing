"""Generate a synthetic batch of images for CUDA batch pipeline benchmarking."""

import argparse
from pathlib import Path
import cv2
import numpy as np


def generate_batch(
    output_dir: Path = Path("input_images"),
    count: int = 10,
    width: int = 1280,
    height: int = 720,
) -> list[Path]:
    """Create `count` synthetic BGR images with varying gradients and geometric edges."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    xv, yv = np.meshgrid(x, y)

    for idx in range(1, count + 1):
        shift = (idx * 23) % 255
        img = np.stack(
            [
                (xv + shift).astype(np.uint8),
                (yv + shift // 2).astype(np.uint8),
                np.flipud(xv),
            ],
            axis=-1,
        )
        cx = (width // 2) + ((idx * 37) % 160) - 80
        cy = (height // 2) + ((idx * 29) % 120) - 60
        radius = max(40, min(width, height) // 5)
        cv2.circle(img, (cx, cy), radius, (245, 245, 245), thickness=6)
        cv2.rectangle(img, (cx - radius, cy - radius // 2), (cx + radius, cy + radius // 2), (25, 25, 25), thickness=4)

        out_path = output_dir / f"sample_{idx:03d}.jpg"
        cv2.imwrite(str(out_path), img)
        generated.append(out_path)

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic batch images for CUDA processing.")
    parser.add_argument("--output-dir", type=Path, default=Path("input_images"), help="Target directory (default: input_images)")
    parser.add_argument("--count", type=int, default=10, help="Number of images to generate (default: 10)")
    parser.add_argument("--width", type=int, default=1280, help="Image width in pixels (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Image height in pixels (default: 720)")
    args = parser.parse_args()

    paths = generate_batch(args.output_dir, count=args.count, width=args.width, height=args.height)
    print(f"Generated {len(paths)} images in {args.output_dir}")


if __name__ == "__main__":
    main()
