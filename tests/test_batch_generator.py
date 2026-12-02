"""Unit tests for synthetic batch generation and OpenCV CUDA source consistency."""

from pathlib import Path
import cv2

from scripts.generate_batch import generate_batch

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_generate_batch_creates_expected_count_and_dimensions(tmp_path: Path) -> None:
    paths = generate_batch(output_dir=tmp_path, count=3, width=160, height=120)

    assert len(paths) == 3
    for path in paths:
        assert path.exists()
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        assert img is not None
        assert img.shape == (120, 160, 3)


def test_cuda_source_uses_valid_opencv_cuda_apis() -> None:
    source = (REPO_ROOT / "src" / "main.cu").read_text(encoding="utf-8")

    assert "<opencv2/cudaarithm.hpp>" in source
    assert "cv::cuda::absSum(" not in source
    assert "cv::cuda::abs(" in source
    assert "cv::cuda::Stream" in source
    assert "--input" in source
    assert "--output" in source
    assert "--threshold" in source
