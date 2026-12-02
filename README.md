# CUDA Batch Image Processing Pipeline

A C++17 and OpenCV CUDA batch image processing pipeline that executes asynchronous GPU-accelerated filtering across image directories. The pipeline chains grayscale conversion, Gaussian smoothing, Sobel edge detection, and binary thresholding inside a reusable `cv::cuda::Stream` while reusing pre-allocated device buffers and filter instances across the batch.

## Architecture

```text
Input Directory (input_images/*.{jpg,png,bmp})
        │
        ▼ (OpenCV imread)
Host Image Matrix (cv::Mat)
        │
        ▼ async upload (cv::cuda::Stream)
┌───────────────────────────────────────────────────────────┐
│                  NVIDIA GPU (OpenCV CUDA)                 │
│                                                           │
│  d_img ─> cvtColor (BGR->Gray) ─> GaussianFilter (5x5)    │
│                                         │                 │
│                                         ▼                 │
│  d_thresholded <─ threshold <─ convertTo <─ abs <─ Sobel  │
└───────────────────────────────────────────────────────────┘
        │
        ▼ async download + stream.waitForCompletion()
Output Directory (output_images/*.{jpg,png,bmp})
        │
        ├──> execution_log.txt (Timestamped per-image audit)
        └──> benchmark_results.txt (Throughput & latency summary)
```

## Key Features & Optimizations

- **Asynchronous CUDA Streams (`cv::cuda::Stream`)**: Pipelines host-to-device uploads, kernel execution, and device-to-host downloads on a dedicated CUDA stream.
- **Filter & Buffer Reuse**: Instantiates `cv::cuda::createGaussianFilter` and `cv::cuda::createSobelFilter` once before the batch loop and reuses `cv::cuda::GpuMat` allocations across images.
- **Multi-Stage Edge Detection Pipeline**:
  1. `cv::cuda::cvtColor` (BGR to 8-bit grayscale)
  2. `cv::cuda::createGaussianFilter` (5x5 smoothing, sigma = 1.5)
  3. `cv::cuda::createSobelFilter` (32-bit float X/Y gradient response)
  4. `cv::cuda::abs` + `convertTo(CV_8U)` (magnitude scaling)
  5. `cv::cuda::threshold` (binary edge map extraction)
- **CLI Configurability**: Supports custom `--input`, `--output`, and `--threshold` parameters.
- **Benchmarking & Audit Logging**: Records batch execution duration, average per-image latency, and per-file completion logs.

## Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| Core Language | C++17 / CUDA | Host orchestration and GPU stream management |
| GPU Vision | OpenCV CUDA (`core`, `cudaarithm`, `cudaimgproc`, `cudafilters`) | Hardware-accelerated filtering and `GpuMat` memory management |
| Build System | CMake (3.18+) / `nvcc` | Cross-platform C++/CUDA compilation |
| Test Tooling | Python 3.10+, OpenCV, NumPy, Pytest | Synthetic batch generation and automated verification |

## Project Structure

```text
cuda_image_processing/
|-- input_images/                  # Input image directory (gitignored contents)
|-- output_images/                 # Processed edge-map outputs (gitignored contents)
|-- scripts/
|   `-- generate_batch.py          # Synthetic batch image generator for benchmarking
|-- src/
|   `-- main.cu                    # CUDA batch processing pipeline and CLI entrypoint
|-- tests/
|   |-- __init__.py
|   `-- test_batch_generator.py    # Unit tests for batch generation & CUDA API checks
|-- .gitignore
|-- CMakeLists.txt                 # CMake build definition for image_processor
|-- LICENSE                        # MIT License
|-- pytest.ini                     # Pytest test runner configuration
|-- README.md                      # Project documentation
`-- requirements.txt               # Python dependencies for scripts and tests
```

## Prerequisites

- **NVIDIA GPU** with CUDA support
- **CUDA Toolkit** (11.0+)
- **OpenCV (4.x)** compiled with CUDA modules (`opencv_cudaarithm`, `opencv_cudaimgproc`, `opencv_cudafilters`)
- **CMake** (3.18+) and a **C++17** compiler
- **Python 3.10+** (optional, for synthetic batch generation and running tests)

## Build Instructions

### Option 1: CMake (Recommended)

```bash
git clone https://github.com/bsuryaprakash06/cuda_image_processing.git
cd cuda_image_processing

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

### Option 2: Direct `nvcc` Compilation (Linux)

```bash
nvcc src/main.cu -o image_processor $(pkg-config --cflags --libs opencv4) -std=c++17
```

## Usage

### 1. Generate a Sample Image Batch (Optional)

```bash
pip install -r requirements.txt
python scripts/generate_batch.py --count 20 --output-dir input_images
```

### 2. Run the Batch Pipeline

Run with default directories (`input_images/` -> `output_images/`):

```bash
./build/image_processor
```

Or specify custom directories and binary edge threshold:

```bash
./build/image_processor --input path/to/images --output path/to/outputs --threshold 60.0
```

| Flag | Default | Description |
|---|---|---|
| `--input`, `-i` | `input_images` | Input directory containing `.jpg`, `.jpeg`, `.png`, or `.bmp` files |
| `--output`, `-o` | `output_images` | Destination directory for thresholded edge maps |
| `--threshold`, `-t` | `50.0` | Binary threshold cutoff applied after Sobel edge extraction |

### 3. Output Artifacts

- `output_images/`: Processed binary edge maps matching input filenames.
- `benchmark_results.txt`: Appended batch throughput summary (total time and average latency per image).
- `execution_log.txt`: Timestamped execution log for diagnostics and auditing.

## Running Tests

Execute the Python verification suite:

```bash
pytest
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
