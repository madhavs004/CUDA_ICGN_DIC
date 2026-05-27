
#!/bin/bash
# Test script for NVIDIA DGX Station
# This script compiles and runs the DIC code on the DGX

set -e

echo "=== NVIDIA DGX Station DIC Test ==="
echo "Date: $(date)"
echo ""

# Check CUDA availability
echo "Checking CUDA..."
nvidia-smi
nvcc --version
echo ""

# Get GPU info
echo "GPU Information:"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
echo ""

# Build the project
echo "Building project..."
cd "$(dirname "$0")"
mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
echo ""

# Check if video file exists
VIDEO_FILE="../DIC_2.mpg"
if [ ! -f "$VIDEO_FILE" ]; then
    echo "Warning: Video file $VIDEO_FILE not found"
    echo "You may need to provide a video file as argument"
    VIDEO_FILE="${1:-../DIC_2.mpg}"
fi

# Run the benchmark
echo "Running DIC benchmark..."
echo "Video: $VIDEO_FILE"
echo ""

# Run with output redirected to file
OUTPUT_FILE="../dgx_benchmark_results_$(date +%Y%m%d_%H%M%S).txt"
./cuda_dic "$VIDEO_FILE" 2>&1 | tee "$OUTPUT_FILE"

echo ""
echo "=== Benchmark Complete ==="
echo "Results saved to: $OUTPUT_FILE"
echo ""

# Extract key metrics
if [ -f "$OUTPUT_FILE" ]; then
    echo "=== Key Metrics ==="
    grep -E "(FPS|Roofline|GPU:|Bound:|Efficiency:)" "$OUTPUT_FILE" | head -20
fi
