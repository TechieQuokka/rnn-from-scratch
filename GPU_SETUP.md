# GPU Setup Guide

## CuPy 설치 (CUDA GPU 가속)

### 1. CUDA 버전 확인
```bash
nvcc --version
# 또는
nvidia-smi
```

### 2. CuPy 설치

#### CUDA 11.x
```bash
pip install cupy-cuda11x
```

#### CUDA 12.x
```bash
pip install cupy-cuda12x
```

#### ROCm (AMD GPU)
```bash
pip install cupy-rocm-5-0
```

### 3. 설치 확인
```python
import cupy as cp
print(f"CuPy version: {cp.__version__}")
print(f"CUDA available: {cp.cuda.is_available()}")
print(f"GPU device: {cp.cuda.Device(0).compute_capability}")
```

## 사용법

### 자동 GPU/CPU 선택
노트북에서 CuPy가 설치되어 있으면 자동으로 GPU를 사용하고, 없으면 CPU(NumPy)를 사용합니다.

```python
# 노트북 실행 시 자동 감지
✅ GPU (CuPy) available - using GPU acceleration
# 또는
⚠️ CuPy not found - falling back to CPU (NumPy)
```

### 성능 비교

**CPU (NumPy)**
- 약 2.1 it/s (초당 2.1 iteration)
- 5000 iterations ≈ 40분

**GPU (CuPy)**
- 약 50-100 it/s (GPU 성능에 따라 다름)
- 5000 iterations ≈ 1-2분

**속도 향상: 20-50배**

## 트러블슈팅

### CUDA Out of Memory
배치 크기나 hidden size를 줄이세요:
```python
batch_size = 16  # 32 → 16
hidden_size = 64  # 128 → 64
```

### CuPy 설치 실패
정확한 CUDA 버전에 맞는 CuPy를 설치하세요:
```bash
# CUDA 11.8
pip install cupy-cuda11x

# CUDA 12.0
pip install cupy-cuda12x
```

### GPU 인식 안됨
NVIDIA driver와 CUDA toolkit이 설치되어 있는지 확인:
```bash
nvidia-smi  # GPU 상태 확인
nvcc --version  # CUDA 버전 확인
```

## 참고 자료
- CuPy 공식 문서: https://docs.cupy.dev/
- CUDA Toolkit: https://developer.nvidia.com/cuda-downloads
