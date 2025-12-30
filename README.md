# RNN from Scratch with GPU Support

Vanilla RNN 구현을 처음부터 학습하는 프로젝트입니다. NumPy로 구현했으며 GPU 가속(CuPy)을 지원합니다.

## 특징

- ✅ **순수 NumPy 구현**: 딥러닝 프레임워크 없이 RNN의 원리 이해
- ⚡ **GPU 가속 지원**: CuPy를 사용한 20-50배 속도 향상
- 📊 **단계별 학습**: Forward/Backward pass부터 Training까지
- 🔍 **Gradient Checking**: Numerical gradient로 구현 검증

## 프로젝트 구조

```
toy_project/
├── notebooks/
│   ├── 01_forward_pass.ipynb       # Forward pass 구현
│   ├── 02_backward_pass.ipynb      # Backward pass 구현
│   ├── 03_backprop.ipynb           # Backpropagation 구현
│   ├── 04_gradient_check.ipynb     # Gradient checking
│   ├── 05_training.ipynb           # Training loop (GPU 지원!)
│   └── 06_generation.ipynb         # Text generation
├── data/
│   └── tiny-shakespeare.txt        # Shakespeare 텍스트 데이터
├── checkpoints/                    # 학습된 모델 저장
├── requirements.txt                # Python 의존성
├── GPU_SETUP.md                   # GPU 설정 가이드
└── README.md                       # 이 파일
```

## 설치

### 기본 설치 (CPU만)
```bash
pip install -r requirements.txt
```

### GPU 지원 설치
```bash
# 기본 패키지 설치
pip install -r requirements.txt

# CUDA 11.x
pip install cupy-cuda11x

# CUDA 12.x
pip install cupy-cuda12x
```

자세한 GPU 설정은 [GPU_SETUP.md](GPU_SETUP.md)를 참조하세요.

## 사용법

### 1. 데이터 준비
```bash
# tiny-shakespeare.txt가 data/ 폴더에 있는지 확인
ls data/tiny-shakespeare.txt
```

### 2. 노트북 순서대로 실행
```bash
jupyter notebook notebooks/
```

1. `01_forward_pass.ipynb` - Forward propagation 이해
2. `02_backward_pass.ipynb` - Backward propagation 구현
3. `03_backprop.ipynb` - 전체 backpropagation
4. `04_gradient_check.ipynb` - 구현 검증
5. `05_training.ipynb` - **모델 학습 (GPU 자동 감지!)**
6. `06_generation.ipynb` - 텍스트 생성

### 3. GPU 가속 확인
노트북 실행 시 다음 메시지를 확인하세요:
```
✅ GPU (CuPy) available - using GPU acceleration
```

또는 CuPy가 없으면:
```
⚠️ CuPy not found - falling back to CPU (NumPy)
```

## 성능 비교

| 환경 | 속도 | 5000 iterations 소요 시간 |
|------|------|---------------------------|
| CPU (NumPy) | ~2 it/s | ~40분 |
| GPU (CuPy) | ~50-100 it/s | ~1-2분 |

**GPU 사용 시 20-50배 빠름!**

## 학습 파라미터

`05_training.ipynb`에서 다음 파라미터를 조정할 수 있습니다:

```python
hidden_size = 128        # Hidden layer 크기
seq_length = 25          # 시퀀스 길이
batch_size = 32          # 배치 크기
learning_rate = 0.01     # 학습률
num_iterations = 5000    # 학습 반복 횟수
```

GPU 메모리가 부족하면 `batch_size`나 `hidden_size`를 줄이세요.

## 구현 세부사항

### RNN 아키텍처
- **Input**: One-hot encoded characters (vocab_size)
- **Hidden**: tanh activation (hidden_size)
- **Output**: Softmax over vocabulary
- **Loss**: Cross-entropy

### 최적화
- **Optimizer**: SGD with Momentum
- **Gradient Clipping**: 5.0 (exploding gradient 방지)
- **Initialization**: He initialization

### GPU 가속
- **자동 감지**: CuPy 설치 시 자동으로 GPU 사용
- **Fallback**: CuPy 없으면 NumPy로 자동 전환
- **메모리 관리**: 학습 중 GPU ↔ CPU 변환 최소화

## 학습 결과

학습 완료 후:
- `checkpoints/rnn_model.npz`에 모델 저장
- Loss curve, gradient norm 시각화
- Train/Validation loss 비교
- Perplexity 계산

## 트러블슈팅

### GPU Out of Memory
```python
batch_size = 16  # 32 → 16으로 감소
hidden_size = 64  # 128 → 64로 감소
```

### CuPy 설치 오류
정확한 CUDA 버전에 맞는 CuPy를 설치하세요:
```bash
nvcc --version  # CUDA 버전 확인
pip install cupy-cuda11x  # 또는 cupy-cuda12x
```

자세한 내용은 [GPU_SETUP.md](GPU_SETUP.md) 참조

## 학습 목표

이 프로젝트를 통해 다음을 배울 수 있습니다:

1. ✅ RNN의 forward/backward pass 원리
2. ✅ Backpropagation through time (BPTT)
3. ✅ Gradient checking으로 구현 검증
4. ✅ Training loop 구현
5. ✅ Gradient clipping과 optimization
6. ✅ GPU 가속의 중요성과 활용법
7. ✅ NumPy/CuPy를 사용한 효율적인 구현

## 다음 단계

Vanilla RNN의 한계를 극복하기 위해:
- **LSTM** 구현: Long-term dependency 문제 해결
- **GRU** 구현: LSTM의 간소화 버전
- **Attention** 메커니즘 추가

## 참고 자료

- [The Unreasonable Effectiveness of RNNs](http://karpathy.github.io/2015/05/21/rnn-effectiveness/)
- [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [CuPy Documentation](https://docs.cupy.dev/)

## 라이센스

MIT License
