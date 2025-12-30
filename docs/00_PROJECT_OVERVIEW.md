# LLM from Scratch - 프로젝트 개요

## 🎯 프로젝트 목표

NumPy/CuPy를 사용하여 Character-level Language Model을 **밑바닥부터 구현**하며 LLM의 핵심 원리를 깊이 이해한다.

## 📚 학습 목표

- Backpropagation Through Time (BPTT) 완전 이해
- RNN/LSTM의 gradient flow 메커니즘 체득
- Tensor operations과 training loop 직접 구현 경험
- Vanishing/Exploding gradient 문제 실제 경험

## 🔧 기술 스택

- **Core**: Python + NumPy
- **GPU 가속**: CuPy (선택적)
- **개발 환경**: Jupyter Notebook
- **데이터셋**: tiny-shakespeare.txt (~1.1M characters)

## 🚀 구현 범위

### Phase 1: Vanilla RNN
1. Character-level tokenizer
2. RNN forward pass
3. RNN backward pass (Backpropagation)
4. Gradient checking
5. Training loop
6. Text generation

### Phase 2: LSTM (업그레이드)
7. LSTM forward pass
8. LSTM backward pass

## 📁 프로젝트 구조

```
toy_project/
├── data/
│   └── tiny-shakespeare.txt
├── docs/
│   ├── 00_PROJECT_OVERVIEW.md       # 이 파일
│   ├── 01_NOTEBOOK_GUIDE.md         # Notebook별 설명
│   ├── 02_RNN_IMPLEMENTATION.md     # RNN 구현 가이드
│   └── 03_LSTM_IMPLEMENTATION.md    # LSTM 구현 가이드
├── notebooks/
│   ├── 01_tokenizer.ipynb
│   ├── 02_rnn_forward.ipynb
│   ├── 03_rnn_backward.ipynb
│   ├── 04_gradient_check.ipynb
│   ├── 05_training.ipynb
│   ├── 06_generation.ipynb
│   ├── 07_lstm_forward.ipynb
│   └── 08_lstm_backward.ipynb
└── src/
    └── (helper utilities)
```

## ⏱️ 예상 학습 시간

- **Phase 1 (RNN)**: 1-2주
  - Tokenizer: 30분
  - RNN Forward: 1시간
  - RNN Backward: 2-3시간 ⭐ (가장 중요)
  - Gradient Check: 1시간
  - Training: 1시간
  - Generation: 30분

- **Phase 2 (LSTM)**: 1주
  - LSTM Forward: 2시간
  - LSTM Backward: 3-4시간 ⭐

## 🎓 핵심 학습 포인트

1. **Backpropagation**: Chain rule을 손으로 계산
2. **Gradient Flow**: Vanishing/Exploding 현상 직접 관찰
3. **BPTT**: 시간 축을 따라 역전파하는 메커니즘
4. **Numerical Stability**: Gradient clipping, initialization
5. **LSTM Gates**: 왜 LSTM이 RNN보다 나은지 실험으로 확인

## 📊 성공 기준

✅ Training loss < 1.5
✅ Validation loss와 train loss gap 관찰 (overfitting)
✅ 생성된 텍스트가 읽을 만한 수준
✅ Gradient check 통과 (error < 1e-7)

## 🔗 참고 자료

- Andrej Karpathy's "The Unreasonable Effectiveness of RNNs"
- CS231n Lecture Notes on RNN/LSTM
- "Understanding LSTM Networks" - Christopher Olah
