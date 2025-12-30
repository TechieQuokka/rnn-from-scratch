# Notebook 가이드

각 Jupyter Notebook의 목표와 학습 포인트를 정리합니다.

## 📓 01_tokenizer.ipynb

### 목표
- tiny-shakespeare.txt 데이터 로딩
- Character-level vocabulary 구축
- Encoding/Decoding 함수 구현

### 구현 내용
```python
class CharTokenizer:
    - chars: 고유 문자 리스트
    - char_to_idx: 문자 → 인덱스 매핑
    - idx_to_char: 인덱스 → 문자 매핑
    - vocab_size: vocabulary 크기

    - encode(text): 텍스트 → 인덱스 배열
    - decode(indices): 인덱스 배열 → 텍스트
```

### 시각화
- Vocabulary 크기 (~65 characters)
- 텍스트 길이 (~1.1M chars)
- Character 분포 히스토그램
- 샘플 텍스트 encode/decode 예제

### 예상 시간
**30분**

---

## 📓 02_rnn_forward.ipynb

### 목표
- Vanilla RNN cell forward pass 구현
- Hidden state 업데이트 메커니즘 이해

### 수학
```
h_t = tanh(W_hh @ h_{t-1} + W_xh @ x_t + b_h)
y_t = W_hy @ h_t + b_y
```

### 구현 내용
```python
class RNNCell:
    - W_xh: input → hidden weight
    - W_hh: hidden → hidden weight
    - W_hy: hidden → output weight
    - b_h, b_y: biases

    - forward(x, h_prev): (x_t, h_{t-1}) → h_t
    - step(x_seq): 전체 sequence forward
```

### 시각화
- Hidden state 값 변화
- Activation 분포
- Output logits 확인

### 예상 시간
**1시간**

---

## 📓 03_rnn_backward.ipynb

### 목표 ⭐ (가장 중요)
- Backpropagation Through Time (BPTT) 구현
- Gradient 계산 손으로 유도
- Weight 업데이트 메커니즘

### 수학
```
dL/dW_hy = Σ_t (dL/dy_t) @ h_t^T
dL/dh_t = W_hy^T @ (dL/dy_t) + dL/dh_{t+1} @ W_hh @ diag(1 - tanh²(h_t))
dL/dW_hh = Σ_t dL/dh_t @ h_{t-1}^T
dL/dW_xh = Σ_t dL/dh_t @ x_t^T
```

### 구현 내용
```python
def backward(dL_dy, hidden_states, inputs):
    """
    Args:
        dL_dy: (seq_len, batch, vocab_size)
        hidden_states: (seq_len+1, batch, hidden_size)
        inputs: (seq_len, batch, input_size)

    Returns:
        dW_xh, dW_hh, dW_hy, db_h, db_y
    """
    # Time축을 역순으로 순회하며 gradient 누적
```

### 시각화
- Gradient magnitude (층별)
- Gradient norm (시간별)
- Vanishing gradient 관찰

### 예상 시간
**2-3시간** (디버깅 포함)

---

## 📓 04_gradient_check.ipynb

### 목표
- Numerical gradient와 analytical gradient 비교
- 구현 정확도 검증

### 구현 내용
```python
def numerical_gradient(f, x, eps=1e-5):
    """
    (f(x + eps) - f(x - eps)) / (2 * eps)
    """

def gradient_check(analytic_grad, numeric_grad):
    """
    relative_error < 1e-7 이면 통과
    """
```

### 검증 항목
- ✅ W_xh gradient
- ✅ W_hh gradient
- ✅ W_hy gradient
- ✅ b_h, b_y gradient

### 예상 시간
**1시간**

---

## 📓 05_training.ipynb

### 목표
- 전체 training loop 구현
- Loss 계산 및 수렴 관찰

### 구현 내용
```python
# Hyperparameters
hidden_size = 128
seq_length = 25
learning_rate = 1e-3
num_iterations = 10000

# Training loop
for iter in range(num_iterations):
    # 1. Sample batch
    # 2. Forward pass
    # 3. Loss calculation
    # 4. Backward pass
    # 5. Gradient clipping
    # 6. Parameter update
```

### 시각화
- Loss curve (train)
- Loss curve (validation)
- Gradient norm tracking
- Sample generation (매 1000 iter)

### 예상 시간
**1시간**

---

## 📓 06_generation.ipynb

### 목표
- 학습된 모델로 텍스트 생성
- Temperature sampling 실험

### 구현 내용
```python
def generate(model, seed_text, length=200, temperature=1.0):
    """
    Temperature:
        0.5: Conservative (반복적)
        1.0: Balanced
        1.5: Creative (다양)
    """
```

### 실험
- Temperature별 생성 품질 비교
- Seed text 변화 관찰
- Top-k sampling 추가

### 예상 시간
**30분**

---

## 📓 07_lstm_forward.ipynb

### 목표
- LSTM cell forward pass 구현
- Gate 메커니즘 이해

### 수학
```
f_t = sigmoid(W_f @ [h_{t-1}, x_t] + b_f)  # Forget gate
i_t = sigmoid(W_i @ [h_{t-1}, x_t] + b_i)  # Input gate
g_t = tanh(W_g @ [h_{t-1}, x_t] + b_g)     # Cell gate
o_t = sigmoid(W_o @ [h_{t-1}, x_t] + b_o)  # Output gate

c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t
h_t = o_t ⊙ tanh(c_t)
```

### 시각화
- 각 gate activation 분포
- Cell state 변화
- RNN vs LSTM hidden state 비교

### 예상 시간
**2시간**

---

## 📓 08_lstm_backward.ipynb

### 목표 ⭐
- LSTM backpropagation 구현
- Gradient flow 개선 확인

### 구현 내용
```python
def lstm_backward(dh_next, dc_next, cache):
    """
    4개 gate gradient 계산
    → Cell state gradient
    → Weight gradient 누적
    """
```

### 시각화
- RNN vs LSTM gradient magnitude 비교
- Long-term dependency 학습 확인
- Gate별 gradient 기여도

### 예상 시간
**3-4시간** (디버깅 포함)

---

## 📋 실행 순서

```
01 → 02 → 03 → 04 → 05 → 06
                ↓
               07 → 08 → 05 (재학습) → 06 (재생성)
```

**Tip**: 04 (gradient check)를 03, 08 직후에 바로 실행하여 구현 검증!
