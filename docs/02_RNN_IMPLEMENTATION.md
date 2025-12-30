# RNN 구현 가이드

Vanilla RNN을 NumPy로 밑바닥부터 구현하는 상세 가이드입니다.

## 📐 수학적 배경

### Forward Pass

**입력**:
- `x_t`: 현재 시점 입력 (vocab_size,)
- `h_{t-1}`: 이전 hidden state (hidden_size,)

**계산**:
```
h_t = tanh(W_hh @ h_{t-1} + W_xh @ x_t + b_h)
y_t = W_hy @ h_t + b_y
```

**파라미터**:
- `W_xh`: (hidden_size, vocab_size) - input → hidden
- `W_hh`: (hidden_size, hidden_size) - hidden → hidden
- `W_hy`: (vocab_size, hidden_size) - hidden → output
- `b_h`: (hidden_size,)
- `b_y`: (vocab_size,)

---

## 🔨 Forward Pass 구현

### 초기화

```python
class VanillaRNN:
    def __init__(self, vocab_size, hidden_size):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

        # Xavier initialization
        scale_xh = np.sqrt(2.0 / (vocab_size + hidden_size))
        scale_hh = np.sqrt(2.0 / (hidden_size + hidden_size))
        scale_hy = np.sqrt(2.0 / (hidden_size + vocab_size))

        self.W_xh = np.random.randn(hidden_size, vocab_size) * scale_xh
        self.W_hh = np.random.randn(hidden_size, hidden_size) * scale_hh
        self.W_hy = np.random.randn(vocab_size, hidden_size) * scale_hy

        self.b_h = np.zeros(hidden_size)
        self.b_y = np.zeros(vocab_size)
```

### Single Step

```python
def forward_step(self, x, h_prev):
    """
    Args:
        x: (vocab_size,) one-hot encoded input
        h_prev: (hidden_size,) previous hidden state

    Returns:
        h: (hidden_size,) new hidden state
        y: (vocab_size,) output logits
        cache: forward pass 정보 (backward용)
    """
    # Hidden state update
    h_raw = np.dot(self.W_hh, h_prev) + np.dot(self.W_xh, x) + self.b_h
    h = np.tanh(h_raw)

    # Output
    y = np.dot(self.W_hy, h) + self.b_y

    # Cache for backward
    cache = (x, h_prev, h, h_raw)

    return h, y, cache
```

### Sequence Forward

```python
def forward(self, inputs, h0=None):
    """
    Args:
        inputs: (seq_len, vocab_size) sequence of one-hot vectors
        h0: (hidden_size,) initial hidden state

    Returns:
        outputs: (seq_len, vocab_size) logits
        hidden_states: (seq_len+1, hidden_size) all hidden states
        caches: list of forward caches
    """
    seq_len = inputs.shape[0]

    if h0 is None:
        h0 = np.zeros(self.hidden_size)

    hidden_states = [h0]
    outputs = []
    caches = []

    h = h0
    for t in range(seq_len):
        h, y, cache = self.forward_step(inputs[t], h)
        hidden_states.append(h)
        outputs.append(y)
        caches.append(cache)

    return np.array(outputs), np.array(hidden_states), caches
```

---

## 🔙 Backward Pass 구현

### Backpropagation Through Time (BPTT)

**핵심 아이디어**:
- 시간 축을 **역순**으로 순회
- 각 시점의 gradient를 누적
- Future gradient가 past로 전파

### Loss Gradient

```python
def softmax_cross_entropy_loss(logits, targets):
    """
    Args:
        logits: (seq_len, vocab_size)
        targets: (seq_len,) integer indices

    Returns:
        loss: scalar
        dlogits: (seq_len, vocab_size) gradient
    """
    seq_len = logits.shape[0]

    # Softmax
    probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs /= np.sum(probs, axis=1, keepdims=True)

    # Cross-entropy loss
    loss = -np.sum(np.log(probs[np.arange(seq_len), targets] + 1e-8)) / seq_len

    # Gradient
    dlogits = probs.copy()
    dlogits[np.arange(seq_len), targets] -= 1
    dlogits /= seq_len

    return loss, dlogits
```

### Backward Step

```python
def backward_step(self, dy, dh_next, cache):
    """
    Args:
        dy: (vocab_size,) gradient from loss
        dh_next: (hidden_size,) gradient from future time step
        cache: (x, h_prev, h, h_raw) from forward

    Returns:
        dh_prev: (hidden_size,) gradient to previous hidden state
        grads: dict of parameter gradients
    """
    x, h_prev, h, h_raw = cache

    # Output layer gradient
    dW_hy = np.outer(dy, h)  # (vocab_size, hidden_size)
    db_y = dy
    dh = np.dot(self.W_hy.T, dy) + dh_next

    # tanh gradient
    dh_raw = dh * (1 - h**2)  # (hidden_size,)

    # Hidden layer gradients
    dW_hh = np.outer(dh_raw, h_prev)  # (hidden_size, hidden_size)
    dW_xh = np.outer(dh_raw, x)        # (hidden_size, vocab_size)
    db_h = dh_raw

    # Gradient to previous hidden state
    dh_prev = np.dot(self.W_hh.T, dh_raw)

    grads = {
        'W_hy': dW_hy,
        'b_y': db_y,
        'W_hh': dW_hh,
        'W_xh': dW_xh,
        'b_h': db_h
    }

    return dh_prev, grads
```

### Sequence Backward

```python
def backward(self, dlogits, caches):
    """
    Args:
        dlogits: (seq_len, vocab_size) gradient from loss
        caches: list of (x, h_prev, h, h_raw)

    Returns:
        grads: dict of accumulated parameter gradients
    """
    seq_len = dlogits.shape[0]

    # Initialize gradient accumulators
    grads = {
        'W_hy': np.zeros_like(self.W_hy),
        'b_y': np.zeros_like(self.b_y),
        'W_hh': np.zeros_like(self.W_hh),
        'W_xh': np.zeros_like(self.W_xh),
        'b_h': np.zeros_like(self.b_h)
    }

    dh_next = np.zeros(self.hidden_size)

    # Backpropagate through time (역순!)
    for t in reversed(range(seq_len)):
        dy = dlogits[t]
        cache = caches[t]

        dh_prev, step_grads = self.backward_step(dy, dh_next, cache)

        # Accumulate gradients
        for key in grads:
            grads[key] += step_grads[key]

        dh_next = dh_prev

    return grads
```

---

## ⚠️ 주의사항

### 1. Gradient Clipping

```python
def clip_gradients(grads, max_norm=5.0):
    """Prevent exploding gradients"""
    total_norm = 0
    for grad in grads.values():
        total_norm += np.sum(grad**2)
    total_norm = np.sqrt(total_norm)

    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1:
        for key in grads:
            grads[key] *= clip_coef

    return grads
```

### 2. Numerical Stability

```python
# ❌ Bad: 직접 exp 계산
probs = np.exp(logits) / np.sum(np.exp(logits))

# ✅ Good: log-sum-exp trick
logits_max = np.max(logits)
probs = np.exp(logits - logits_max)
probs /= np.sum(probs)
```

### 3. Weight Initialization

```python
# ❌ Bad: 너무 큰 초기값
W = np.random.randn(d1, d2) * 1.0  # exploding activations

# ✅ Good: Xavier/He initialization
W = np.random.randn(d1, d2) * np.sqrt(2.0 / (d1 + d2))
```

---

## 🧪 디버깅 체크리스트

### Shape 확인
```python
assert x.shape == (vocab_size,)
assert h.shape == (hidden_size,)
assert W_xh.shape == (hidden_size, vocab_size)
assert W_hh.shape == (hidden_size, hidden_size)
assert W_hy.shape == (vocab_size, hidden_size)
```

### Gradient 확인
```python
# Numerical gradient
eps = 1e-5
numerical_grad = (loss(W + eps) - loss(W - eps)) / (2 * eps)

# Analytical gradient
analytical_grad = backward(...)

# Should be < 1e-7
relative_error = np.abs(numerical_grad - analytical_grad) / (np.abs(numerical_grad) + np.abs(analytical_grad))
assert relative_error < 1e-7
```

### Sanity Check
```python
# 작은 데이터셋에서 overfitting 되는지 확인
small_data = inputs[:10]
# 100 iterations 후 loss가 거의 0이어야 함
```

---

## 📊 성능 예측

### Vanilla RNN의 한계

**Vanishing Gradient**:
- Sequence length > 20이면 gradient가 0에 수렴
- "wherefore art thou" 같은 long-term dependency 학습 불가

**실험 결과 예측**:
```
Sequence length = 10:  Loss ~ 1.2 (학습 잘 됨)
Sequence length = 25:  Loss ~ 1.5 (학습 가능)
Sequence length = 50:  Loss ~ 2.0 (학습 어려움)
Sequence length = 100: Loss ~ 2.5 (학습 실패)
```

이 한계를 **LSTM에서 해결**하게 됩니다!
