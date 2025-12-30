# LSTM 구현 가이드

Long Short-Term Memory (LSTM)을 NumPy로 밑바닥부터 구현하는 상세 가이드입니다.

## 🎯 왜 LSTM인가?

### RNN의 문제점
- **Vanishing Gradient**: 긴 sequence에서 gradient가 0으로 수렴
- **Long-term Dependency**: 멀리 떨어진 정보 학습 불가

### LSTM의 해결책
- **Cell State (c_t)**: "컨베이어 벨트" 역할, gradient가 시간축을 따라 흐름
- **Gates**: 정보를 선택적으로 잊고, 기억하고, 출력

---

## 📐 수학적 배경

### LSTM Cell

**입력**:
- `x_t`: 현재 시점 입력 (vocab_size,)
- `h_{t-1}`: 이전 hidden state (hidden_size,)
- `c_{t-1}`: 이전 cell state (hidden_size,)

**Gates (4개)**:
```
concat = [h_{t-1}, x_t]  # (hidden_size + vocab_size,)

f_t = sigmoid(W_f @ concat + b_f)  # Forget gate
i_t = sigmoid(W_i @ concat + b_i)  # Input gate
g_t = tanh(W_g @ concat + b_g)     # Cell gate
o_t = sigmoid(W_o @ concat + b_o)  # Output gate
```

**Cell State Update**:
```
c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t
h_t = o_t ⊙ tanh(c_t)
```

**파라미터** (RNN의 4배!):
- `W_f, W_i, W_g, W_o`: (hidden_size, hidden_size + vocab_size)
- `b_f, b_i, b_g, b_o`: (hidden_size,)
- `W_hy`: (vocab_size, hidden_size) - output layer
- `b_y`: (vocab_size,)

---

## 🔨 Forward Pass 구현

### 초기화

```python
class LSTM:
    def __init__(self, vocab_size, hidden_size):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

        # Concatenated input size
        input_size = hidden_size + vocab_size

        # Xavier initialization
        scale = np.sqrt(2.0 / (input_size + hidden_size))

        # Gate weights
        self.W_f = np.random.randn(hidden_size, input_size) * scale
        self.W_i = np.random.randn(hidden_size, input_size) * scale
        self.W_g = np.random.randn(hidden_size, input_size) * scale
        self.W_o = np.random.randn(hidden_size, input_size) * scale

        # Gate biases (forget gate는 1로 초기화!)
        self.b_f = np.ones(hidden_size)   # 처음엔 모든 것을 기억
        self.b_i = np.zeros(hidden_size)
        self.b_g = np.zeros(hidden_size)
        self.b_o = np.zeros(hidden_size)

        # Output layer
        self.W_hy = np.random.randn(vocab_size, hidden_size) * np.sqrt(2.0 / (hidden_size + vocab_size))
        self.b_y = np.zeros(vocab_size)
```

### Forward Step

```python
def forward_step(self, x, h_prev, c_prev):
    """
    Args:
        x: (vocab_size,) one-hot input
        h_prev: (hidden_size,) previous hidden state
        c_prev: (hidden_size,) previous cell state

    Returns:
        h: (hidden_size,) new hidden state
        c: (hidden_size,) new cell state
        y: (vocab_size,) output logits
        cache: forward information for backward
    """
    # Concatenate input
    concat = np.concatenate([h_prev, x])

    # Compute gates
    f = self.sigmoid(np.dot(self.W_f, concat) + self.b_f)
    i = self.sigmoid(np.dot(self.W_i, concat) + self.b_i)
    g = np.tanh(np.dot(self.W_g, concat) + self.b_g)
    o = self.sigmoid(np.dot(self.W_o, concat) + self.b_o)

    # Update cell state
    c = f * c_prev + i * g

    # Compute hidden state
    c_tanh = np.tanh(c)
    h = o * c_tanh

    # Output
    y = np.dot(self.W_hy, h) + self.b_y

    # Cache for backward
    cache = (x, h_prev, c_prev, concat, f, i, g, o, c, c_tanh, h)

    return h, c, y, cache

@staticmethod
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
```

### Sequence Forward

```python
def forward(self, inputs, h0=None, c0=None):
    """
    Args:
        inputs: (seq_len, vocab_size)
        h0: (hidden_size,) initial hidden state
        c0: (hidden_size,) initial cell state

    Returns:
        outputs: (seq_len, vocab_size)
        hidden_states: (seq_len+1, hidden_size)
        cell_states: (seq_len+1, hidden_size)
        caches: list of forward caches
    """
    seq_len = inputs.shape[0]

    if h0 is None:
        h0 = np.zeros(self.hidden_size)
    if c0 is None:
        c0 = np.zeros(self.hidden_size)

    hidden_states = [h0]
    cell_states = [c0]
    outputs = []
    caches = []

    h, c = h0, c0
    for t in range(seq_len):
        h, c, y, cache = self.forward_step(inputs[t], h, c)
        hidden_states.append(h)
        cell_states.append(c)
        outputs.append(y)
        caches.append(cache)

    return np.array(outputs), np.array(hidden_states), np.array(cell_states), caches
```

---

## 🔙 Backward Pass 구현

### Backward Step

```python
def backward_step(self, dy, dh_next, dc_next, cache):
    """
    Args:
        dy: (vocab_size,) gradient from loss
        dh_next: (hidden_size,) gradient from future h
        dc_next: (hidden_size,) gradient from future c
        cache: forward pass information

    Returns:
        dh_prev: (hidden_size,) gradient to previous h
        dc_prev: (hidden_size,) gradient to previous c
        grads: dict of parameter gradients
    """
    x, h_prev, c_prev, concat, f, i, g, o, c, c_tanh, h = cache

    # Output layer gradient
    dW_hy = np.outer(dy, h)
    db_y = dy
    dh = np.dot(self.W_hy.T, dy) + dh_next

    # Output gate gradient
    do = dh * c_tanh
    do_input = do * o * (1 - o)  # sigmoid derivative

    # Cell state gradient
    dc = dh * o * (1 - c_tanh**2) + dc_next  # tanh derivative

    # Forget gate gradient
    df = dc * c_prev
    df_input = df * f * (1 - f)

    # Input gate gradient
    di = dc * g
    di_input = di * i * (1 - i)

    # Cell gate gradient
    dg = dc * i
    dg_input = dg * (1 - g**2)

    # Compute weight gradients
    dW_f = np.outer(df_input, concat)
    dW_i = np.outer(di_input, concat)
    dW_g = np.outer(dg_input, concat)
    dW_o = np.outer(do_input, concat)

    db_f = df_input
    db_i = di_input
    db_g = dg_input
    db_o = do_input

    # Gradient to concat [h_prev, x]
    dconcat = (np.dot(self.W_f.T, df_input) +
               np.dot(self.W_i.T, di_input) +
               np.dot(self.W_g.T, dg_input) +
               np.dot(self.W_o.T, do_input))

    # Split gradient
    dh_prev = dconcat[:self.hidden_size]
    dx = dconcat[self.hidden_size:]

    # Cell state gradient to previous
    dc_prev = dc * f

    grads = {
        'W_f': dW_f, 'b_f': db_f,
        'W_i': dW_i, 'b_i': db_i,
        'W_g': dW_g, 'b_g': db_g,
        'W_o': dW_o, 'b_o': db_o,
        'W_hy': dW_hy, 'b_y': db_y
    }

    return dh_prev, dc_prev, grads
```

### Sequence Backward

```python
def backward(self, dlogits, caches):
    """
    Args:
        dlogits: (seq_len, vocab_size)
        caches: list of forward caches

    Returns:
        grads: dict of accumulated gradients
    """
    seq_len = dlogits.shape[0]

    # Initialize gradient accumulators
    grads = {
        'W_f': np.zeros_like(self.W_f),
        'b_f': np.zeros_like(self.b_f),
        'W_i': np.zeros_like(self.W_i),
        'b_i': np.zeros_like(self.b_i),
        'W_g': np.zeros_like(self.W_g),
        'b_g': np.zeros_like(self.b_g),
        'W_o': np.zeros_like(self.W_o),
        'b_o': np.zeros_like(self.b_o),
        'W_hy': np.zeros_like(self.W_hy),
        'b_y': np.zeros_like(self.b_y)
    }

    dh_next = np.zeros(self.hidden_size)
    dc_next = np.zeros(self.hidden_size)

    # Backpropagate through time
    for t in reversed(range(seq_len)):
        dy = dlogits[t]
        cache = caches[t]

        dh_prev, dc_prev, step_grads = self.backward_step(dy, dh_next, dc_next, cache)

        # Accumulate gradients
        for key in grads:
            grads[key] += step_grads[key]

        dh_next = dh_prev
        dc_next = dc_prev

    return grads
```

---

## 🔍 RNN vs LSTM 비교

### Gradient Flow

**RNN**:
```
dh_{t-1} = W_hh^T @ dh_t @ diag(1 - tanh²(h_t))
         ↓
Gradient가 tanh derivative를 계속 곱함 → Vanishing!
```

**LSTM**:
```
dc_{t-1} = dc_t * f_t
         ↓
Forget gate가 1에 가까우면 → gradient가 거의 그대로 전달!
```

### 파라미터 수

```
RNN:  3 * hidden_size² + 2 * hidden_size * vocab_size
LSTM: 4 * (hidden_size² + hidden_size * vocab_size)

예) hidden_size=128, vocab_size=65
RNN:  57,730 parameters
LSTM: 164,608 parameters (~3배)
```

---

## ⚠️ LSTM 특화 주의사항

### 1. Forget Gate Bias 초기화

```python
# ✅ Good: Forget gate bias를 1로 초기화
self.b_f = np.ones(hidden_size)

# Why? 처음에는 모든 정보를 기억하게 함
```

### 2. Gradient Clipping (더 중요!)

```python
# LSTM은 파라미터가 많아서 exploding gradient 위험
clip_gradients(grads, max_norm=5.0)
```

### 3. 메모리 사용량

```python
# LSTM은 RNN보다 cache 크기가 ~2배
# (x, h_prev, c_prev, concat, f, i, g, o, c, c_tanh, h)
# Batch processing 시 메모리 주의!
```

---

## 📊 성능 예측

### LSTM의 장점

**Long-term Dependency**:
```
Sequence length = 50:  Loss ~ 1.3 (RNN보다 0.7 개선!)
Sequence length = 100: Loss ~ 1.5 (RNN은 학습 실패)
```

**생성 품질**:
```
RNN:  "ROMEO: I am the the the the"
LSTM: "ROMEO: What light through yonder window breaks?"
```

### 학습 시간

```
RNN:  1000 iterations ~ 2분
LSTM: 1000 iterations ~ 5분 (forward/backward 복잡도 증가)
```

---

## 🧪 디버깅 전략

### Gate Activation 확인

```python
# Forward 중 gate 값 확인
print(f"Forget gate mean: {f.mean():.3f}")  # 0.5~0.8 예상
print(f"Input gate mean: {i.mean():.3f}")   # 0.2~0.5 예상
print(f"Output gate mean: {o.mean():.3f}")  # 0.5~0.8 예상

# 모든 gate가 0 or 1에 saturate되면 문제!
```

### Cell State 변화

```python
# Cell state가 explode하지 않는지 확인
print(f"Cell state std: {c.std():.3f}")  # < 10 정도 유지되어야 함
```

### Gradient 확인

```python
# 각 gate별 gradient 크기 비교
for gate in ['f', 'i', 'g', 'o']:
    print(f"d{gate} norm: {np.linalg.norm(grads[f'W_{gate}']):.3f}")
```

---

## 🎯 구현 순서 추천

1. ✅ Forward pass 구현 (gate 계산 확인)
2. ✅ Shape 검증 (모든 tensor shape 확인)
3. ✅ Sanity check (작은 데이터 overfitting)
4. ✅ Backward pass 구현
5. ✅ Gradient check (numerical vs analytical)
6. ✅ Full training (RNN과 비교)

**Tip**: RNN 구현 경험이 있으면 LSTM은 "4배 반복"입니다!
