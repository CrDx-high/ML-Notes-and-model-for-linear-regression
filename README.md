# ML-Notes-and-model-for-linear-regression
### 📈 Linear Regression Model — PyTorch

A simple linear regression model built from scratch using PyTorch's `nn.Module`. The model learns to predict values of a straight line by starting from random parameters and adjusting them through training.

---

## 🧠 How It Works

The model starts with **random values** for weight and bias, then uses **gradient descent** and **backpropagation** to iteratively adjust those values until they get as close as possible to the true parameters.

The target relationship the model is learning:

```
Y = 0.7 * X + 0.3
```

---

## 📁 Project Structure

```
├── linear_regression_model.py   # Full model code
├── images/
│   └── Linear_Regression.png    # Reference diagram
└── README.md
```

---

## ⚙️ Setup & Requirements

```bash
pip install torch matplotlib
```

| Dependency   | Purpose                        |
|--------------|--------------------------------|
| `torch`      | Model building & training      |
| `matplotlib` | Visualizing data & predictions |

---

## 🗂️ Dataset

Synthetically generated data using `torch.arange()`:

| Parameter    | Value  |
|--------------|--------|
| True Weight  | `0.7`  |
| True Bias    | `0.3`  |
| Range        | `0 → 1` (step `0.02`) |
| Train Split  | 80%    |
| Test Split   | 20%    |

---

## 🏗️ Model Architecture

```python
class LinearRegressionModel(nn.Module):
    def __init__(self):
        self.weights = nn.Parameter(torch.randn(1))
        self.bias    = nn.Parameter(torch.randn(1))

    def forward(self, x):
        return self.weights * x + self.bias
```

- **Input:** Single feature tensor `x`
- **Output:** Predicted value `ŷ`
- **Parameters:** `weights`, `bias` — both initialized randomly and learned through training

---

## 🔁 Training Loop

| Setting         | Value                        |
|-----------------|------------------------------|
| Loss Function   | `nn.L1Loss()` (MAE)          |
| Optimizer       | `SGD`                        |
| Learning Rate   | `0.01`                       |
| Epochs          | `200`                        |
| Random Seed     | `42`                         |

Each epoch follows this sequence:

```
1. Forward pass       → generate predictions
2. Calculate loss     → compare predictions to ground truth
3. Zero gradients     → clear previous gradient values
4. Backpropagation    → compute new gradients
5. Optimizer step     → update weights & bias
```

---

## 📊 Visualization

The `plot_prediction()` function plots three things at once:

| Color      | Data              |
|------------|-------------------|
| 🔵 Blue   | Training data     |
| 🟢 Green  | Test data         |
| 🔴 Red    | Model predictions |

---

## ▶️ Running the Model

```bash
python linear_regression_model.py
```

After 200 epochs, the learned parameters should converge close to:

```
weights ≈ 0.7
bias    ≈ 0.3
```

Verify with:

```python
model_0.state_dict()
```

---

## 📝 Key Concepts

| Concept              | Description                                                                 |
|----------------------|-----------------------------------------------------------------------------|
| `nn.Module`          | Base class for all PyTorch models                                           |
| `nn.Parameter`       | Tensor that is automatically registered as a learnable model parameter      |
| `torch.randn()`      | Generates random values from a normal distribution (mean=0, std=1)         |
| `loss_fn`            | Measures how far predictions are from the true values                       |
| `optimizer`          | Adjusts parameters based on the loss to improve predictions                 |
| `inference_mode`     | Disables gradient tracking for faster predictions at evaluation time        |
| Gradient Descent     | Algorithm that minimizes loss by stepping in the direction of the gradient  |
| Backpropagation      | Computes gradients of the loss w.r.t. each parameter using the chain rule   |
