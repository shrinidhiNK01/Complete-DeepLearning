# PyTorch and Deep Learning Complete Notes

Date: 2026-07-09

These notes are written in simple English from beginner to advanced level. They cover PyTorch, deep learning, model training, computer vision, NLP, transformers, generative models, MLOps, deployment, debugging, and interview preparation.

The goal is not only to memorize code. The goal is to understand:

- what deep learning is trying to do
- how tensors represent data
- how neural networks learn
- how PyTorch connects tensors, gradients, models, losses, and optimizers
- how to build, train, evaluate, save, load, debug, and deploy models
- how modern deep learning systems are built in practice

Official references checked while preparing these notes:

- PyTorch documentation: https://docs.pytorch.org/docs/stable/index.html
- PyTorch tensors: https://docs.pytorch.org/docs/stable/tensors.html
- PyTorch autograd: https://docs.pytorch.org/docs/stable/autograd.html
- PyTorch `torch.nn`: https://docs.pytorch.org/docs/stable/nn.html
- PyTorch data utilities: https://docs.pytorch.org/docs/stable/data.html
- PyTorch beginner tutorials: https://docs.pytorch.org/tutorials/beginner/basics/intro.html
- TorchVision documentation: https://docs.pytorch.org/vision/stable/index.html

---

## 1. What Is Artificial Intelligence?

Artificial intelligence means making machines perform tasks that normally require human intelligence.

Examples:

- recognizing a face in an image
- translating English to Hindi
- detecting spam email
- recommending videos
- driving a car
- answering questions
- generating images
- detecting fraud

AI is a broad field.

```text
Artificial Intelligence
  Machine Learning
    Deep Learning
      CNNs, RNNs, Transformers, GANs, Diffusion models
```

### 1.1 AI vs Machine Learning vs Deep Learning

AI:

- broad idea of machines doing intelligent tasks
- can include rules, search, logic, planning, and learning

Machine learning:

- a subset of AI
- systems learn patterns from data instead of being manually programmed for every case

Deep learning:

- a subset of machine learning
- uses neural networks with many layers
- very strong for images, audio, video, text, speech, and complex patterns

Simple example:

```text
Rule-based programming:
  if email contains "free money", mark spam

Machine learning:
  show model many spam and non-spam emails
  model learns patterns itself
```

---

## 2. What Is Machine Learning?

Machine learning means using data to learn a function.

Traditional programming:

```text
rules + data -> answers
```

Machine learning:

```text
data + answers -> rules/model
```

Prediction:

```text
new data + trained model -> predicted answer
```

### 2.1 Example

Suppose you want to predict house price.

Input features:

- size
- number of bedrooms
- city
- age of house

Output:

- price

The model learns:

```text
house details -> price
```

### 2.2 The Number One Rule of Machine Learning

The model only learns patterns from the data you give it.

If your data is bad, biased, incomplete, leaking future information, or not similar to real-world usage, your model will fail.

Important rule:

```text
Data quality usually matters more than model cleverness.
```

---

## 3. Why Use Machine Learning?

Use machine learning when:

- rules are too complicated to write manually
- the pattern changes over time
- you have many examples
- the task benefits from prediction
- traditional programming becomes brittle

Do not use machine learning when:

- simple rules solve the problem well
- you do not have enough useful data
- mistakes are unacceptable and cannot be managed
- the system must be perfectly explainable
- the cost is higher than the benefit

### 3.1 Good Deep Learning Use Cases

Deep learning is especially useful for:

- image classification
- object detection
- semantic segmentation
- speech recognition
- text classification
- translation
- recommendation systems
- medical imaging
- time series forecasting
- anomaly detection
- generative AI

---

## 4. Types of Machine Learning

### 4.1 Supervised Learning

Data has inputs and labels.

```text
image -> "cat"
house details -> price
email -> spam/not spam
```

Main tasks:

- regression
- classification

### 4.2 Unsupervised Learning

Data has no labels.

The model looks for structure.

Examples:

- clustering customers
- dimensionality reduction
- anomaly detection
- topic discovery

### 4.3 Self-Supervised Learning

The model creates learning signals from the data itself.

Examples:

- predict missing words
- predict next token
- contrastive image learning
- masked image modeling

Large language models mostly use self-supervised pretraining.

### 4.4 Reinforcement Learning

An agent learns by acting in an environment and receiving rewards.

Examples:

- games
- robotics
- recommendation ranking
- RLHF for language models

Flow:

```mermaid
flowchart LR
    Agent["Agent"] --> Action["Action"]
    Action --> Environment["Environment"]
    Environment --> State["New state"]
    Environment --> Reward["Reward"]
    State --> Agent
    Reward --> Agent
```

---

## 5. Machine Learning vs Deep Learning

Traditional machine learning often needs manual feature engineering.

Example for image classification:

```text
human designs features -> ML model -> prediction
```

Deep learning learns features automatically.

```text
raw pixels -> neural network -> prediction
```

### 5.1 Feature Learning

In a CNN:

```text
early layers learn edges
middle layers learn shapes/textures
later layers learn object parts
final layers learn class decision
```

### 5.2 When Deep Learning Wins

Deep learning often wins when:

- data is large
- patterns are complex
- features are hard to design manually
- compute is available

Traditional ML may win when:

- dataset is small
- tabular data is clean
- interpretability matters
- training cost must be low

---

## 6. Mathematics for Deep Learning

You do not need to be a mathematician to start, but these ideas matter.

### 6.1 Scalars, Vectors, Matrices, Tensors

Scalar:

```text
7
```

Vector:

```text
[1, 2, 3]
```

Matrix:

```text
[[1, 2, 3],
 [4, 5, 6]]
```

Tensor:

```text
general multi-dimensional array
```

Examples:

| Data | Tensor shape |
|---|---|
| one number | `[]` |
| one row of 10 features | `[10]` |
| batch of 32 rows with 10 features | `[32, 10]` |
| one RGB image 224x224 | `[3, 224, 224]` |
| batch of 64 RGB images | `[64, 3, 224, 224]` |
| batch of text token IDs | `[batch_size, sequence_length]` |

### 6.2 Matrix Multiplication

Neural networks use matrix multiplication constantly.

If:

```text
X shape = [batch_size, input_features]
W shape = [input_features, output_features]
```

Then:

```text
X @ W shape = [batch_size, output_features]
```

Example:

```python
import torch

X = torch.randn(32, 10)
W = torch.randn(10, 5)
Y = X @ W

print(Y.shape)
```

Line by line:

- `import torch`: import PyTorch.
- `torch.randn(32, 10)`: create random input tensor with 32 rows and 10 features.
- `torch.randn(10, 5)`: create weight matrix.
- `X @ W`: matrix multiplication.
- `Y.shape`: result shape is `[32, 5]`.

### 6.3 Derivatives

A derivative tells how much one value changes when another value changes.

In deep learning:

```text
gradient = direction to change weights to reduce loss
```

### 6.4 Chain Rule

Neural networks are nested functions.

```text
input -> layer 1 -> layer 2 -> layer 3 -> loss
```

The chain rule lets us compute how each parameter contributed to the final loss.

This is the mathematical foundation of backpropagation.

### 6.5 Probability

Classification models often output probabilities.

Example:

```text
cat: 0.80
dog: 0.15
car: 0.05
```

The probabilities should sum to 1 for a multiclass softmax output.

---

## 7. Neural Network Anatomy

### 7.1 Basic Neural Network

```mermaid
flowchart LR
    X["Input features"] --> L1["Linear layer"]
    L1 --> A1["Activation"]
    A1 --> L2["Linear layer"]
    L2 --> Y["Output"]
```

### 7.2 Neuron Intuition

A neuron computes:

```text
output = activation(input * weight + bias)
```

In vector form:

```text
y = activation(XW + b)
```

### 7.3 Weights and Biases

Weights:

- control how much each input matters
- learned during training

Bias:

- shifts the output
- also learned during training

### 7.4 Activation Functions

Without activation functions, many layers collapse into one linear function.

Common activations:

| Activation | Use |
|---|---|
| ReLU | common hidden layers |
| LeakyReLU | avoids completely dead negative region |
| GELU | common in transformers |
| Sigmoid | binary probability output |
| Tanh | outputs between -1 and 1 |
| Softmax | multiclass probabilities |

### 7.5 Loss Function

Loss measures how wrong the model is.

Examples:

- regression: mean absolute error, mean squared error
- binary classification: binary cross entropy
- multiclass classification: cross entropy

### 7.6 Optimizer

Optimizer updates model parameters.

Common optimizers:

- SGD
- SGD with momentum
- Adam
- AdamW
- RMSprop

Training loop:

```text
prediction -> loss -> gradients -> optimizer step -> better parameters
```

---

## 8. What Is PyTorch?

PyTorch is an open-source deep learning framework.

It provides:

- tensors
- GPU acceleration
- automatic differentiation
- neural network layers
- loss functions
- optimizers
- data loading tools
- model saving/loading
- distributed training tools
- compilation and export tools
- computer vision libraries through TorchVision

### 8.1 Why Use PyTorch?

PyTorch is popular because:

- it feels like normal Python
- debugging is straightforward
- dynamic computation graphs are natural
- research code is easy to write
- production tools have improved a lot
- GPU and accelerator support is strong

### 8.2 PyTorch Core Modules

| Module | Purpose |
|---|---|
| `torch` | tensors and core operations |
| `torch.nn` | neural network layers and modules |
| `torch.optim` | optimizers |
| `torch.utils.data` | Dataset and DataLoader |
| `torch.autograd` | automatic differentiation |
| `torchvision` | computer vision datasets, transforms, models |
| `torchmetrics` | common metrics, external package |
| `torch.compile` | model compilation for performance |
| `torch.export` | graph export for deployment workflows |

---

## 9. Getting Set Up

### 9.1 Recommended Environment

Use a virtual environment.

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on macOS/Linux:

```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install torch torchvision torchaudio matplotlib pandas scikit-learn tqdm torchmetrics
```

For GPU installs, use the official PyTorch install selector because the right command depends on CUDA/ROCm/CPU build.

### 9.2 Check Installation

```python
import torch

print(torch.__version__)
print(torch.cuda.is_available())
print(torch.backends.mps.is_available() if hasattr(torch.backends, "mps") else False)
```

Line by line:

- `import torch`: imports PyTorch.
- `torch.__version__`: shows installed version.
- `torch.cuda.is_available()`: checks NVIDIA CUDA GPU support.
- `torch.backends.mps.is_available()`: checks Apple Silicon Metal support when available.

---

## 10. Tensors

### 10.1 What Is a Tensor?

A tensor is a multi-dimensional array.

PyTorch tensors are like NumPy arrays, but with:

- GPU support
- autograd support
- deep learning operations

### 10.2 Creating Tensors

```python
import torch

scalar = torch.tensor(7)
vector = torch.tensor([1, 2, 3])
matrix = torch.tensor([[1, 2], [3, 4]])
image = torch.randn(3, 224, 224)
batch = torch.randn(32, 3, 224, 224)

print(scalar.ndim)
print(vector.shape)
print(matrix.shape)
print(image.shape)
print(batch.shape)
```

Line by line:

- `torch.tensor(7)`: creates a 0-dimensional tensor.
- `torch.tensor([1, 2, 3])`: creates a vector.
- `torch.tensor([[1, 2], [3, 4]])`: creates a matrix.
- `torch.randn(3, 224, 224)`: creates random image-like tensor.
- `torch.randn(32, 3, 224, 224)`: creates batch of images.
- `.ndim`: number of dimensions.
- `.shape`: size of each dimension.

### 10.3 Common Tensor Constructors

```python
zeros = torch.zeros(2, 3)
ones = torch.ones(2, 3)
random_normal = torch.randn(2, 3)
random_uniform = torch.rand(2, 3)
range_tensor = torch.arange(0, 10, 2)
identity = torch.eye(4)
like = torch.zeros_like(random_normal)
```

Meaning:

- `zeros`: all values are 0.
- `ones`: all values are 1.
- `randn`: samples from normal distribution.
- `rand`: samples from uniform distribution between 0 and 1.
- `arange`: creates evenly spaced values.
- `eye`: identity matrix.
- `zeros_like`: same shape as another tensor, filled with 0.

### 10.4 Tensor Datatypes

Common dtypes:

| dtype | Use |
|---|---|
| `torch.float32` | default neural network floating point |
| `torch.float16` | mixed precision on GPUs |
| `torch.bfloat16` | mixed precision on newer accelerators |
| `torch.float64` | high precision numeric work |
| `torch.int64` | class labels, token IDs |
| `torch.bool` | masks |

Example:

```python
x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
y = torch.tensor([0, 1, 2], dtype=torch.long)
```

Important:

- `nn.CrossEntropyLoss` expects class labels as integer class indices, usually `torch.long`.
- Most model inputs and weights use floating point.

### 10.5 Tensor Attributes

```python
x = torch.randn(4, 5, device="cpu", dtype=torch.float32)

print(x.shape)
print(x.dtype)
print(x.device)
print(x.requires_grad)
```

Attributes:

- `shape`: dimensions.
- `dtype`: data type.
- `device`: CPU/GPU/MPS.
- `requires_grad`: whether autograd tracks operations.

### 10.6 Tensor Operations

```python
x = torch.tensor([1, 2, 3])
y = torch.tensor([10, 20, 30])

print(x + y)
print(y - x)
print(x * y)
print(y / x)
print(x ** 2)
```

Operations are element-wise unless matrix multiplication is used.

### 10.7 Matrix Multiplication

```python
x = torch.randn(3, 4)
w = torch.randn(4, 2)
out = torch.matmul(x, w)

print(out.shape)
```

Output shape is `[3, 2]`.

Same:

```python
out = x @ w
```

### 10.8 Shape Errors

Matrix multiplication requires:

```text
inner dimensions must match
```

Valid:

```text
[3, 4] @ [4, 2] -> [3, 2]
```

Invalid:

```text
[3, 4] @ [5, 2]
```

### 10.9 Reductions

```python
x = torch.tensor([1.0, 2.0, 3.0])

print(x.min())
print(x.max())
print(x.mean())
print(x.sum())
print(x.argmax())
print(x.argmin())
```

Meaning:

- `min`: smallest value.
- `max`: largest value.
- `mean`: average.
- `sum`: total.
- `argmax`: index of largest value.
- `argmin`: index of smallest value.

### 10.10 Reshaping

```python
x = torch.arange(12)

print(x.reshape(3, 4))
print(x.view(3, 4))
```

`reshape` returns tensor with new shape, copying if needed.

`view` returns a new view when memory layout allows it.

### 10.11 Squeeze and Unsqueeze

```python
x = torch.randn(1, 3, 1, 224, 224)

print(x.squeeze().shape)
print(x.squeeze(0).shape)
print(x.unsqueeze(0).shape)
```

Meaning:

- `squeeze`: removes dimensions of size 1.
- `squeeze(0)`: removes dimension 0 only if size is 1.
- `unsqueeze(0)`: adds a new dimension at index 0.

### 10.12 Permute

Images sometimes come as:

```text
height, width, channels
```

PyTorch CNNs usually expect:

```text
channels, height, width
```

Convert:

```python
image_hwc = torch.randn(224, 224, 3)
image_chw = image_hwc.permute(2, 0, 1)

print(image_chw.shape)
```

`permute(2, 0, 1)` means:

- old dimension 2 becomes new dimension 0
- old dimension 0 becomes new dimension 1
- old dimension 1 becomes new dimension 2

### 10.13 Indexing

```python
x = torch.arange(12).reshape(3, 4)

print(x[0])
print(x[:, 0])
print(x[1, 2])
print(x[:2, 1:3])
```

Meaning:

- `x[0]`: first row.
- `x[:, 0]`: first column.
- `x[1, 2]`: row 1, column 2.
- `x[:2, 1:3]`: first two rows, columns 1 and 2.

### 10.14 PyTorch and NumPy

```python
import numpy as np
import torch

array = np.array([1, 2, 3])
tensor = torch.from_numpy(array)
back_to_array = tensor.numpy()
```

Important:

- CPU tensors and NumPy arrays can share memory.
- GPU tensors must be moved to CPU before converting to NumPy.

```python
x_cpu = x.detach().cpu().numpy()
```

Meaning:

- `detach`: remove from autograd graph.
- `cpu`: move to CPU.
- `numpy`: convert to NumPy array.

---

## 11. Reproducibility

### 11.1 Random Seeds

Deep learning uses randomness:

- random initialization
- data shuffling
- dropout
- data augmentation

Set seeds:

```python
import random
import numpy as np
import torch

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
```

Line by line:

- `random.seed`: Python random.
- `np.random.seed`: NumPy random.
- `torch.manual_seed`: PyTorch CPU random.
- `torch.cuda.manual_seed_all`: CUDA devices.

### 11.2 Deterministic Mode

```python
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

Tradeoff:

- more reproducible
- can be slower

Perfect reproducibility across hardware, versions, and distributed systems can still be difficult.

---

## 12. Devices: CPU, CUDA, MPS

### 12.1 Device-Agnostic Code

```python
import torch

if torch.cuda.is_available():
    device = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(device)
```

### 12.2 Move Tensor to Device

```python
x = torch.randn(3, 4)
x = x.to(device)
```

### 12.3 Move Model to Device

```python
model = MyModel()
model = model.to(device)
```

Important:

```text
model and data must be on the same device
```

Common error:

```text
Expected all tensors to be on the same device
```

Fix:

```python
inputs = inputs.to(device)
labels = labels.to(device)
model = model.to(device)
```

---

## 13. Autograd and Backpropagation

### 13.1 What Is Autograd?

Autograd is PyTorch's automatic differentiation system.

It records operations on tensors with `requires_grad=True` and computes gradients automatically.

### 13.2 Simple Example

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
y = x ** 2 + 3 * x + 1
y.backward()

print(x.grad)
```

Line by line:

- `x = torch.tensor(2.0, requires_grad=True)`: create tensor and track gradients.
- `y = x ** 2 + 3 * x + 1`: compute function.
- `y.backward()`: compute derivative of `y` with respect to `x`.
- `x.grad`: gradient value.

Math:

```text
y = x^2 + 3x + 1
dy/dx = 2x + 3
at x=2, dy/dx = 7
```

### 13.3 Computation Graph

```mermaid
flowchart LR
    X["x"] --> Square["x^2"]
    X --> Times["3x"]
    Square --> Add["+"]
    Times --> Add
    Add --> Y["y"]
    Y --> Loss["backward computes gradients"]
```

### 13.4 Gradient Accumulation

PyTorch accumulates gradients by default.

Training loop must include:

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

Why:

- `zero_grad`: clear old gradients.
- `backward`: compute new gradients.
- `step`: update parameters.

If you forget `zero_grad`, gradients add up across batches.

### 13.5 Turning Gradients Off

During evaluation:

```python
model.eval()

with torch.inference_mode():
    predictions = model(inputs)
```

Why:

- saves memory
- faster inference
- avoids accidental gradient tracking

`torch.no_grad()` is also common. `torch.inference_mode()` is stricter and often faster for pure inference.

---

## 14. PyTorch Model Building

### 14.1 `nn.Module`

Most PyTorch models inherit from `torch.nn.Module`.

```python
import torch
from torch import nn

class LinearRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(in_features=1, out_features=1)

    def forward(self, x):
        return self.linear(x)
```

Line by line:

- `from torch import nn`: import neural network module.
- `class LinearRegressionModel(nn.Module)`: define model class.
- `super().__init__()`: initialize parent `nn.Module`.
- `nn.Linear(1, 1)`: learn `y = xW + b`.
- `forward`: defines how data flows through the model.
- `return self.linear(x)`: apply linear layer to input.

### 14.2 Important `nn.Module` Concepts

`nn.Module` handles:

- parameter registration
- submodule registration
- moving model to device
- saving/loading `state_dict`
- training/eval mode
- hooks

### 14.3 Parameters

```python
model = LinearRegressionModel()

for name, param in model.named_parameters():
    print(name, param.shape, param.requires_grad)
```

This shows trainable weights and biases.

### 14.4 `nn.Sequential`

For simple stack models:

```python
model = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 1)
)
```

Meaning:

- input with 2 features
- hidden layer with 16 neurons
- ReLU non-linearity
- output layer with 1 value

Use custom `nn.Module` when:

- model has branches
- custom logic
- multiple outputs
- special forward behavior

---

## 15. Full PyTorch Workflow: Regression

### 15.1 Problem

Learn a line:

```text
y = 0.7x + 0.3
```

### 15.2 Create Data

```python
import torch
from torch import nn
import matplotlib.pyplot as plt

weight = 0.7
bias = 0.3

X = torch.arange(0, 1, 0.02).unsqueeze(dim=1)
y = weight * X + bias

train_split = int(0.8 * len(X))
X_train, y_train = X[:train_split], y[:train_split]
X_test, y_test = X[train_split:], y[train_split:]
```

Line by line:

- `weight = 0.7`: true slope.
- `bias = 0.3`: true intercept.
- `torch.arange(0, 1, 0.02)`: values from 0 to 1.
- `.unsqueeze(dim=1)`: shape becomes `[N, 1]` instead of `[N]`.
- `y = weight * X + bias`: generate labels.
- `train_split`: 80 percent training.
- slicing: create train and test sets.

### 15.3 Visualize Data

```python
plt.scatter(X_train, y_train, label="train")
plt.scatter(X_test, y_test, label="test")
plt.legend()
plt.show()
```

### 15.4 Build Model

```python
class LinearRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_layer = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear_layer(x)

torch.manual_seed(42)
model = LinearRegressionModel()
```

### 15.5 Loss and Optimizer

```python
loss_fn = nn.L1Loss()
optimizer = torch.optim.SGD(params=model.parameters(), lr=0.01)
```

Meaning:

- `nn.L1Loss`: mean absolute error.
- `torch.optim.SGD`: stochastic gradient descent.
- `model.parameters()`: trainable model weights.
- `lr=0.01`: learning rate.

### 15.6 Training Loop

```python
epochs = 200

for epoch in range(epochs):
    model.train()

    y_pred = model(X_train)
    loss = loss_fn(y_pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.inference_mode():
        test_pred = model(X_test)
        test_loss = loss_fn(test_pred, y_test)

    if epoch % 20 == 0:
        print(epoch, loss.item(), test_loss.item())
```

Line by line:

- `epochs = 200`: train for 200 passes over data.
- `model.train()`: enable training mode.
- `y_pred = model(X_train)`: forward pass.
- `loss = loss_fn(...)`: compare predictions with true labels.
- `optimizer.zero_grad()`: clear old gradients.
- `loss.backward()`: compute gradients.
- `optimizer.step()`: update weights.
- `model.eval()`: evaluation mode.
- `torch.inference_mode()`: no gradients during testing.
- `test_pred`: predictions on test data.
- `test_loss`: test error.
- `loss.item()`: convert single-value tensor to Python number.

### 15.7 Save Model

```python
from pathlib import Path

MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "linear_regression_model.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

torch.save(model.state_dict(), MODEL_SAVE_PATH)
```

Recommended pattern:

```text
save state_dict, not the whole model object
```

### 15.8 Load Model

```python
loaded_model = LinearRegressionModel()
loaded_model.load_state_dict(torch.load(MODEL_SAVE_PATH))
loaded_model.eval()
```

Line by line:

- recreate same model architecture
- load saved weights
- switch to eval mode

---

## 16. Classification Fundamentals

### 16.1 Classification Types

Binary classification:

```text
spam or not spam
```

Multiclass classification:

```text
cat, dog, horse, car
```

Multilabel classification:

```text
image can contain dog + person + bicycle at the same time
```

### 16.2 Inputs and Outputs

Binary output:

```text
one logit -> sigmoid -> probability
```

Multiclass output:

```text
one logit per class -> softmax -> probabilities
```

Multilabel output:

```text
one logit per label -> sigmoid per label
```

### 16.3 Logits, Probabilities, Labels

Logits are raw model outputs.

Binary:

```python
logits = model(X)
probs = torch.sigmoid(logits)
preds = torch.round(probs)
```

Multiclass:

```python
logits = model(X)
probs = torch.softmax(logits, dim=1)
preds = torch.argmax(probs, dim=1)
```

### 16.4 Loss Functions

| Task | Output layer | Loss |
|---|---|---|
| regression | any real number | `nn.L1Loss`, `nn.MSELoss` |
| binary classification | 1 logit | `nn.BCEWithLogitsLoss` |
| multiclass classification | C logits | `nn.CrossEntropyLoss` |
| multilabel classification | C logits | `nn.BCEWithLogitsLoss` |

Important:

- `nn.CrossEntropyLoss` expects raw logits, not softmax probabilities.
- `nn.BCEWithLogitsLoss` expects raw logits, not sigmoid probabilities.

---

## 17. Binary Classification Example

### 17.1 Make Toy Data

```python
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
import torch

X, y = make_circles(n_samples=1000, noise=0.03, random_state=42)

X = torch.from_numpy(X).float()
y = torch.from_numpy(y).float().unsqueeze(1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

Line by line:

- `make_circles`: creates non-linear classification data.
- `torch.from_numpy`: convert NumPy arrays to tensors.
- `.float()`: convert to `float32`.
- `unsqueeze(1)`: labels become shape `[N, 1]`.
- `train_test_split`: split data.

### 17.2 Model Without Non-Linearity

```python
model = nn.Sequential(
    nn.Linear(2, 16),
    nn.Linear(16, 1)
)
```

This is still linear overall. It will struggle on circles.

### 17.3 Model With Non-Linearity

```python
model = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 16),
    nn.ReLU(),
    nn.Linear(16, 1)
)
```

ReLU lets the network learn non-linear boundaries.

### 17.4 Train Binary Classifier

```python
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(1000):
    model.train()

    logits = model(X_train)
    loss = loss_fn(logits, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        model.eval()
        with torch.inference_mode():
            test_logits = model(X_test)
            test_probs = torch.sigmoid(test_logits)
            test_preds = torch.round(test_probs)
            acc = (test_preds.eq(y_test).sum() / len(y_test)).item()
        print(epoch, loss.item(), acc)
```

Important:

- `BCEWithLogitsLoss` combines sigmoid and binary cross entropy in a numerically stable way.
- Use sigmoid only for prediction interpretation, not before the loss.

---

## 18. Multiclass Classification Example

### 18.1 Make Data

```python
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
import torch
from torch import nn

NUM_CLASSES = 4
NUM_FEATURES = 2

X, y = make_blobs(
    n_samples=1000,
    n_features=NUM_FEATURES,
    centers=NUM_CLASSES,
    cluster_std=1.5,
    random_state=42
)

X = torch.from_numpy(X).float()
y = torch.from_numpy(y).long()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

### 18.2 Model

```python
model = nn.Sequential(
    nn.Linear(NUM_FEATURES, 16),
    nn.ReLU(),
    nn.Linear(16, 16),
    nn.ReLU(),
    nn.Linear(16, NUM_CLASSES)
)
```

Output shape:

```text
[batch_size, NUM_CLASSES]
```

### 18.3 Loss and Training

```python
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(500):
    model.train()

    logits = model(X_train)
    loss = loss_fn(logits, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        model.eval()
        with torch.inference_mode():
            test_logits = model(X_test)
            test_preds = test_logits.argmax(dim=1)
            acc = (test_preds == y_test).float().mean().item()
        print(epoch, loss.item(), acc)
```

Line by line:

- `CrossEntropyLoss`: correct for multiclass labels.
- `logits = model(X_train)`: raw class scores.
- `loss_fn(logits, y_train)`: expects labels like `0, 1, 2, 3`.
- `argmax(dim=1)`: predicted class with highest score.
- `(test_preds == y_test)`: correct/incorrect tensor.
- `.float().mean()`: accuracy.

---

## 19. Evaluation Metrics

Accuracy:

```text
correct predictions / total predictions
```

Good when classes are balanced.

Precision:

```text
of predicted positives, how many were actually positive?
```

Recall:

```text
of actual positives, how many did we find?
```

F1:

```text
harmonic mean of precision and recall
```

Confusion matrix:

```text
table of actual class vs predicted class
```

### 19.1 Metrics With TorchMetrics

```python
from torchmetrics.classification import MulticlassAccuracy

metric = MulticlassAccuracy(num_classes=4)
accuracy = metric(test_preds, y_test)
print(accuracy)
```

---

## 20. Computer Vision Fundamentals

### 20.1 Image as Tensor

An RGB image is usually:

```text
[channels, height, width]
```

Example:

```text
[3, 224, 224]
```

Batch:

```text
[batch_size, channels, height, width]
```

Example:

```text
[32, 3, 224, 224]
```

### 20.2 Computer Vision Tasks

Image classification:

```text
one label for whole image
```

Object detection:

```text
bounding boxes + class labels
```

Semantic segmentation:

```text
class label for each pixel
```

Instance segmentation:

```text
separate mask for each object instance
```

Keypoint detection:

```text
detect landmarks such as human joints
```

---

## 21. TorchVision

TorchVision provides:

- datasets
- transforms
- pretrained models
- image utilities
- object detection helpers

### 21.1 Built-In Dataset Example

```python
from torchvision import datasets
from torchvision.transforms import ToTensor

train_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor()
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)
```

Line by line:

- `datasets.FashionMNIST`: built-in clothing image dataset.
- `root="data"`: where files are stored.
- `train=True`: training split.
- `download=True`: download if missing.
- `transform=ToTensor()`: convert PIL image to tensor.

### 21.2 DataLoader

```python
from torch.utils.data import DataLoader

train_loader = DataLoader(
    dataset=train_data,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    dataset=test_data,
    batch_size=32,
    shuffle=False
)
```

Meaning:

- `batch_size=32`: load 32 examples at a time.
- `shuffle=True`: shuffle training data.
- `shuffle=False`: keep test data stable.

### 21.3 Mini-Batches

Why use mini-batches?

- faster than one example at a time
- fits memory better than whole dataset
- gives noisy but useful gradient estimates
- works well on GPUs

Batch shape for FashionMNIST:

```text
[32, 1, 28, 28]
```

---

## 22. CNNs

### 22.1 What Is a Convolution?

A convolution applies a small filter over an image.

The filter learns to detect patterns such as:

- edges
- corners
- textures
- shapes

```text
image -> convolution filters -> feature maps
```

### 22.2 CNN Diagram

```mermaid
flowchart LR
    Image["Image tensor"] --> Conv1["Conv2d"]
    Conv1 --> ReLU1["ReLU"]
    ReLU1 --> Pool1["MaxPool2d"]
    Pool1 --> Conv2["Conv2d"]
    Conv2 --> ReLU2["ReLU"]
    ReLU2 --> Pool2["MaxPool2d"]
    Pool2 --> Flatten["Flatten"]
    Flatten --> Linear["Linear classifier"]
    Linear --> Output["Class logits"]
```

### 22.3 Important CNN Layers

`nn.Conv2d`:

- learns filters
- extracts spatial features

`nn.MaxPool2d`:

- reduces height and width
- keeps strongest activations

`nn.Flatten`:

- turns feature maps into vector

`nn.Linear`:

- classifier head

### 22.4 Conv2d Parameters

```python
nn.Conv2d(
    in_channels=1,
    out_channels=16,
    kernel_size=3,
    stride=1,
    padding=1
)
```

Meaning:

- `in_channels=1`: grayscale input.
- `out_channels=16`: learn 16 filters.
- `kernel_size=3`: 3x3 filter.
- `stride=1`: move filter one pixel at a time.
- `padding=1`: add border pixels so spatial size can be preserved.

### 22.5 Simple CNN

```python
class FashionMNISTCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
```

Line by line:

- `nn.Conv2d(1, 16, ...)`: input grayscale image, output 16 feature maps.
- `nn.ReLU()`: add non-linearity.
- `nn.MaxPool2d(2)`: reduce 28x28 to 14x14.
- second convolution: 16 channels to 32 channels.
- second max pool: 14x14 to 7x7.
- `nn.Flatten()`: shape becomes `[batch_size, 32*7*7]`.
- `nn.Linear(32 * 7 * 7, 10)`: output 10 class logits.

### 22.6 CNN Training Loop for Batches

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model = FashionMNISTCNN().to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(5):
    model.train()
    train_loss = 0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(X_batch)
        loss = loss_fn(logits, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)
    print(f"epoch={epoch} train_loss={train_loss:.4f}")
```

Line by line:

- move model to device.
- choose cross entropy for multiclass.
- choose Adam optimizer.
- loop through epochs.
- `for X_batch, y_batch`: get mini-batches.
- move batch to device.
- forward pass.
- compute loss.
- clear gradients.
- backpropagate.
- update weights.
- accumulate loss.

---

## 23. Custom Datasets

### 23.1 Folder Structure

TorchVision `ImageFolder` expects:

```text
data/
  train/
    pizza/
      image1.jpg
    steak/
      image2.jpg
    sushi/
      image3.jpg
  test/
    pizza/
    steak/
    sushi/
```

Class names come from folder names.

### 23.2 ImageFolder

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

train_data = datasets.ImageFolder("data/train", transform=transform)
test_data = datasets.ImageFolder("data/test", transform=transform)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)
```

Line by line:

- `Resize`: make all images same size.
- `ToTensor`: convert image to tensor.
- `ImageFolder`: build dataset from folder names.
- `DataLoader`: create batches.

### 23.3 Custom Dataset Class

```python
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

class CustomImageDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        label = self.labels[index]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label
```

Line by line:

- inherit from `Dataset`.
- store image paths and labels.
- `__len__`: tells PyTorch dataset size.
- `__getitem__`: loads one example.
- `Image.open`: read image.
- `.convert("RGB")`: ensure 3 channels.
- apply transform if present.
- return image tensor and label.

### 23.4 Data Augmentation

Augmentation creates varied training examples.

```python
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor()
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])
```

Important:

- Apply random augmentation to training data.
- Keep validation/test transforms deterministic.

---

## 24. Overfitting and Underfitting

### 24.1 Underfitting

Model performs badly on training and test data.

Possible causes:

- model too small
- not trained enough
- learning rate too low
- features not useful
- too much regularization

### 24.2 Overfitting

Model performs well on training data but badly on test data.

Possible causes:

- model too large
- dataset too small
- training too long
- data leakage
- not enough augmentation
- weak regularization

### 24.3 Fixes

To reduce underfitting:

- train longer
- use larger model
- improve features
- adjust learning rate
- reduce regularization

To reduce overfitting:

- collect more data
- use data augmentation
- use weight decay
- use dropout
- use early stopping
- use smaller model
- use transfer learning

---

## 25. Transfer Learning

### 25.1 Idea

Use a model pretrained on a large dataset, then adapt it to your task.

Example:

```text
pretrained ResNet learned general image features
replace final layer
train on pizza/steak/sushi
```

### 25.2 TorchVision Pretrained Model

```python
from torchvision import models
from torch import nn

weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

for param in model.parameters():
    param.requires_grad = False

num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 3)
```

Line by line:

- `ResNet18_Weights.DEFAULT`: use recommended pretrained weights.
- `models.resnet18(weights=weights)`: load model.
- loop through parameters and freeze them.
- `model.fc.in_features`: input size of final classifier.
- replace final layer with 3-class classifier.

### 25.3 Recommended Transform

```python
preprocess = weights.transforms()
```

Use pretrained weights' matching transform because the model expects a specific resize, crop, and normalization.

---

## 26. Object Detection and YOLO-Style Models

### 26.1 Object Detection Output

Object detection predicts:

- bounding boxes
- class labels
- confidence scores

Example:

```text
box: [x1, y1, x2, y2]
label: "person"
score: 0.94
```

### 26.2 Detection Metrics

Important metrics:

- IoU: Intersection over Union
- precision
- recall
- mAP: mean average precision

IoU:

```text
area of overlap / area of union
```

### 26.3 TorchVision Detection Model

```python
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

model = fasterrcnn_resnet50_fpn(weights="DEFAULT")

num_classes = 3
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
```

Line by line:

- import detection model.
- load pretrained Faster R-CNN.
- set number of classes, including background.
- get classifier input features.
- replace box predictor for your dataset.

### 26.4 YOLO Intuition

YOLO means "You Only Look Once".

Basic idea:

- divide image into regions
- predict boxes and classes in one forward pass
- fast enough for real-time detection

Modern YOLO implementations are usually used through dedicated libraries. PyTorch is still the core framework underneath many of them.

### 26.5 Real-Time Detection Pipeline

```text
camera frame -> preprocessing -> model -> boxes/classes/scores -> non-max suppression -> draw boxes -> display
```

Non-max suppression removes duplicate overlapping boxes.

---

## 27. Recurrent Neural Networks

### 27.1 Why Sequence Models?

Some data has order:

- text
- speech
- stock prices
- sensor readings
- music
- clickstreams

RNNs process one time step at a time.

```mermaid
flowchart LR
    X1["x1"] --> H1["hidden 1"]
    H1 --> H2["hidden 2"]
    X2["x2"] --> H2
    H2 --> H3["hidden 3"]
    X3["x3"] --> H3
```

### 27.2 RNN Problem

Simple RNNs struggle with long-range dependencies because gradients can vanish or explode.

### 27.3 LSTM

LSTM means Long Short-Term Memory.

It uses gates to control information flow:

- forget gate
- input gate
- output gate
- cell state

Intuition:

```text
forget irrelevant information
store useful new information
output useful current information
```

### 27.4 GRU

GRU means Gated Recurrent Unit.

It is simpler than LSTM and often performs similarly.

### 27.5 PyTorch LSTM Example

```python
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, token_ids):
        embedded = self.embedding(token_ids)
        output, (hidden, cell) = self.lstm(embedded)
        last_hidden = hidden[-1]
        logits = self.fc(last_hidden)
        return logits
```

Line by line:

- `nn.Embedding`: converts token IDs into dense vectors.
- `nn.LSTM`: processes sequence.
- `batch_first=True`: input shape `[batch, seq, features]`.
- `nn.Linear`: final classifier.
- `embedded`: shape `[batch, seq, embed_dim]`.
- `output`: hidden state at every time step.
- `hidden`: final hidden state.
- `hidden[-1]`: last layer's hidden state.
- `fc`: class logits.

---

## 28. Transformers

### 28.1 Why Transformers?

Transformers replaced many RNN systems because they:

- handle long-range dependencies better
- train in parallel across sequence positions
- scale extremely well
- power modern large language models

### 28.2 Core Idea: Attention

Attention lets each token look at other tokens and decide what matters.

Example sentence:

```text
The animal did not cross the street because it was tired.
```

The word `it` should attend to `animal`.

### 28.3 Query, Key, Value

For each token, transformer creates:

- Query: what am I looking for?
- Key: what information do I contain?
- Value: what information should I pass on?

Attention:

```text
score = query dot key
weights = softmax(scores)
output = weighted sum of values
```

### 28.4 Transformer Block

```mermaid
flowchart TB
    X["Input embeddings"] --> Attn["Multi-head self-attention"]
    Attn --> AddNorm1["Add + LayerNorm"]
    AddNorm1 --> FFN["Feed-forward network"]
    FFN --> AddNorm2["Add + LayerNorm"]
    AddNorm2 --> Out["Output"]
```

### 28.5 Positional Encoding

Self-attention alone does not know word order.

Transformers add position information using:

- sinusoidal positional encoding
- learned positional embeddings
- rotary embeddings in many modern LLMs

### 28.6 Minimal Transformer Encoder Classifier

```python
class TransformerTextClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, hidden_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, token_ids):
        x = self.embedding(token_ids)
        encoded = self.encoder(x)
        pooled = encoded.mean(dim=1)
        logits = self.fc(pooled)
        return logits
```

Line by line:

- `nn.Embedding`: token IDs to vectors.
- `TransformerEncoderLayer`: one encoder block.
- `d_model`: embedding size.
- `nhead`: number of attention heads.
- `dim_feedforward`: hidden size in feed-forward block.
- `batch_first=True`: shape `[batch, sequence, features]`.
- `TransformerEncoder`: stack encoder layers.
- `encoded.mean(dim=1)`: average token representations.
- `fc`: classification logits.

---

## 29. NLP and Text Mining

### 29.1 Text Preprocessing

Common steps:

- normalize text
- tokenize
- build vocabulary
- convert tokens to IDs
- pad/truncate sequences
- create attention masks

### 29.2 Tokenization

Word tokenization:

```text
"I love PyTorch" -> ["I", "love", "PyTorch"]
```

Subword tokenization:

```text
"unbelievable" -> ["un", "believ", "able"]
```

Modern transformers often use subword tokenization.

### 29.3 Bag of Words

Represents text by word counts.

Simple but loses word order.

### 29.4 TF-IDF

Gives higher weight to words that are frequent in one document but rare across many documents.

Useful for traditional ML baselines.

### 29.5 Embeddings

Embedding maps tokens to dense vectors.

```text
token ID -> embedding vector
```

Similar words can have similar vectors.

---

## 30. Autoencoders

### 30.1 Idea

An autoencoder learns to reconstruct its input.

```mermaid
flowchart LR
    Input["Input"] --> Encoder["Encoder"]
    Encoder --> Latent["Small latent representation"]
    Latent --> Decoder["Decoder"]
    Decoder --> Output["Reconstruction"]
```

### 30.2 Uses

- compression
- denoising
- anomaly detection
- representation learning
- generative modeling foundations

### 30.3 Simple Autoencoder

```python
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 32)
        )
        self.decoder = nn.Sequential(
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        z = self.encoder(x)
        reconstruction = self.decoder(z)
        return reconstruction
```

Line by line:

- encoder compresses 784 pixels to 32 numbers.
- decoder reconstructs 784 pixels.
- sigmoid outputs values between 0 and 1.
- loss is often MSE or BCE depending on data.

---

## 31. GANs

### 31.1 Idea

GAN means Generative Adversarial Network.

It has two networks:

- Generator: creates fake data.
- Discriminator: tries to detect real vs fake.

```mermaid
flowchart LR
    Noise["Random noise"] --> Generator["Generator"]
    Generator --> Fake["Fake image"]
    Real["Real image"] --> Discriminator["Discriminator"]
    Fake --> Discriminator
    Discriminator --> Output["Real or fake"]
```

### 31.2 Training Game

Generator wants:

```text
fake images look real
```

Discriminator wants:

```text
correctly separate real and fake
```

They improve against each other.

### 31.3 GAN Difficulties

GANs can be hard to train because of:

- mode collapse
- unstable training
- sensitive hyperparameters
- generator/discriminator imbalance

Modern generative AI often uses diffusion models or autoregressive transformers, but GANs remain important historically and practically.

---

## 32. Training Best Practices

### 32.1 Learning Rate

Learning rate controls update size.

Too high:

- loss may explode
- training unstable

Too low:

- training very slow
- may get stuck

### 32.2 Learning Rate Schedulers

```python
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=10,
    gamma=0.1
)

for epoch in range(epochs):
    train_one_epoch(...)
    scheduler.step()
```

Meaning:

- every 10 epochs, multiply learning rate by 0.1.

### 32.3 Weight Decay

Weight decay discourages overly large weights.

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
```

### 32.4 Dropout

Dropout randomly disables some activations during training.

```python
nn.Dropout(p=0.5)
```

Helps reduce overfitting.

### 32.5 Batch Normalization

BatchNorm normalizes activations using batch statistics.

```python
nn.BatchNorm2d(32)
```

Common in CNNs.

### 32.6 Layer Normalization

LayerNorm normalizes across feature dimension.

```python
nn.LayerNorm(hidden_dim)
```

Common in transformers.

### 32.7 Gradient Clipping

Useful for RNNs and unstable training.

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

Put after `loss.backward()` and before `optimizer.step()`.

---

## 33. Mixed Precision

### 33.1 Idea

Mixed precision uses lower precision for speed and memory savings while keeping important operations stable.

Common dtypes:

- `float32`
- `float16`
- `bfloat16`

### 33.2 AMP Training

```python
scaler = torch.cuda.amp.GradScaler()

for X_batch, y_batch in train_loader:
    X_batch = X_batch.to(device)
    y_batch = y_batch.to(device)

    optimizer.zero_grad()

    with torch.cuda.amp.autocast():
        logits = model(X_batch)
        loss = loss_fn(logits, y_batch)

    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

Line by line:

- `GradScaler`: prevents underflow in float16 gradients.
- `autocast`: chooses lower precision where safe.
- `scaler.scale(loss).backward()`: scaled backward pass.
- `scaler.step`: optimizer step if gradients are valid.
- `scaler.update`: update scaling factor.

Note: APIs evolve. Check current PyTorch docs for recommended AMP namespace for your installed version.

---

## 34. `torch.compile`

### 34.1 Idea

`torch.compile` can speed up PyTorch models by compiling parts of the computation.

Basic usage:

```python
model = torch.compile(model)
```

Use after creating and moving model to device.

### 34.2 Example

```python
model = FashionMNISTCNN().to(device)
model = torch.compile(model)
```

Benefits:

- operator fusion
- fewer Python overheads
- optimized kernels

Tradeoffs:

- first run may be slower due to compilation
- dynamic control flow can cause graph breaks
- debugging compiled code can be harder

Use it after your normal model works correctly.

---

## 35. Saving, Loading, Checkpointing

### 35.1 Save Only Model Weights

```python
torch.save(model.state_dict(), "model.pth")
```

### 35.2 Load Weights

```python
model = MyModel()
state_dict = torch.load("model.pth", map_location="cpu")
model.load_state_dict(state_dict)
model.eval()
```

### 35.3 Save Training Checkpoint

```python
checkpoint = {
    "epoch": epoch,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "loss": loss.item()
}

torch.save(checkpoint, "checkpoint.pth")
```

### 35.4 Load Training Checkpoint

```python
checkpoint = torch.load("checkpoint.pth", map_location=device)

model.load_state_dict(checkpoint["model_state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
start_epoch = checkpoint["epoch"] + 1
```

---

## 36. Debugging PyTorch Models

### 36.1 Common Errors

Shape mismatch:

```text
mat1 and mat2 shapes cannot be multiplied
```

Fix:

- print shapes
- check flatten size
- check batch dimension

Device mismatch:

```text
Expected all tensors to be on the same device
```

Fix:

- move model and data to same device.

Wrong dtype:

```text
expected scalar type Long but found Float
```

Fix:

- use `.long()` for class labels in `CrossEntropyLoss`.

### 36.2 Print Shapes

```python
for X_batch, y_batch in train_loader:
    print(X_batch.shape, y_batch.shape)
    break
```

Inside model:

```python
def forward(self, x):
    print("input", x.shape)
    x = self.features(x)
    print("features", x.shape)
    x = self.classifier(x)
    print("output", x.shape)
    return x
```

### 36.3 Check Gradients

```python
for name, param in model.named_parameters():
    if param.grad is not None:
        print(name, param.grad.abs().mean().item())
```

If gradients are zero or `nan`, investigate:

- loss function
- activation saturation
- learning rate
- data scale
- detach errors

### 36.4 Detect Anomaly

```python
with torch.autograd.detect_anomaly():
    loss.backward()
```

Useful for finding where NaN/inf gradients come from. It is slower, so use for debugging only.

---

## 37. Experiment Tracking

### 37.1 What to Track

Track:

- train loss
- validation loss
- metrics
- learning rate
- model version
- dataset version
- hyperparameters
- random seed
- code commit
- hardware

### 37.2 TensorBoard

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter("runs/experiment_1")

for epoch in range(epochs):
    writer.add_scalar("Loss/train", train_loss, epoch)
    writer.add_scalar("Loss/val", val_loss, epoch)

writer.close()
```

Run:

```bash
tensorboard --logdir runs
```

### 37.3 Other Tools

Common experiment tools:

- Weights & Biases
- MLflow
- Neptune
- Comet
- ClearML

---

## 38. MLOps for Deep Learning

### 38.1 What Is MLOps?

MLOps means applying software engineering and operations practices to machine learning.

It includes:

- data versioning
- training pipelines
- model registry
- evaluation gates
- deployment
- monitoring
- rollback
- drift detection
- retraining

### 38.2 ML System Lifecycle

```mermaid
flowchart LR
    Data["Data collection"] --> Validation["Data validation"]
    Validation --> Training["Training"]
    Training --> Evaluation["Evaluation"]
    Evaluation --> Registry["Model registry"]
    Registry --> Deploy["Deployment"]
    Deploy --> Monitor["Monitoring"]
    Monitor --> Retrain["Retraining"]
    Retrain --> Training
```

### 38.3 Model Registry

A model registry stores:

- model artifact
- version
- metrics
- metadata
- approval status
- deployment stage

### 38.4 Production Monitoring

Monitor:

- latency
- throughput
- error rate
- prediction distribution
- data drift
- concept drift
- model confidence
- fairness metrics where relevant
- business outcome metrics

### 38.5 Data Drift vs Concept Drift

Data drift:

```text
input data distribution changes
```

Concept drift:

```text
relationship between input and output changes
```

Example:

- spam words change over time
- user behavior changes
- market conditions change

---

## 39. Model Deployment

### 39.1 Inference Modes

Batch inference:

- run predictions on a large batch
- good for offline jobs

Online inference:

- serve predictions through API
- low latency matters

Edge inference:

- run on phone, browser, camera, or device
- memory and compute constrained

### 39.2 FastAPI Inference Example

```python
from fastapi import FastAPI
import torch

app = FastAPI()

model = MyModel()
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

@app.post("/predict")
def predict(features: list[float]):
    x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)

    with torch.inference_mode():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1).item()

    return {"prediction": pred, "probabilities": probs.squeeze(0).tolist()}
```

Line by line:

- create FastAPI app.
- load model weights.
- set eval mode.
- define `/predict` endpoint.
- convert input list to tensor.
- add batch dimension with `unsqueeze(0)`.
- run inference without gradients.
- convert logits to probabilities.
- choose highest probability class.
- return JSON.

### 39.3 Export Options

Common export paths:

- `state_dict`: easiest for PyTorch-to-PyTorch loading
- TorchScript: legacy/common in some deployments
- ONNX: interoperability with other runtimes
- `torch.export`: modern graph capture/export path
- ExecuTorch: edge/mobile workflows

Choose based on deployment target.

---

## 40. Distributed Training

### 40.1 Why Distributed?

Use distributed training when:

- dataset is huge
- model is huge
- one GPU is too slow
- model does not fit on one GPU

### 40.2 Data Parallelism

Each GPU gets a different batch shard.

```text
GPU 0: batch part A
GPU 1: batch part B
GPU 2: batch part C
GPU 3: batch part D
```

Gradients are synchronized.

### 40.3 DistributedDataParallel

DDP is the standard PyTorch tool for multi-GPU training.

Basic concepts:

- process per GPU
- distributed sampler
- gradient synchronization
- rank and world size

### 40.4 FSDP

Fully Sharded Data Parallel shards:

- model parameters
- gradients
- optimizer states

Useful for very large models.

### 40.5 Other Parallelism

Tensor parallelism:

- split large matrix operations across devices

Pipeline parallelism:

- split model layers across devices

Context parallelism:

- split long sequence context across devices

---

## 41. Performance Tuning

### 41.1 DataLoader Performance

```python
train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)
```

Meaning:

- `num_workers`: load data in background processes.
- `pin_memory`: can speed CPU-to-GPU transfer.

### 41.2 Common Speed Tips

- use GPU when available
- use mini-batches
- use mixed precision
- keep data pipeline fast
- avoid unnecessary CPU/GPU transfers
- use `torch.compile` after debugging
- use channels-last memory format for some CNN workloads
- profile before optimizing

### 41.3 Profiling

```python
import torch.profiler

with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA
    ],
    record_shapes=True
) as prof:
    logits = model(inputs)
    loss = loss_fn(logits, labels)
    loss.backward()

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

---

## 42. Deep Learning Project Structure

Recommended structure:

```text
project/
  data/
  notebooks/
  src/
    data.py
    model.py
    train.py
    evaluate.py
    predict.py
    utils.py
  configs/
    baseline.yaml
  models/
  outputs/
  tests/
  README.md
  requirements.txt
```

Why:

- separate data code from model code
- make training reproducible
- keep notebooks for exploration
- keep scripts for repeatable runs
- store configs
- test important functions

---

## 43. Complete Training Script Pattern

```python
import argparse
import torch
from torch import nn
from torch.utils.data import DataLoader

def train_one_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total_loss = 0

    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        logits = model(inputs)
        loss = loss_fn(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0
    total_correct = 0
    total_examples = 0

    with torch.inference_mode():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            logits = model(inputs)
            loss = loss_fn(logits, labels)
            preds = logits.argmax(dim=1)

            total_loss += loss.item()
            total_correct += (preds == labels).sum().item()
            total_examples += labels.size(0)

    avg_loss = total_loss / len(loader)
    accuracy = total_correct / total_examples
    return avg_loss, accuracy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MyModel().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
        print(epoch, train_loss, val_loss, val_acc)

    torch.save(model.state_dict(), "model.pth")

if __name__ == "__main__":
    main()
```

Line by line summary:

- imports PyTorch and argument parser.
- `train_one_epoch`: one full pass through training data.
- `evaluate`: validation/testing loop with no gradients.
- `argparse`: command-line hyperparameters.
- choose device.
- create model/loss/optimizer.
- train and validate each epoch.
- save final weights.
- `if __name__ == "__main__"` makes script runnable.

---

## 44. Common PyTorch Mistakes

- forgetting `optimizer.zero_grad()`
- using softmax before `CrossEntropyLoss`
- using sigmoid before `BCEWithLogitsLoss`
- labels have wrong dtype
- model and data are on different devices
- not calling `model.eval()` during evaluation
- not using `torch.inference_mode()` during inference
- forgetting batch dimension
- flattening the wrong dimensions
- using test data for training decisions too often
- not setting random seeds for experiments
- saving whole model instead of `state_dict`
- data leakage between train and test sets
- augmentation applied to validation/test data incorrectly
- evaluating only accuracy on imbalanced data

---

## 45. Interview Questions and Answers

### 45.1 What is a tensor?

A tensor is a multi-dimensional array. In PyTorch it can store data, run on CPU/GPU, and participate in automatic differentiation.

### 45.2 What is autograd?

Autograd is PyTorch's automatic differentiation engine. It records operations on tensors that require gradients and computes gradients during backpropagation.

### 45.3 Why do we call `zero_grad()`?

PyTorch accumulates gradients by default. `zero_grad()` clears old gradients before computing new gradients for the current batch.

### 45.4 What is the difference between `model.train()` and `model.eval()`?

`model.train()` enables training behavior such as dropout and BatchNorm batch statistics. `model.eval()` disables dropout and uses evaluation behavior for BatchNorm.

### 45.5 What is the difference between logits and probabilities?

Logits are raw model scores. Probabilities are normalized values produced by sigmoid or softmax.

### 45.6 Why should we not apply softmax before `CrossEntropyLoss`?

`CrossEntropyLoss` already applies log-softmax internally in a numerically stable way.

### 45.7 What is overfitting?

Overfitting means the model learns training data too specifically and performs poorly on unseen data.

### 45.8 What is transfer learning?

Transfer learning uses knowledge from a pretrained model and adapts it to a new task.

### 45.9 What is a CNN?

A CNN is a neural network designed for grid-like data such as images. It uses convolution filters to learn spatial patterns.

### 45.10 What is attention?

Attention lets a model decide which parts of the input are important for each output representation.

---

## 46. Learning Roadmap

### Stage 1: Python and Math

Learn:

- Python basics
- NumPy
- pandas
- plotting
- vectors and matrices
- derivatives
- probability basics

### Stage 2: PyTorch Tensors

Practice:

- create tensors
- inspect shapes
- matrix multiplication
- reshape/view/permute
- move to GPU
- convert NumPy to tensor

### Stage 3: Autograd and Training

Practice:

- `requires_grad`
- `backward`
- manual linear regression
- loss functions
- optimizers
- training loop

### Stage 4: Classification

Practice:

- binary classification
- multiclass classification
- logits/probabilities/labels
- evaluation metrics
- confusion matrix

### Stage 5: Computer Vision

Practice:

- datasets
- transforms
- DataLoaders
- CNNs
- augmentation
- transfer learning
- object detection basics

### Stage 6: NLP and Transformers

Practice:

- tokenization
- embeddings
- RNN/LSTM
- transformer encoder
- fine-tuning pretrained models

### Stage 7: Production

Practice:

- save/load models
- build inference API
- track experiments
- use model registry
- monitor drift
- optimize performance
- deploy responsibly

---

## 47. Validation Strategy and Data Splits

### 47.1 Train, Validation, Test

Use three splits when possible:

```text
training set: model learns from this
validation set: choose hyperparameters and model versions
test set: final honest evaluation
```

Do not tune repeatedly on the test set. If you do, it slowly becomes another validation set.

### 47.2 Data Leakage

Data leakage means information from the future or target accidentally enters training.

Examples:

- using test data in preprocessing fit
- same patient in train and test medical data
- future timestamp features in forecasting
- duplicate images across splits
- normalizing with statistics from entire dataset before splitting

Correct scaling:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)
```

Line by line:

- `fit_transform` on training data only.
- `transform` validation and test using training statistics.
- never fit preprocessing on all data before split.

### 47.3 Cross-Validation

Cross-validation trains multiple times on different splits.

Useful when:

- dataset is small
- you need stable estimate
- training cost is manageable

Less common for huge deep learning datasets because training is expensive.

---

## 48. Loss Functions Deep Dive

### 48.1 Mean Squared Error

```python
loss_fn = nn.MSELoss()
```

Formula:

```text
mean((prediction - target)^2)
```

Use for regression. Penalizes large errors strongly.

### 48.2 Mean Absolute Error

```python
loss_fn = nn.L1Loss()
```

Formula:

```text
mean(abs(prediction - target))
```

More robust to outliers than MSE.

### 48.3 Binary Cross Entropy With Logits

```python
loss_fn = nn.BCEWithLogitsLoss()
```

Use for:

- binary classification
- multilabel classification

Input:

- raw logits

Target:

- float labels, usually 0.0 or 1.0

### 48.4 Cross Entropy

```python
loss_fn = nn.CrossEntropyLoss()
```

Use for multiclass classification.

Input:

- raw logits shape `[batch_size, num_classes]`

Target:

- integer labels shape `[batch_size]`

### 48.5 Class Imbalance

If one class dominates, accuracy can lie.

Example:

```text
99% non-fraud
1% fraud
model predicts non-fraud always
accuracy = 99%
fraud detection = useless
```

Fixes:

- class weights
- oversampling
- undersampling
- focal loss
- better metrics: precision, recall, F1, AUROC, AUPRC

Weighted cross entropy:

```python
class_weights = torch.tensor([1.0, 5.0, 10.0]).to(device)
loss_fn = nn.CrossEntropyLoss(weight=class_weights)
```

---

## 49. Optimizers Deep Dive

### 49.1 Gradient Descent

Basic update:

```text
new_weight = old_weight - learning_rate * gradient
```

If gradient says increasing the weight increases loss, optimizer decreases the weight.

### 49.2 SGD

```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
```

Simple and strong baseline.

### 49.3 Momentum

```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
```

Momentum remembers previous update direction. It can speed up learning and reduce zig-zagging.

### 49.4 Adam

```python
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
```

Adam adapts learning rates per parameter using running estimates of gradient mean and variance.

### 49.5 AdamW

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
```

AdamW decouples weight decay from Adam's adaptive update. It is common for transformers and modern deep learning.

### 49.6 Learning Rate Finder Intuition

Try learning rates from very small to large and watch loss.

Choose a learning rate before loss becomes unstable.

---

## 50. Embeddings and Recommendation Systems

### 50.1 What Is an Embedding?

An embedding maps an ID to a dense vector.

Examples:

- word ID -> word vector
- user ID -> user vector
- movie ID -> movie vector
- product ID -> product vector

### 50.2 Embedding Layer

```python
embedding = nn.Embedding(num_embeddings=10000, embedding_dim=64)

ids = torch.tensor([1, 50, 999])
vectors = embedding(ids)
print(vectors.shape)
```

Output shape:

```text
[3, 64]
```

### 50.3 Matrix Factorization Recommender

```python
class MatrixFactorization(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)

    def forward(self, user_ids, item_ids):
        user_vec = self.user_embedding(user_ids)
        item_vec = self.item_embedding(item_ids)
        dot = (user_vec * item_vec).sum(dim=1, keepdim=True)
        rating = dot + self.user_bias(user_ids) + self.item_bias(item_ids)
        return rating
```

Line by line:

- user embedding learns user preferences.
- item embedding learns item properties.
- dot product measures compatibility.
- bias terms learn user/item average tendencies.
- output is predicted rating.

---

## 51. Time Series Forecasting

### 51.1 Time Series Data

Time series is ordered by time.

Examples:

- sales per day
- temperature per hour
- stock price
- server CPU usage

### 51.2 Windowing

Convert sequence into supervised examples.

```text
[t1, t2, t3, t4, t5] -> predict t6
[t2, t3, t4, t5, t6] -> predict t7
```

### 51.3 Simple Window Dataset

```python
class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, series, window_size):
        self.series = torch.tensor(series, dtype=torch.float32)
        self.window_size = window_size

    def __len__(self):
        return len(self.series) - self.window_size

    def __getitem__(self, idx):
        x = self.series[idx:idx + self.window_size]
        y = self.series[idx + self.window_size]
        return x.unsqueeze(-1), y
```

Line by line:

- store numeric series as tensor.
- `window_size`: number of past time steps.
- length excludes final incomplete windows.
- `x`: input window.
- `y`: next value.
- `unsqueeze(-1)`: shape becomes `[window_size, 1]`.

### 51.4 Time Series Split

Do not randomly shuffle time series split.

Use:

```text
past -> train
middle -> validation
future -> test
```

---

## 52. Graph Neural Networks

### 52.1 What Is Graph Data?

Graph has:

- nodes
- edges
- node features
- edge features

Examples:

- social networks
- molecules
- roads
- recommendation graphs
- knowledge graphs

### 52.2 GNN Intuition

Each node updates itself by aggregating information from neighbors.

```text
new node representation = own features + neighbor features
```

### 52.3 Common GNN Tasks

- node classification
- graph classification
- link prediction
- recommendation

PyTorch ecosystem commonly uses PyTorch Geometric or DGL for GNNs.

---

## 53. Fine-Tuning Modern Models

### 53.1 Fine-Tuning Idea

Start from a pretrained model and continue training on your task.

Common examples:

- image classifier from ImageNet model
- text classifier from transformer
- speech model for domain-specific audio

### 53.2 Freeze vs Full Fine-Tune

Feature extraction:

```text
freeze backbone, train new head
```

Full fine-tune:

```text
train whole model with small learning rate
```

Partial fine-tune:

```text
freeze early layers, train later layers
```

### 53.3 Parameter-Efficient Fine-Tuning

For huge models, train only small added parameters.

Methods:

- adapters
- LoRA
- prefix tuning
- prompt tuning

These are common in LLM workflows.

---

## 54. Quantization, Pruning, and Distillation

### 54.1 Quantization

Quantization reduces numeric precision.

Example:

```text
float32 weights -> int8 weights
```

Benefits:

- smaller model
- faster inference
- lower memory use

Tradeoff:

- possible accuracy loss

### 54.2 Pruning

Pruning removes less important weights or structures.

Types:

- unstructured pruning: individual weights
- structured pruning: channels, heads, layers

### 54.3 Knowledge Distillation

A smaller student model learns from a larger teacher model.

```mermaid
flowchart LR
    Input["Input"] --> Teacher["Large teacher model"]
    Input --> Student["Small student model"]
    Teacher --> SoftTargets["Soft targets"]
    SoftTargets --> Student
```

Why useful:

- smaller deployment model
- faster inference
- teacher probabilities contain richer information than hard labels

---

## 55. Responsible Deep Learning

### 55.1 Bias and Fairness

Models can learn bias from data.

Examples:

- underperforming on minority groups
- biased hiring predictions
- unfair medical risk scoring

Mitigation:

- evaluate by subgroups
- improve data coverage
- audit labels
- use fairness metrics
- involve domain experts

### 55.2 Privacy

Risks:

- memorizing sensitive data
- leaking training examples
- exposing user information

Practices:

- remove sensitive data
- minimize collection
- access control
- differential privacy where needed
- secure storage

### 55.3 Safety

For high-stakes domains:

- validate carefully
- monitor after deployment
- keep human oversight
- document limitations
- define rollback process

---

## 56. Keras and TensorFlow Comparison

The timestamps mention Keras and TensorFlow, so here is the mental comparison.

TensorFlow:

- deep learning framework from Google ecosystem
- strong deployment ecosystem
- common in mobile/web/production pipelines

Keras:

- high-level API for building models
- user-friendly
- commonly associated with TensorFlow

PyTorch:

- Pythonic and flexible
- very popular in research and increasingly production
- strong debugging experience

Simple comparison:

| Area | PyTorch | TensorFlow/Keras |
|---|---|---|
| Style | Pythonic, dynamic | High-level Keras API, graph tooling |
| Research | very common | common |
| Beginner API | direct but explicit | Keras is very beginner-friendly |
| Debugging | natural Python debugging | improved, sometimes more framework-driven |
| Deployment | TorchScript/ONNX/export/ExecuTorch | TensorFlow Serving, Lite, JS |

Both can solve serious deep learning problems.

---

## 57. Production Checklist

### 57.1 Before Training

- problem is clearly defined
- target label is correct
- data source is documented
- train/validation/test split is honest
- baseline exists
- metric matches business goal
- privacy and compliance checked

### 57.2 During Training

- loss decreases
- validation metric tracked
- random seed recorded
- code version recorded
- data version recorded
- hyperparameters recorded
- model checkpoint saved
- early stopping considered

### 57.3 Before Deployment

- model loads correctly
- inference code tested
- latency measured
- memory measured
- errors handled
- input validation exists
- monitoring exists
- rollback plan exists
- model card or documentation exists

### 57.4 After Deployment

- monitor data drift
- monitor output drift
- monitor latency
- monitor errors
- collect feedback
- retrain when needed
- compare against previous model

---

## 58. Formula Cheat Sheet

Linear layer:

```text
y = xW^T + b
```

ReLU:

```text
max(0, x)
```

Sigmoid:

```text
1 / (1 + exp(-x))
```

Softmax:

```text
exp(x_i) / sum(exp(x_j))
```

Gradient descent:

```text
theta = theta - learning_rate * gradient
```

Mean squared error:

```text
mean((y_pred - y_true)^2)
```

Cross entropy intuition:

```text
penalize confident wrong predictions heavily
```

---

## 59. PyTorch Command and API Cheat Sheet

Tensors:

```python
torch.tensor(data)
torch.zeros(shape)
torch.ones(shape)
torch.randn(shape)
torch.arange(start, end, step)
x.to(device)
x.reshape(...)
x.permute(...)
x.squeeze()
x.unsqueeze(dim)
```

Autograd:

```python
x.requires_grad_(True)
loss.backward()
x.grad
with torch.inference_mode():
    ...
```

Models:

```python
class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x
```

Training:

```python
model.train()
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

Evaluation:

```python
model.eval()
with torch.inference_mode():
    preds = model(inputs)
```

Saving:

```python
torch.save(model.state_dict(), "model.pth")
model.load_state_dict(torch.load("model.pth"))
```

---

## 60. Final Mental Model

PyTorch deep learning can be remembered as:

```text
data -> tensors -> model -> logits -> loss -> gradients -> optimizer -> better model
```

For every project, ask:

1. What is the input?
2. What is the target?
3. What tensor shapes are expected?
4. What model architecture fits the problem?
5. What loss function matches the task?
6. What metric matters in the real world?
7. Is the train/test split honest?
8. Is the model overfitting or underfitting?
9. Can the model be saved, loaded, and reproduced?
10. Can it be monitored after deployment?

Deep learning is not only about bigger models. It is about data, objective, architecture, training, evaluation, and responsible deployment working together.
