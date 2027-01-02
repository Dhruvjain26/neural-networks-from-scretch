# Neural Networks from Scratch

A hands-on collection of Jupyter notebooks documenting my journey of learning neural networks and deep learning from the fundamentals.

This repository contains implementations and experiments inspired by [Andrej Karpathy's Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero) series. The goal is to understand how neural networks work internally by implementing concepts, experimenting with architectures, and studying the mathematics behind them.

Rather than relying entirely on high-level frameworks, I focus on understanding the underlying mechanics of neural networks, automatic differentiation, backpropagation, optimization, and language modelling.

## Notebooks

The notebooks are organized in the order in which I explored the concepts.

### 1. Autograd Engine

**Notebook:** `autograd-engine.ipynb`

Exploring automatic differentiation by building a simple autograd engine and understanding how gradients flow through computational graphs.

**Topics Covered:**
- Computational graphs and scalar-valued operations
- Forward and backward passes
- Chain rule and automatic differentiation
- Gradient accumulation
- Building a simple neural network
- Training a multilayer perceptron (MLP)
- Visualizing computational graphs

**Key Outcomes:**
- Implemented a basic scalar-valued autograd engine.
- Understood how backpropagation calculates gradients using the chain rule.
- Built and trained a simple neural network using the custom engine.
- Visualized computational graphs and gradient flow.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dhruvjain26/neural-networks-from-scretch/blob/main/autograd-engine.ipynb)

**Learning Resource:** [Micrograd – Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero/tree/master/lectures/micrograd)

---

### 2. Bigram Language Model

**Notebook:** `bigram-language-model.ipynb`

Building a character-level bigram language model to understand how language models learn character transition probabilities and generate names.

**Topics Covered:**
- Character-level language modelling
- Dataset preparation and vocabulary construction
- Character encoding and decoding
- Bigram counting and probability distributions
- Model evaluation using negative log likelihood (NLL)
- Maximum likelihood estimation
- Neural network-based bigram model
- Sampling from learned probability distributions

**Key Outcomes:**
- Built a bigram model using character transition counts.
- Implemented a neural network-based bigram language model.
- Compared count-based and neural network-based approaches.
- Generated names by sampling from learned character probabilities.

**Dataset:** `names.txt` — a dataset containing names used for training and evaluation.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dhruvjain26/neural-networks-from-scretch/blob/main/bigram-language-model.ipynb)

**Learning Resource:** [Makemore Part 1 – Bigram Language Model](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part1_bigrams.ipynb)

---

### 3. MLP Language Model

**Notebook:** `mlp-language-model.ipynb`

Building a character-level language model using a multilayer perceptron (MLP), introducing embeddings and context-based predictions.

**Topics Covered:**
- Character embeddings
- Context-based language modelling
- Embedding lookup tables
- Hidden layers and activation functions
- Tanh non-linearity
- Forward propagation
- Cross-entropy loss
- Mini-batch gradient descent
- Training, validation, and test datasets
- Sampling from the trained model

**Key Outcomes:**
- Implemented an MLP-based character-level language model.
- Learned continuous vector representations of characters.
- Used a fixed-length context to predict the next character.
- Trained the model using gradient-based optimization.
- Generated names using the trained network.

**Dataset:** `names.txt`

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dhruvjain26/neural-networks-from-scretch/blob/main/mlp-language-model.ipynb)

**Learning Resource:** [Makemore Part 2 – MLP](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part2_mlp.ipynb)

---

### 4. Batch Normalization

**Notebook:** `batch-normalization.ipynb`

Exploring the importance of initialization, activation statistics, and batch normalization while training neural networks.

**Topics Covered:**
- Activation statistics and initialization
- Softmax initialization
- Tanh saturation
- Kaiming initialization
- Batch normalization
- Running statistics
- Custom neural network modules
- Training and validation loss comparison

**Key Outcomes:**
- Investigated how initialization affects neural network training.
- Explored the effects of saturated tanh activations.
- Implemented batch normalization.
- Compared different initialization and normalization strategies.
- Built custom neural network modules and evaluated their performance.

**Dataset:** `names.txt`

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dhruvjain26/neural-networks-from-scretch/blob/main/batch-normalization.ipynb)

**Learning Resource:** [Makemore Part 3 – Activations & Batch Normalization](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part3_bn.ipynb)

---

### 5. Manual Backpropagation

**Notebook:** `manual-backpropagation.ipynb`

Understanding backpropagation at a deeper level by manually deriving and implementing gradients for every operation in a neural network.

Instead of relying on PyTorch's automatic differentiation for the backward pass, this notebook explicitly calculates gradients and compares them against PyTorch's autograd implementation.

**Topics Covered:**
- Forward pass broken down into individual operations
- Manual gradient calculation
- Chain rule and gradient propagation
- Gradient verification against PyTorch autograd
- Backpropagation through linear layers
- Backpropagation through tanh
- Backpropagation through batch normalization
- Backpropagation through cross-entropy loss
- Simplified gradients for cross-entropy
- Simplified gradients for batch normalization
- Manual parameter updates

**Key Outcomes:**
- Manually implemented backpropagation through the complete network.
- Verified manually calculated gradients against PyTorch autograd.
- Derived simplified backward expressions for cross-entropy and batch normalization.
- Trained a character-level MLP using manually calculated gradients.
- Generated names using the trained model.

**Training Results:**

| Metric | Loss |
|---|---:|
| Training Loss | 2.0696 |
| Validation Loss | 2.1102 |

**Sample Generated Names:**

`carmah`, `amille`, `khyimly`, `reity`, `skaessa`, `jazonte`, `delynn`, `jareei`, `nellara`, `chaiivon`

**Dataset:** `names.txt`

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dhruvjain26/neural-networks-from-scretch/blob/main/manual-backpropagation.ipynb)

**Learning Resource:** [Makemore Part 4 – Becoming a Backprop Ninja](https://github.com/karpathy/nn-zero-to-hero)

---

### 6. WaveNet Language Model

**Notebook:** `wave-net-language-model.ipynb`

Building a hierarchical character-level language model inspired by WaveNet. The notebook introduces a more structured architecture that processes groups of characters and progressively combines their representations.

**Topics Covered:**
- Hierarchical neural network architectures
- WaveNet-inspired language modelling
- Character embeddings
- Flattening consecutive groups of features
- Custom neural network modules
- Sequential model construction
- Linear layers and batch normalization
- Tanh activation
- Hierarchical feature aggregation
- Training and evaluation
- Name generation

**Key Outcomes:**
- Implemented a hierarchical WaveNet-style language model.
- Used consecutive character representations as input to progressively deeper layers.
- Built a network using custom modules such as `FlattenConsecutive`, `Linear`, `BatchNorm1d`, and `Tanh`.
- Trained the model using mini-batch gradient descent.
- Evaluated the model on training and development datasets.

**Architecture:**

| Layer | Output Shape |
|---|---|
| Embedding | (32, 8, 24) |
| FlattenConsecutive | (32, 4, 48) |
| Linear + BatchNorm + Tanh | (32, 4, 128) |
| FlattenConsecutive | (32, 2, 256) |
| Linear + BatchNorm + Tanh | (32, 2, 128) |
| FlattenConsecutive | (32, 256) |
| Linear + BatchNorm + Tanh | (32, 128) |
| Output Linear | (32, 27) |

**Training Results:**

| Metric | Loss |
|---|---:|
| Training Loss | 1.8586 |
| Development Loss | 2.0977 |

**Dataset:** `names.txt`

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dhruvjain26/neural-networks-from-scretch/blob/main/wave-net-language-model.ipynb)

**Learning Resource:** [Makemore Part 5 – Building a WaveNet](https://github.com/karpathy/nn-zero-to-hero)

---

## 🛠️ Tech Stack

- **Python** – Primary programming language
- **PyTorch** – Tensor operations, neural network training, and gradient verification
- **NumPy** – Numerical computing
- **Matplotlib** – Visualization and plotting
- **Jupyter Notebook / Google Colab** – Experimentation and documentation

## 📁 Repository Structure

```text
neural-networks-from-scretch/
│
├── README.md
├── names.txt
│
├── autograd-engine.ipynb
├── bigram-language-model.ipynb
├── mlp-language-model.ipynb
├── batch-normalization.ipynb
├── manual-backpropagation.ipynb
└── wave-net-language-model.ipynb
```

## 🚀 Getting Started

### Option 1: Google Colab

Each notebook includes an **Open in Colab** badge. Click the badge to open and execute the notebook directly in Google Colab.

### Option 2: Run Locally

Clone the repository:

```bash
git clone https://github.com/Dhruvjain26/neural-networks-from-scretch.git
cd neural-networks-from-scretch
```

Install the required dependencies:

```bash
pip install torch numpy matplotlib jupyter
```

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open any notebook and execute the cells.

**Note:** The Makemore notebooks use `names.txt` as their dataset. Keep the dataset in the repository root or update the notebook's dataset-loading path accordingly.

## 🎯 Goals

- Build a strong understanding of neural networks from first principles.
- Understand automatic differentiation and backpropagation.
- Explore how neural networks learn representations.
- Implement and experiment with different neural network architectures.
- Understand the fundamentals of language modelling.
- Progress from simple neural networks to more complex architectures.

## 🙏 Acknowledgements

A major source of inspiration for this repository is Andrej Karpathy's **[Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)** course.

The notebooks are my own learning implementations and experiments based on the concepts taught in the course.

---

⭐ If you find this repository useful, feel free to explore the notebooks and follow along with the learning journey!