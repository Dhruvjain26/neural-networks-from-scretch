# Neural Networks from Scratch

A collection of hands-on Jupyter notebooks documenting my journey of learning, understanding, and revising the fundamentals of neural networks, deep learning, and machine learning.

This repository contains practical implementations, experiments, and explorations of important concepts, with an emphasis on understanding how things work under the hood rather than treating machine learning models as black boxes.

## About

This repository serves as my personal learning and revision space for AI/ML concepts.

The notebooks cover different topics, starting from the fundamentals of neural networks and automatic differentiation to language modelling, neural network optimization, and more advanced deep learning concepts.

Most notebooks are developed using Google Colab and are inspired by learning resources, lectures, research, and hands-on experimentation.

## Notebooks

### 1. Automatic Differentiation and Neural Networks

**Notebook:** `autograd-engine.ipynb`

Exploring the fundamentals of automatic differentiation and neural networks by building a small scalar-valued autograd engine.

**Topics Covered:**
- Scalar-valued computation and computational graphs
- Automatic differentiation
- Derivatives and gradients
- Backpropagation
- Building neurons and multilayer perceptrons
- Loss functions and gradient descent
- Training a neural network on a small dataset

**Results / Outcomes:**

- Implemented a scalar-valued autograd engine capable of tracking operations and calculating gradients through computational graphs.
- Built and trained a multilayer perceptron on a small dataset using manual backpropagation.
- Trained the network for 50 iterations using gradient descent.
- Reduced the training loss from approximately `0.002242` to `0.001612`.
- Final predictions closely matched the expected outputs:

| Input | Expected Output | Predicted Output |
|---|---:|---:|
| `[2, 3, -1]` | 1.0 | 0.9842 |
| `[3, -1, 0.5]` | -1.0 | -0.9864 |
| `[0.5, 1, 1]` | 1.0 | 0.9783 |
| `[-2, -1, -0.5]` | -1.0 | -0.9734 |

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dhruvjain26/neural-networks-from-scretch/blob/main/autograd-engine.ipynb)

**Learning Resources:**
- [Andrej Karpathy - Micrograd](https://github.com/karpathy/micrograd)
- [Neural Networks: Zero to Hero - Lecture 1](https://www.youtube.com/watch?v=VMj-3S1tku0)

---

### 2. Building a Character-Level Bigram Language Model

**Notebook:** `bigram-language-model.ipynb`

Exploring character-level language modelling by building a bigram model that learns to predict the next character in a sequence.

The notebook explores both a count-based approach and a neural-network-based approach to modelling character transitions and generating names.

**Topics Covered:**
- Dataset exploration and preprocessing
- Character-level tokenization and encoding
- Bigram character-level language models
- Character transition counts and probability distributions
- Sampling and generating names
- Neural network-based bigram modelling
- PyTorch tensors and one-hot encoding
- Negative log-likelihood loss
- Model training and gradient descent
- Model evaluation and loss comparison
- Model smoothing using additive (Laplace) smoothing
- Regularization

**Results / Outcomes:**

- Processed a dataset containing 32,033 names.
- Built a character transition frequency matrix to model the probability of one character following another.
- Generated new names using the count-based bigram model.
- Achieved an average negative log-likelihood of approximately `2.4541` using the count-based model.
- Implemented a neural-network-based bigram model using a weight matrix and softmax probabilities.
- Trained the neural model for 25 iterations, reducing the loss from approximately `3.8556` to `2.6318`.
- Evaluated the model on individual names, including `dhruv`, using negative log-likelihood.
- Explored how smoothing helps prevent infinite loss for character transitions that were not observed in the training data.

**Sample Generated Names (Count-Based Model):**

```text
anugeenvi
s
mabian
dan
stan
silaylelaremah
li
le
epiachalen
diza
```

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dhruvjain26/neural-networks-from-scretch/blob/main/bigram-language-model.ipynb)

**Dataset:**
- `names.txt` - Dataset containing names used for training and evaluating the character-level language model.

**Learning Resources:**
- [Andrej Karpathy - Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)
- [Makemore Part 1: Bigram Language Model - Notebook](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part1_bigrams.ipynb)
- [Lecture 2 - Building Makemore](https://www.youtube.com/watch?v=PaCmpygFfXo)

---

### 3. Building a Character-Level Language Model using MLP

**Notebook:** `mlp-language-model.ipynb`

Building a character-level language model using a Multilayer Perceptron (MLP) to predict the next character in a sequence based on a context of previous characters.

This notebook builds upon the bigram language model by introducing learned character embeddings and a neural network architecture capable of utilizing a longer context.

**Topics Covered:**
- Dataset preparation and context window creation
- Character encoding and vocabulary mapping
- Character embeddings and embedding lookup tables
- Building a Multilayer Perceptron (MLP)
- Hidden layers and activation functions (`tanh`)
- Forward propagation and backpropagation
- Negative log-likelihood and cross-entropy loss
- Mini-batch training and gradient descent
- Learning rate tuning and hyperparameter optimization
- Training, validation and test datasets
- Understanding underfitting and overfitting
- Visualizing learned character embeddings
- Experimenting with embedding dimensions and hidden layer sizes
- Generating names using the trained model

**Results / Outcomes:**

- Built a character-level MLP language model using a context window of 3 previous characters.
- Learned 10-dimensional character embeddings.
- Implemented a hidden layer with 100 neurons and a `tanh` activation function.
- Created training, development and test datasets using an 80/10/10 split.
- Trained the model using mini-batch gradient descent.
- Experimented with different embedding dimensions, hidden layer sizes, training iterations and learning rates.
- Achieved the following losses with the final recorded model:

| Metric | Loss |
|---|---:|
| Training Loss | 2.1280 |
| Validation Loss | 2.1678 |

- Generated new names by repeatedly predicting the next character using the learned character embeddings and MLP.

**Sample Generated Names:**

```text
carlah
ambril
khi
mili
taty
skansh
emmahnev
den
art
kaeli
nellara
chaily
kaleigh
ham
join
quinn
sulin
alianni
wazelonderryn
kai
```

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dhruvjain26/neural-networks-from-scretch/blob/main/mlp-language-model.ipynb)

**Dataset:**
- `names.txt` - Shared dataset used for training and evaluating the character-level language models.

**Learning Resources:**
- [Andrej Karpathy - Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)
- [Makemore Part 2: MLP - Notebook](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part2_mlp.ipynb)
- [Lecture 3 - Building Makemore Part 2: MLP](https://www.youtube.com/watch?v=TCH_1BHY58I)
- [Bengio et al. (2003) - A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html)

---

### 4. Understanding Activations, Gradients and Batch Normalization

**Notebook:** `batch-normalization.ipynb`

Exploring the internal workings of multilayer perceptrons by analyzing activation distributions, gradient flow, and the challenges involved in training neural networks.

This notebook builds upon the MLP language model by investigating how weight initialization affects activations and gradients, why neurons can become saturated, and how Batch Normalization helps stabilize training.

**Topics Covered:**
- Understanding activation statistics and distributions
- Weight initialization and Kaiming initialization
- Tanh activation saturation
- Forward pass activation analysis
- Backward pass gradient analysis
- Understanding vanishing and exploding gradients
- Visualizing activations and gradients
- Batch Normalization and its implementation
- Running mean and standard deviation
- Learnable scale and shift parameters
- Training and inference behavior of Batch Normalization
- Implementing neural network layers using PyTorch
- Monitoring parameter updates and training stability

**Results / Outcomes:**

- Trained an MLP language model on a dataset of 32,033 names.
- Investigated how poor weight initialization leads to saturated activations and unstable training.
- Improved initialization using Kaiming initialization with an appropriate gain for `tanh`.
- Analyzed activation and gradient distributions through histograms.
- Implemented Batch Normalization and examined its effect on activation distributions and training.
- Compared model performance across different initialization and normalization strategies.

**Recorded Model Results:**

| Model Configuration | Training Loss | Validation Loss |
|---|---:|---:|
| Original MLP | 2.1271 | 2.1599 |
| After fixing softmax initialization | 2.0696 | 2.1311 |
| After fixing tanh saturation | 2.0998 | 2.1352 |
| MLP with Kaiming initialization | 2.0377 | 2.1070 |
| MLP with Batch Normalization | 2.0515 | 2.0983 |
| MLP using custom modules (without BatchNorm) | 1.9641 | 2.0868 |
| MLP using custom modules (with BatchNorm) | 2.0069 | 2.0791 |

The experiments demonstrate how initialization and normalization influence activation distributions, gradient flow and model performance.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dhruvjain26/neural-networks-from-scretch/blob/main/batch-normalization.ipynb)

**Dataset:**
- `names.txt` - Shared dataset used for training and evaluating the character-level language models.

**Learning Resources:**
- [Andrej Karpathy - Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)
- [Makemore Part 3: Activations & Gradients, BatchNorm - Notebook](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part3_bn.ipynb)
- [Lecture 4 - Building Makemore Part 3](https://www.youtube.com/watch?v=P6sfmUTpUmc)

---

### 5. Manual Backpropagation

**Notebook:** `manual-backpropagation.ipynb`

Exploring backpropagation in detail by manually deriving and implementing gradients for the different operations involved in training a neural network.

This notebook builds upon the previous MLP and Batch Normalization experiments by breaking down the forward and backward passes into individual mathematical operations and implementing the backward pass without relying on automatic differentiation.

**Topics Covered:**
- Breaking down the forward pass into individual operations
- Manual implementation of backpropagation
- Understanding gradient flow through computational operations
- Chain rule and gradient propagation
- Verifying manually calculated gradients against PyTorch autograd
- Backpropagation through linear layers
- Backpropagation through embedding layers
- Backpropagation through `tanh`
- Backpropagation through Batch Normalization
- Backpropagation through cross-entropy loss
- Simplifying the backward pass for cross-entropy
- Simplifying the backward pass for Batch Normalization
- Manual parameter updates using gradient descent

**Results / Outcomes:**

- Manually implemented the backward pass for the different operations in an MLP language model.
- Compared manually calculated gradients with PyTorch's automatic differentiation.
- Verified that the manually calculated gradients closely matched PyTorch autograd, with very small numerical differences.
- Derived simplified expressions for backpropagation through cross-entropy loss and Batch Normalization.
- Trained a character-level MLP language model using the manually implemented backward pass.
- Trained the model for 200,000 iterations using mini-batch gradient descent.

**Recorded Model Results:**

| Metric | Loss |
|---|---:|
| Training Loss | 2.0696 |
| Validation Loss | 2.1102 |

**Sample Generated Names:**

```text
carmah
amille
khyimly
reity
skaessa
jazonte
delynn
jareei
nellara
chaiivon
leigh
ham
joce
quint
shoisea
jaddi
watell
dearyn
kai
eveilsabee
```

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dhruvjain26/neural-networks-from-scretch/blob/main/manual-backpropagation.ipynb)

**Dataset:**
- `names.txt` - Shared dataset used for training and evaluating the character-level language models.

**Learning Resources:**
- [Andrej Karpathy - Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)
- [Makemore Part 4 - Becoming a Backprop Ninja](https://github.com/karpathy/nn-zero-to-hero)

---

### 6. Building a WaveNet-Style Language Model

**Notebook:** `wave-net-language-model.ipynb`

Building a hierarchical character-level language model inspired by the WaveNet architecture. This notebook builds upon the previous MLP language model by introducing a hierarchical structure that processes groups of consecutive characters at different levels.

**Topics Covered:**
- Hierarchical character-level language modelling
- WaveNet-inspired neural network architecture
- Character embeddings
- Flattening consecutive character representations
- Custom neural network modules
- Building a sequential neural network model
- Batch Normalization
- Linear layers and `tanh` activation
- Hierarchical feature aggregation
- Model training and evaluation
- Training, development and test datasets
- Understanding tensor dimensions across network layers

**Results / Outcomes:**

- Processed a dataset containing 32,033 names.
- Built a character-level language model using a context window of 8 previous characters.
- Implemented 24-dimensional character embeddings.
- Implemented a hierarchical architecture using `FlattenConsecutive` modules to progressively combine pairs of character representations.
- Built three hierarchical hidden layers, each containing 128 neurons, with Batch Normalization and `tanh` activation.
- Implemented a custom sequential model using modules such as `Embedding`, `FlattenConsecutive`, `Linear`, `BatchNorm1d` and `Tanh`.
- Trained the WaveNet-style model for 200,000 iterations using mini-batch gradient descent.
- Used a learning rate of `0.1` for the first 150,000 iterations and `0.01` for the remaining iterations.
- Evaluated the final model on the training and development datasets.

**Recorded Model Results:**

| Metric | Loss |
|---|---:|
| Training Loss | 1.8586 |
| Development Loss | 2.0977 |

**Model Architecture:**

| Layer | Output Shape |
|---|---|
| Embedding | `(32, 8, 24)` |
| FlattenConsecutive | `(32, 4, 48)` |
| Linear + BatchNorm + Tanh | `(32, 4, 128)` |
| FlattenConsecutive | `(32, 2, 256)` |
| Linear + BatchNorm + Tanh | `(32, 2, 128)` |
| FlattenConsecutive | `(32, 256)` |
| Linear + BatchNorm + Tanh | `(32, 128)` |
| Output Linear | `(32, 27)` |

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dhruvjain26/neural-networks-from-scretch/blob/main/wave-net-language-model.ipynb)

**Dataset:**
- `names.txt` - Shared dataset used for training and evaluating the character-level language models.

**Learning Resources:**
- [Andrej Karpathy - Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)

---

## Tech Stack

- **Language:** Python
- **Environment:** Google Colab / Jupyter Notebook
- **Libraries:** NumPy, Matplotlib, PyTorch
- **Concepts:** Machine Learning, Deep Learning, Neural Networks, Automatic Differentiation, Language Modelling, Natural Language Processing

## Repository Structure

```text
neural-networks-from-scretch/
│
├── README.md
│
├── autograd-engine.ipynb
│
├── bigram-language-model.ipynb
│
├── mlp-language-model.ipynb
│
├── batch-normalization.ipynb
│
├── manual-backpropagation.ipynb
│
├── wave-net-language-model.ipynb
│
└── names.txt
```

## Getting Started

You can explore the notebooks directly on GitHub or run them using Google Colab.

1. Browse the notebooks in this repository.
2. Click the **Open In Colab** badge to launch a notebook.
3. Make sure the required `names.txt` dataset is available in the Colab working directory for the Makemore notebooks.
4. Run the cells sequentially.
5. Experiment with the code, modify implementations, and explore the concepts further.

Most notebooks are self-contained apart from their required datasets and dependencies.

## Goals

- Develop a strong understanding of machine learning and deep learning fundamentals.
- Understand the mathematics and intuition behind neural networks.
- Implement and experiment with important concepts through code.
- Explore how foundational concepts evolve into modern architectures and language models.
- Maintain a structured collection of learning experiments and revision material.

## Acknowledgements

This repository is inspired by various educational resources, lectures, tutorials, and open-source projects from the machine learning community.

Special thanks to [Andrej Karpathy](https://github.com/karpathy) for his educational contributions through the [Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero) series.

The implementations and experiments here are part of my personal learning journey, with the goal of developing my own understanding of the concepts.

---

**Note:** This is an evolving learning repository. New notebooks and experiments will be added as I continue exploring machine learning and deep learning.