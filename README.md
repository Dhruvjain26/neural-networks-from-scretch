# Neural Networks from Scratch

A collection of hands-on Jupyter notebooks documenting my journey of learning, understanding, and revising the fundamentals of neural networks, deep learning, and machine learning.

This repository contains practical implementations, experiments, and explorations of important concepts, with an emphasis on understanding how things work under the hood rather than treating machine learning models as black boxes.

## About

This repository serves as my personal learning and revision space for AI/ML concepts.

The notebooks cover different topics, starting from the fundamentals of neural networks and automatic differentiation to language modelling and more advanced deep learning concepts.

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

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dhruvjain26/neural-networks-from-scretch/blob/main/mlp-language-model.ipynb)

**Dataset:**
- `names.txt` - Shared dataset used for training and evaluating the character-level language models.

**Learning Resources:**
- [Andrej Karpathy - Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)
- [Makemore Part 2: MLP - Notebook](https://github.com/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part2_mlp.ipynb)
- [Lecture 3 - Building Makemore Part 2: MLP](https://www.youtube.com/watch?v=TCH_1BHY58I)
- [Bengio et al. (2003) - A Neural Probabilistic Language Model](https://www.jmlr.org/papers/v3/bengio03a.html)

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
└── names.txt
```

## Getting Started

You can explore the notebooks directly on GitHub or run them using Google Colab.

1. Browse the notebooks in this repository.
2. Click the **Open In Colab** badge to launch a notebook.
3. Run the cells sequentially.
4. Experiment with the code, modify implementations, and explore the concepts further.

Most notebooks are self-contained and do not require a local development environment.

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