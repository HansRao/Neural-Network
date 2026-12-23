# Multi-Layer Neural Network in C++

A feedforward neural network with backpropagation implemented from scratch in standard C++ (no external machine-learning libraries) for binary classification on a spiral dataset. Built as part of Scientific Computing coursework at the University of Manchester.

## Overview
- **Task:** Binary classification of 2D spiral training data.
- **Architecture:** Configurable multi-layer feedforward network using `tanh` activation functions and backpropagation.
- **Analysis:** Benchmarked architecture depth against width, profiled training runtime, and analysed convergence behaviour in a LaTeX Beamer report ([project2_a.pdf](project2_a.pdf)).

## Repository Structure
### Authored Files
- `my_task4.cpp` — Entry point, training loop, evaluation, and benchmark runner.
- `project2_a.h` — Core neural network architecture, forward pass, and backpropagation implementation.

### Provided / Supporting Files
- `dense_linear_algebra.h` — Course-provided dense linear algebra helpers.
- `project2_a_basics.h` — Course-provided starter/utility declarations for Project 2.
- `project2_a.pdf` — Compiled LaTeX Beamer presentation with architecture comparisons and convergence plots.

## Build & Run
Requires a C++17 (or later) compiler such as `g++` or `clang++`:

```bash
g++ -std=c++17 -O2 my_task4.cpp -o nn_classifier
./nn_classifier
```
