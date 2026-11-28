# Hands-On Lab: Binary Addition as a Tensor Network

[![Open Student Notebook In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Spartoons/tn-binary-addition-lab/blob/main/Binary_Addition_TN_Student.ipynb)
[![Solutions In Colab](https://img.shields.io/badge/Solutions-Open%20in%20Colab-blue?logo=googlecolab)](https://colab.research.google.com/github/Spartoons/tn-binary-addition-lab/blob/main/Binary_Addition_TN_Solutions.ipynb)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **90-minute interactive coding lab** from the **[CVC Tensor Networks Workshop](https://qml.cvc.uab.es/tn-workshop/) (Day 1, Dec 1, 2026)** — turning Penrose diagrams and `np.einsum` into working binary adders, exponential bubbling speedups, differentiable 32-weight Tensor Network ML with zero-shot 64-bit extrapolation, and **probabilistic handwritten MNIST binary addition**.

Created by **Aran Oliveras** ([QML Group, Computer Vision Center — UAB](https://qml.cvc.uab.es/)), inspired by Prof. Tomotoshi Nishino's lecture at the European Tensor Networks School (Isaac Newton Institute, Cambridge).

---

## Quick Start (Zero Setup — Google Colab)

Click the badge below to launch the **Student Notebook** directly in Google Colab (pure `numpy` + `matplotlib` — no PyTorch or extra packages required; helper files download automatically in Cell 1):

- **Student Notebook (with `# TODO` exercises, hints & `assert` self-checks):**  
  [`Binary_Addition_TN_Student.ipynb`](https://colab.research.google.com/github/Spartoons/tn-binary-addition-lab/blob/main/Binary_Addition_TN_Student.ipynb)
- **Instructor Solutions Notebook (complete executed reference):**  
  [`Binary_Addition_TN_Solutions.ipynb`](https://colab.research.google.com/github/Spartoons/tn-binary-addition-lab/blob/main/Binary_Addition_TN_Solutions.ipynb)

---

## What You Will Build (90-Minute Roadmap)

| Section | Topic | Key Concept |
| :---: | :--- | :--- |
| **1** | **Warm-Up: Automated Contraction** (`Ex 1.1`) | Map named tensor legs to `np.einsum` integer sublists automatically (`contract_pair`). |
| **2** | **The Full-Adder Digit Tensor** (`Ex 2.1`) | Encode $a + D + c_{\text{in}} = 2c_{\text{out}} + s$ as a Rank-4 tensor $T^{(D)}$ ($2{\times}2{\times}2{\times}2$) and inspect 3D slices. |
| **3** | **2-Bit Ripple-Carry Chain** | Contract horizontal carry bonds $c_{\text{out}} \to c_{\text{in}}$ visually. |
| **4** | **Arbitrary 2D Digit Networks** (`Ex 4.1–4.2`) | Generalize `contract_einsum` to $N$ tensors and wire any $R \times C$ binary grid from strings. |
| **5** | **The Equivalence Puzzle** (`Ex 5.1`) | Prove `101 + 001 = 110 + 000` by closing boundary carries (`[1,0]` no-overflow vs. `[1,1]` mod-$2^C$) and visualize the 3D sum voxel cube. |
| **6** | **Scaling Up & "Bubbling"** | Hit `np.einsum`'s 52-index limit, fix it with column-by-column pairwise bubbling (10- & 12-bit), and contract **64-bit** additions in $<1\text{ ms}$ ($O(C)$). |
| **7** | **Differentiable TN vs. MLP** | Train a **32-weight** Tensor Network from 108 4-bit sums in pure NumPy (~2 s), rediscover the exact truth table, beat a 1,600-weight MLP, and **extrapolate zero-shot to 64-bit addition (100%)**. |
| **8** | **Bonus CVC Finale: Handwritten MNIST Addition** | Plug soft vision probabilities $[P(0), P(1)]$ from real 28×28 MNIST digits into our learned TN adder to propagate visual uncertainty across carry wires and compute exact sum distributions! |

---

## Run Locally

```bash
git clone https://github.com/Spartoons/tn-binary-addition-lab.git
cd tn-binary-addition-lab
pip install -r requirements.txt
jupyter notebook Binary_Addition_TN_Student.ipynb
```

## Repository Contents

- `Binary_Addition_TN_Student.ipynb` — Interactive workshop notebook with PRIMM prompts, `# TODO` blocks, collapsible hints, and instant `assert` checks.
- `Binary_Addition_TN_Solutions.ipynb` — Complete reference notebook with all cells executed and verified.
- `tn_plotter.py` — Programmatic Penrose diagram & 3D tensor voxel plotter (shared with [`intro-to-tensor-networks`](https://github.com/Spartoons/intro-to-tensor-networks)).
- `data/mnist_01.npz` — Compact subset of 500 real 28×28 MNIST `0` and `1` handwritten digits (~70 KB) for Section 8.
- `requirements.txt` — Minimal dependencies (`numpy`, `matplotlib`, `jupyter`).

## Companion Materials

- **Day 1 Morning Lecture Companion Course:** [Spartoons/intro-to-tensor-networks](https://github.com/Spartoons/intro-to-tensor-networks)
- **Workshop Website:** [qml.cvc.uab.es/tn-workshop](https://qml.cvc.uab.es/tn-workshop/)
