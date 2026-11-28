# Hands-On Lab: Binary Addition & MNIST Classification with Tensor Networks

[![Open Student Notebook In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Spartoons/tn-binary-addition-lab/blob/main/Binary_Addition_TN_Student.ipynb)
[![Solutions In Colab](https://img.shields.io/badge/Solutions-Open%20in%20Colab-blue?logo=googlecolab)](https://colab.research.google.com/github/Spartoons/tn-binary-addition-lab/blob/main/Binary_Addition_TN_Solutions.ipynb)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **90-minute hands-on coding lab** from the **[CVC Tensor Networks Workshop](https://qml.cvc.uab.es/tn-workshop/) (Day 1, Dec 1, 2026)** — implementing binary addition as a Tensor Network, contraction-order ("bubbling") benchmarks, a 32-weight differentiable adder vs. an MLP, and a **Rank-1 MPS MNIST classifier vs. a 2D CNN**, all in pure NumPy.

Created by **Aran Oliveras** ([QML Group, Computer Vision Center — UAB](https://qml.cvc.uab.es/)), inspired by Prof. Tomotoshi Nishino's lecture at the European Tensor Networks School (Isaac Newton Institute, Cambridge).

---

## Quick Start (Google Colab)

Open the Student Notebook directly in Google Colab (pure `numpy` + `matplotlib`, no PyTorch required; helper files download automatically in Cell 1):

- **Student Notebook (exercises, hints & `assert` checks):**  
  [`Binary_Addition_TN_Student.ipynb`](https://colab.research.google.com/github/Spartoons/tn-binary-addition-lab/blob/main/Binary_Addition_TN_Student.ipynb)
- **Solutions Notebook (complete executed reference):**  
  [`Binary_Addition_TN_Solutions.ipynb`](https://colab.research.google.com/github/Spartoons/tn-binary-addition-lab/blob/main/Binary_Addition_TN_Solutions.ipynb)

---

## Lab Contents

| Section | Topic | Key Concept |
| :---: | :--- | :--- |
| **1** | **Warm-Up: Automated Contraction** (`Ex 1.1`) | Map named tensor legs to `np.einsum` integer sublists (`contract_pair`). |
| **2** | **Full-Adder Digit Tensor** (`Ex 2.1`) | Encode $a + D + c_{\text{in}} = 2c_{\text{out}} + s$ as a Rank-4 tensor $T^{(D)}$ and inspect 3D slices. |
| **3** | **2-Bit Ripple-Carry Chain** | Contract horizontal carry bonds $c_{\text{out}} \to c_{\text{in}}$. |
| **4** | **Arbitrary 2D Digit Networks** (`Ex 4.1–4.2`) | Generalize `contract_einsum` to $N$ tensors and wire any $R \times C$ binary grid. |
| **5** | **Circuit Equivalence** (`Ex 5.1`) | Prove `101 + 001 = 110 + 000` by closing boundary carries (`[1,0]` no-overflow vs. `[1,1]` mod-$2^C$). |
| **6** | **Scaling Up & Bubbling** | Bypass `np.einsum`'s 52-index limit with pairwise bubbling and run 64-/128-bit addition in $<2\text{ ms}$ ($O(C)$). |
| **7** | **Differentiable TN vs. MLP** | Train a 32-weight TN on 108 4-bit sums in pure NumPy (~2.5 s), compare to a 1,616-weight MLP, and test zero-shot 64-bit extrapolation. |
| **8** | **Rank-1 MPS on MNIST vs. 2D CNN** | Train a 4,056-parameter Rank-1 MPS classifier on 10-class MNIST and compare loss curves, parameter count, speed, and test accuracy against a 2D CNN. |

---

## Run Locally

```bash
git clone https://github.com/Spartoons/tn-binary-addition-lab.git
cd tn-binary-addition-lab
pip install -r requirements.txt
jupyter notebook Binary_Addition_TN_Student.ipynb
```

## Repository Files

- `Binary_Addition_TN_Student.ipynb` — Student notebook with `# TODO` blocks, collapsible hints, and `assert` checks.
- `Binary_Addition_TN_Solutions.ipynb` — Complete executed reference notebook.
- `tn_plotter.py` — Programmatic Penrose diagram and 3D voxel plotter.
- `data/mnist_10class.npz` — Balanced subset of 3,000 real 28×28 MNIST images across all 10 classes `0..9` (~487 KB).
- `requirements.txt` — `numpy`, `matplotlib`, `jupyter`.

## Related Materials

- **Day 1 Morning Lecture Companion Repo:** [Spartoons/intro-to-tensor-networks](https://github.com/Spartoons/intro-to-tensor-networks)
- **Workshop Website:** [qml.cvc.uab.es/tn-workshop](https://qml.cvc.uab.es/tn-workshop/)
