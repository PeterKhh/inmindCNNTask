# Improving CIFAR-10 Classification Accuracy

## Goal

Improve the accuracy of an existing CNN model on **CIFAR-10** by optimizing:

- training pipeline
- model architecture
- data preprocessing
- augmentation and regularization
- training strategy

Each improvement was implemented incrementally using **Git experiment branches**.

---

# Step 1 — Pipeline Improvements

### +1.12% accuracy

Initial improvements focused on stabilizing the training pipeline.

### Normalization

Input normalization:

```
normalized = (x − mean) / std
```

Without normalization:

- gradients become unstable
- training becomes slower

CIFAR-10 channel statistics:


| Channel | Mean   |
| ------- | ------ |
| Red     | 0.4914 |
| Green   | 0.4822 |
| Blue    | 0.4465 |


These were computed by analyzing all **50,000 training images**.

### Augmentation

Added:

- RandomCrop
- RandomHorizontalFlip

This helps the model generalize to slightly different image variations.

---

# Step 2 — Architecture Upgrade

### +3.02% accuracy

Replaced the original CNN with **ResNet18**.

ResNet introduces **skip connections**:

```
y = F(x) + x
```

Benefits:

- better gradient flow
- easier training of deeper networks
- preserves earlier feature information

---

# Step 2b — Training Stability Fix

### +21.12% accuracy

A critical bug was discovered in the **dataset split logic**.

### Problem

Training and validation datasets accidentally shared the same transform configuration.

This caused:

- incorrect augmentation behavior
- unstable training
- NaN losses

### Fix

- created independent dataset objects
- corrected transform assignment
- added gradient clipping
- added non-finite loss detection

This fix produced the **largest accuracy improvement**.

---

# Step 3 — Improved Training Recipe

### +4.74% accuracy

The training configuration was improved:

- longer training
- improved learning rate scheduling
- cosine decay with warmup

This allowed the network to converge properly.

---

# Step 4 — Stronger Augmentation

### +2.01% accuracy

Added **RandAugment**.

RandAugment automatically applies random transformations such as:

- rotation
- translation
- color adjustments
- contrast changes

This increases data diversity and improves generalization.

---

# Step 5 — MixUp Regularization

### +1.03% accuracy

MixUp trains the model using **combinations of images**.

```
x' = λx₁ + (1 − λ)x₂
y' = λy₁ + (1 − λ)y₂
```

Where λ is sampled from a **Beta distribution**.

Benefits:

- smoother decision boundaries
- improved robustness
- reduced overfitting

---

# Experiment Results


| Run   | Description               | Accuracy   |
| ----- | ------------------------- | ---------- |
| Run 1 | Baseline (Colab)          | **62.44%** |
| Run 2 | Pipeline improvements     | **63.56%** |
| Run 3 | ResNet18 architecture     | **66.58%** |
| Run 4 | Fixed split bug           | **87.70%** |
| Run 5 | Improved training recipe  | **92.44%** |
| Run 6 | Mixup and random augments | **95.48%** |


---

# Final Result

Through systematic improvements in:

- architecture
- data preprocessing
- augmentation
- training stability
- training strategy

the model accuracy improved from:

```
62.44% → 95.05%
```

This demonstrates the impact of **proper training practices and debugging in deep learning systems**.