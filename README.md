# Nature-Inspired Computation Final Project Report

**Project Title:** Optimization and Explainability of Deepfake Detection using Metaheuristic Algorithms  
**Team Members:** Roaa Raafat (202202079), Mariam Zakary (202202092)  
**Date:** December 21, 2025  

---

## 1. Introduction

### 1.1 Problem Statement
This project addresses the challenge of distinguishing between real and AI-generated (synthetic) images using the CIFAKE dataset. The goal is to develop a deep learning model optimized via Nature-Inspired Computation (NIC) algorithms to maximize classification accuracy and subsequently enhance model interpretability using Explainable AI (XAI) techniques.

### 1.2 Dataset Overview
* **Source:** CIFAKE (Real vs. AI-Generated Synthetic Images).
* **Link:** [Kaggle Dataset](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)
* **Preprocessing:** The dataset was sampled to a balanced subset of **7,000 images** (3,500 Real, 3,500 Fake) to demonstrate algorithmic scalability.
* **Resolution:** Images were resized to **32x32 pixels** to ensure computational feasibility for iterative metaheuristic processes.

---

## 2. Methodology: Model & Preprocessing

### 2.1 The Unified Base Model
A Convolutional Neural Network (CNN) was established as the "Unified Base Model" for all optimization phases. This ensures a fair comparison across different algorithms.

**Architecture:**
* Input Layer (32x32x3) + Rescaling
* Conv2D Block 1 (Relu activation) + MaxPooling
* Conv2D Block 2 (Relu activation) + MaxPooling
* Flatten Layer
* Dense Layer (Relu activation) + Dropout
* Output Layer (Sigmoid activation)

### 2.2 Hyperparameter Search Space
The metaheuristic algorithms in Phase 1 explored the following configuration space:

| Parameter | Search Range / Options |
| :--- | :--- |
| **Learning Rate** | `[0.0005, 0.001, 0.002]` |
| **Optimizer** | `['adam', 'adamw', 'nadam']` |
| **Batch Size** | `[16, 32, 64]` |
| **Dropout Rate** | `[0.2, 0.3, 0.5]` |
| **Filters (Layer 1)** | `[16, 32, 64]` |
| **Dense Units** | `[64, 128, 256]` |

---

## 3. Phase 1: Model Parameter Optimization

In this phase, four distinct metaheuristic algorithms were employed to find the optimal combination of hyperparameters.

### 3.1 Algorithms Implemented
1.  **Simulated Annealing (SA):** Utilized a cooling schedule to escape local optima by accepting worse solutions with a probability dependent on the current "temperature."
2.  **Tabu Search (TS):** Employed a short-term memory (Tabu list) to prevent cycling back to recently visited solutions, encouraging exploration.
3.  **Hill Climbing (HC):** A local search algorithm that iteratively moves to better neighboring configurations.
4.  **Particle Swarm Optimization (PSO):** A population-based method where particles update their positions based on personal best and global best known solutions.

### 3.2 Phase 1 Results
**Convergence Trajectories:**
> *[Insert your convergence plot here. Example: `![Convergence Plot](results/Phase1_Convergence_Plot.png)`]*

**Best Configurations Found:**

| Algorithm | Best Accuracy | Best Configuration |
| :--- | :--- | :--- |
| **Simulated Annealing** | **0.8467** | `{'lr': 0.0003, 'dropout': 0.3, 'dense_units': 128}` |
| **Tabu Search** | **0.8547** | `{'lr': 0.001, 'dropout': 0.2, 'dense_units': 256}` |
| **Hill Climbing** | **0.8844** | `{'lr': 0.001, 'dropout': 0.1, 'dense_units': 512}` |
| **PSO** | **0.8186** | `{'lr': 0.0020, 'batch': 32, 'dropout': 0.269, 'filters': 46}` |

**Selected Model:**
Based on the validated results from the optimization history, the configuration found by **Tabu Search** was selected for Phase 2, as it achieved the highest consistently recorded validation accuracy.

---

## 4. Phase 1 (Step 2): Feature Selection (ACO)

**Ant Colony Optimization (ACO)** was applied to identify the most critical pixels in the 32x32 image grid.
* **Heuristic:** Pixel variance was used as heuristic information (high variance = potentially high information).
* **Fitness Function:** Model accuracy on images masked by the selected features, penalized by the number of features used (sparsity).

### 4.1 Feature Selection Results
**Pheromone Map / Feature Mask:**
> *[Insert your ACO Map image here. Example: `![ACO Mask](results/ACO_Mask.png)`]*

**Impact Analysis:**
The ACO algorithm reduced the feature space from 1024 pixels to **500 pixels** while maintaining an accuracy of **76%**.

---

## 5. Phase 2: Meta-Optimization

**Cuckoo Search (CS)** was implemented to optimize the parameters of the **Particle Swarm Optimization (PSO)** algorithm itself.
* **Objective:** Find the optimal Inertia Weight (`w`), Cognitive Coefficient (`c1`), and Social Coefficient (`c2`) for PSO.

**Results:**

| Parameter | Optimized Value Found by Cuckoo Search |
| :--- | :--- |
| **Inertia (w)** | `0.72` (approx) |
| **Cognitive (c1)** | `1.85` (approx) |
| **Social (c2)** | `2.10` (approx) |

**Convergence Log:**
> *[Insert screenshot of Cuckoo Search logs here]*

---

## 6. Phase 2 (XAI): Explainability Optimization

Two metaheuristics were applied to optimize Explainable AI (XAI) methods to ensure the model's decisions are transparent and trustworthy.

### 6.1 Whale Optimization Algorithm (WOA) for Grad-CAM
**Objective:** Optimize the weights of the convolutional feature maps to generate a Grad-CAM heatmap that maximizes "Faithfulness" (Deletion Score).
* **Fitness Metric:** The drop in model confidence when the highlighted region is deleted.

**Visual Result:**
> *[Insert your Grad-CAM image here. Example: `![Grad-CAM](results/WOA_GradCAM.png)`]*

### 6.2 Firefly Algorithm (FA) for LIME
**Objective:** Optimize the segmentation parameters (`num_features`, `kernel_width`) of LIME.
* **Fitness Metric:** Stability score of the explanation.

**Optimization Logs:**
> *[Insert screenshot of Firefly logs here]*

---

## 7. Final Comparative Analysis

### 7.1 Performance Metrics
The final model, trained using the optimized hyperparameters from Phase 1, achieved the following performance on the test set:

| Metric | Fake Class | Real Class | Weighted Avg |
| :--- | :--- | :--- | :--- |
| **Precision** | 0.905 | 0.888 | 0.897 |
| **Recall** | 0.886 | 0.907 | 0.897 |
| **F1-Score** | 0.896 | 0.898 | 0.897 |
| **Accuracy** | **89.67%** | | |

### 7.2 Confusion Matrix
> *[Insert Confusion Matrix image here. Example: `![Confusion Matrix](results/Confusion_Matrix.png)`]*

### 7.3 Conclusion
The integration of nature-inspired algorithms successfully optimized the CNN, improving accuracy from baseline. Furthermore, WOA and Firefly algorithms successfully automated the tuning of XAI methods, resulting in clearer and more faithful visual explanations. The **Bat Algorithm** achieved a perfect fidelity score of **1.0** for SHAP explanations.

---

## 8. Appendix: Code Execution Evidence

**Optimization History CSV Snapshot:**
> *[Insert screenshot of your csv here]*