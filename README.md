# Multi-Source Unsupervised Domain Adaptation for Cross-Project Software Defect Prediction

A research implementation for enhancing defect prediction across software projects using a **multi-source adversarial domain adaptation** approach with ensemble learning and source selection strategies.

---

## 📘 Abstract

Defect prediction across software projects is hindered by domain shifts—variations in metrics, code structure, and project characteristics. This project proposes a **multi-source unsupervised domain adaptation (MS-UDA)** framework that aligns multiple labeled source projects to an unlabeled target project using **adversarial learning and stacking ensembles**.

- Knowledge from multiple sources is aligned using Wasserstein-based adversarial training.
- G-SMOTE-NFM balances class distributions.
- Top-k sources are selected based on Jensen-Shannon divergence.
- Random Forest classifiers are trained per source and combined via a Logistic Regression meta-learner.

This model significantly improves defect detection accuracy and recall in target projects, even with no labeled data.

---

## 🎯 Objectives

- Improve generalization of CPDP (Cross-Project Defect Prediction) models via domain adaptation.
- Enable selective source domain alignment using JS-divergence ranking.
- Enhance predictive performance using adversarial training + ensemble stacking.

---

## 🧠 Methodology Overview

1. **Source Selection**  
   Rank available source domains using Jensen-Shannon divergence w.r.t. the target project.

2. **Preprocessing**  
   - Numeric-only feature selection  
   - Normalize [0, 1]  
   - Class balancing using **G-SMOTE-NFM**

3. **Domain Adaptation**  
   - Adversarial alignment using Wasserstein loss + gradient penalty  
   - Target encoder + domain discriminator via TensorFlow

4. **Classifier Training**  
   - Random Forest per aligned source (train/test: 80/20)
   - Ranked by recall

5. **Ensemble via Stacking**  
   - Top-3 classifiers combined with Logistic Regression as meta-learner

---

## 🗃️ Datasets

- **PROMISE Dataset**  
  Apache projects: Ant, Forrest, Ivy, Log4j, POI, Synapse, Velocity, Xalan, Xerces

- **AEEEM Dataset**  
  Eclipse-based: Equinox, JDT, Lucene, Mylyn, PDE

Both datasets are pre-structured CSVs containing software metrics and defect labels:contentReference[oaicite:0]{index=0}.

---

## 🧪 Experimental Setup

- **Hardware**: NVIDIA RTX 3060 (6 GB VRAM)  
- **Software**:
  - Python 3.10  
  - TensorFlow  
  - PyTorch 2.0  
  - Scikit-learn  
- **Training**:
  - Epochs: 500 per source  
  - Batch size: 32  
  - Metric: **Recall**, **F1-score**, **G-Mean**, **Accuracy**:contentReference[oaicite:1]{index=1}

---

## 📊 Results Summary

| Metric   | Baseline | Proposed |
|----------|----------|----------|
| Accuracy | 70.09%   | **90.78%** |
| Recall   | Lower    | **91.3%** |
| G-Mean   | 63.9%    | **91.4%** |

> Significant improvement in imbalanced classification and generalization across unseen target projects:contentReference[oaicite:2]{index=2}

---

## 📁 Directory Structure

```bash
├── data/
│   ├── PROMISE/
│   └── AEEEM/
├── models/
│   └── saved_models/
├── results/
│   └── metrics/
├── src/
│   ├── train_adaptation.py
│   ├── train_classifiers.py
│   ├── train_stacking.py
│   └── evaluate.py
├── requirements.txt
└── README.md
```




## 🚀 How to Run

```bash
# Clone the repository

# (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate  # or use venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt
```



## ▶️ Run the Pipeline

```bash
# Step 1: Adversarial adaptation (source → target)
python src/train_adaptation.py --source PROMISE --target Mylyn

# Step 2: Train Random Forest classifiers
python src/train_classifiers.py

# Step 3: Perform stacking ensemble
python src/train_stacking.py

# Step 4: Evaluate predictions
python src/evaluate.py
```

