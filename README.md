
# Zelestra X AWS ML Ascend Challenge - 2nd Edition  
### **Ranked 61 / 700 (Top 9%)**  
[Leaderboard Result](https://www.hackerearth.com/challenges/competitive/zelestra-x-aws-ml-ascend-challenge-second-edition/leaderboard/page/2/)

---

## 🧭 Abstract

This project was developed as part of the **Zelestra X AWS ML Ascend Challenge - 2nd Edition**, where participants were tasked with building a **machine learning pipeline to predict performance degradation and optimize solar panel efficiency**.  

Out of ~700 participants worldwide, this pipeline ranked **61st (Top 9%)** on the official leaderboard.

The approach centers around an **8-model stacked ensemble** with a **ridge regression meta-learner**, designed to **capture distinct feature interactions, learn non-linear dependencies**, and make robust predictions through **k-fold cross-validation**.

---

## ⚙️ Problem Statement

Develop a scalable machine learning pipeline that predicts **solar panel performance degradation** over time, considering multiple feature interactions such as environmental, operational, and system-level parameters.

The challenge demanded:
- High predictive accuracy on unseen data.
- Stability across multiple validation folds.
- Interpretability and generalizability.

---

## 🧩 Architecture Overview

### 1. Base Layer — 8 Distinct Learners

The ensemble’s foundation consists of **8 diverse models**, each designed to learn feature interactions in a unique way — maximizing representational diversity and ensuring that different data patterns are captured across learners.

| Category | Model | Distinct Learning Strategy |
|-----------|--------|-----------------------------|
| **Boosting Models (4)** | XGBoost, LightGBM, CatBoost, Explainable Boosting Machine (EBM) | Iteratively refine predictions through boosting, capturing non-linear feature interactions and explaining feature importance. |
| **Neural Models (4)** | Multilayer Perceptron (MLP), FT-Transformer, TabNet, Deep & Cross Network (DCN) | Leverage deep representations, attention mechanisms, and explicit feature crossing to capture complex dependencies and high-order feature interactions. |

Together, these 8 models **maximize feature interaction coverage** — where one model may overfit a specific interaction, another balances it by generalizing across deeper or orthogonal feature patterns.  

This architectural diversity forms the backbone of the stacked ensemble, providing the **ridge regression meta-learner** with rich, non-redundant base predictions.

---


### 2. Cross-Validation Strategy (K-Fold)

To ensure robustness, **5-Fold Cross Validation** is employed across all base learners:
- The dataset is split into 5 folds.
- Each model trains on 4 folds and validates on the 5th.
- This process repeats 5 times, ensuring that **every data point is used once for validation**.
- **Out-of-fold predictions** are generated for each base model — these become input features for the meta-learner.

This ensures:
- **No data leakage** between training and validation stages.
- **Reliable generalization** assessment for the meta-layer.

---

### 3. Meta-Learner — Ridge Regression Layer

The **Ridge Regression meta-learner** sits at the **top of the stack**, combining predictions from all 8 base learners.  

Key aspects:
- Uses **L2 regularization** to balance contributions of each model.  
- Learns **which model to trust more** for specific feature interactions.  
- Aggregates base model outputs into a single, stable prediction.

---

## 🧠 Why Stacked Ensemble?

Unlike a single model that learns one representation of data, **stacking learns how models complement one another**.

- Boosting models capture non-linear interactions.  
- Linear models balance overfitting by identifying global trends.  
- Random Forests provide stability through aggregation.  
- KNN captures local data behaviors.  

The ridge meta-learner then identifies **optimal weightings** for these models, minimizing validation loss across folds.

This architecture **maximizes variance reduction and bias correction simultaneously**, leading to superior out-of-sample performance.

---

## 🧪 Future Scope

- **Frontend Integration:** Couple this pipeline to a web-based interface for real-time regression on `.csv` inputs.  
- **Model Expansion:** Experiment with adding **Factorization Machines** or **Neural Networks** as additional base learners.  
- **Interpretability:** Introduce SHAP and LIME visualizations to interpret feature contributions.  
- **Efficiency Improvements:** Optimize ensemble parallelization and memory footprint.  

---

## 📊 Results Summary

| Metric | Description |
|---------|--------------|
| **Rank** | 61 / 700 (Top 9%) |
| **Pipeline Type** | 8-Model Stacked Ensemble |
| **Meta-Learner** | Ridge Regression |
| **Cross Validation** | 5-Fold CV |
| **Primary Use Case** | Solar Panel Performance Degradation Prediction |

---

### Author
**[Steve Sojan]**  
Machine Learning Engineer | AI for Social Impact  
📫 [https://www.linkedin.com/in/stevesojan/]

