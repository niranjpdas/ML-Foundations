# Linear Regression from Scratch (Batch Gradient Descent)

This project implements Linear Regression from scratch using Batch Gradient Descent.

Instead of relying on sklearn, the goal was to understand how the algorithm works internally—especially optimization, scaling, and evaluation.

---

## Key Learnings

- Gradient Descent can diverge (`inf` / `nan`) if learning rate is too high  
- Feature scaling is essential for stable and fast convergence  
- Data leakage occurs if preprocessing is done before train-test split  
- Test data must remain completely unseen during training  
- RMSE measures error magnitude, while R² measures model quality  
- Residual analysis helps detect hidden patterns or model limitations  

---

## Problem

Predict product sales based on advertising spend:

- TV  
- Radio  
- Newspaper  

---

## Approach

1. Load dataset  
2. Split into training and testing sets  
3. Apply feature scaling (fit on training only)  
4. Implement Linear Regression using Gradient Descent  
5. Train the model  
6. Evaluate using RMSE and R²  
7. Perform residual analysis  

---

## Implementation Overview

The model is implemented using Gradient Descent:

- Initialize weights and bias  
- Predict using: `y = X·w + b`  
- Compute Mean Squared Error (MSE)  
- Update parameters using gradients  
- Repeat until convergence  

---

## Training Behavior

The cost decreases rapidly in the initial iterations and stabilizes after ~100–200 iterations.

---

## Mistakes & Fixes

### 1. Exploding Cost (`inf` / `nan`)
**Cause:** High learning rate + unscaled features  
**Fix:** Feature scaling + reduced learning rate  

---

### 2. Data Leakage  
**Cause:** Scaling before train-test split  
**Fix:** Fit scaler only on training data  

---

### 3. Huge Test Error (~600k)  
**Cause:** Test data not scaled  
**Fix:** Applied `transform()` using same scaler  

---

## Model Validation (sklearn)

Sklearn's `LinearRegression` is used as a reference model to validate the custom implementation.

Both models produce nearly identical results, confirming the correctness of the custom Gradient Descent approach.

---

## Results

- Train MSE: ~2.67  
- Test MSE: ~2.90  
- RMSE: ~1.7  
- R² Score: ~0.90  

The model generalizes well and captures most of the variance in the data.

---

## Visualizations

- Actual vs Predicted scatter plot  
- Residual histogram  
- Residual vs prediction plot  

These plots confirm that:
- Predictions align closely with actual values  
- Errors are centered around zero  
- No major patterns remain in residuals  

---

## Conclusion

This project demonstrates a complete implementation of Linear Regression from scratch, along with proper debugging, evaluation, and validation.

The focus was not just on building the model, but on understanding its behavior and limitations.