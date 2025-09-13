1. Dataset Generation

A reproducible random dataset is created using NumPy.

Number of samples: m = 200

Input feature X_raw is generated uniformly in the range [0, 5].

Output target y is defined as:

𝑦
=
3
+
4
𝑥
+
𝜖
y=3+4x+ϵ

where 
𝜖
ϵ is Gaussian noise added using np.random.randn.

A bias column of ones is added to X for the intercept term.

Purpose: Simulate a noisy linear relationship for regression.

2. Visualizing the Raw Data

The code plots the scatter points (x vs y) to show the noisy linear pattern.

Plot title: “Linear Regression Solutions”

This forms the baseline for comparing fitted models.

3. Closed-form Solution (Normal Equation)

Formula used:

𝜃
=
(
𝑋
𝑇
𝑋
)
−
1
𝑋
𝑇
𝑦
θ=(X
T
X)
−1
X
T
y

Computed parameters are stored in theta_normal.

Intercept (theta0_normal) and slope (theta1_normal) are printed.

The fitted regression line is plotted in red (solid line).

Key Insight:

The Normal Equation provides the exact analytical solution in one step.

Works well for small/medium datasets, but matrix inversion becomes expensive for very large datasets.

4. Gradient Descent Implementation

Gradient Descent is coded manually (no sklearn).

Initialization: theta_gd = [0, 0].

Learning rate: eta = 0.05.

Iterations: 1000.

At each step:

Predictions = X @ theta_gd

Residuals = predictions - y

Gradients = (2/m) * X.T @ residuals

Parameters updated: theta_gd -= eta * gradients

Mean Squared Error (MSE) recorded in loss_history.

Final intercept (theta0_gd) and slope (theta1_gd) are printed.

Fitted regression line is plotted in green (dashed line).

A loss curve is plotted showing MSE decreasing steadily with iterations.

Key Insight:

Gradient Descent iteratively minimizes the error.

With proper learning rate, it converges close to the Normal Equation solution.

More scalable than Normal Equation for large datasets.

5. Comparison of Solutions

Both parameter sets are printed side by side:

Normal Equation result

Gradient Descent result

They are nearly identical, confirming correct implementation.

6. Explanation Output

At the end, the script prints a short explanation:

Normal Equation: Direct single-step exact solution.

Gradient Descent: Iterative approach, useful for large-scale problems or when matrix inversion is impractical.

Demonstrates that Gradient Descent converged effectively to the same solution.
