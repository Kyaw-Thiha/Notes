# Least Squares Regression
[[Least Squares Regression|Least squares regression]] chooses the line that minimizes the sum of squared differences.

![image|400](https://notes-media.kthiha.com/Least-Squares-Regression/d4e422397f98f1120c741f89c398ffb1.png)

---
## Mechanism
### Setup

Let $y = b_1 + b_2 x$ be the hypothetical line through the points, where $b_1$ and $b_2$ are unknown.

- Observed value: $y_i$
- Predicted value from the line: $\hat{y}_i = b_1 + b_2 x_i$
- Error (deviation): $y_i - \hat{y}_i = y_i - b_1 - b_2 x_i$


---
### Goal
Find $b_1$ and $b_2$ that minimize the sum of squared errors:

$$\sum_{i=1}^n (y_i - \hat{y}_i)^2 = \sum_{i=1}^n (y_i - b_1 - b_2 x_i)^2$$

---
### Differentiate and set to zero
Differentiating $b_{1}$, we get
$$\frac{\partial}{\partial b_1} = 2\sum (y_i - b_1 - b_2 x_i)(-1) = 0 \qquad \text{(I)}$$ 
Differentiating $b_{2}$, we get
$$\frac{\partial}{\partial b_2} = 2\sum (y_i - b_1 - b_2 x_i)(-x_i) = 0 \qquad \text{(II)}$$


Solving $\text{I}$ and $\text{II}$ together gives $b_1$ and $b_2$.

---
### Solution
Hence, we get the solution for $b_{1}$ as
$$\boxed{b_1 = \bar{y} - b_2\bar{x}}$$
and $b_{2}$ as
$$\boxed{b_2 = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2} = \frac{\sum x_i y_i - n\bar{x}\bar{y}}{\sum x_i^2 - n\bar{x}^2}}$$

---
## Classical Linear Regression under Normality
### Assumptions
As assume the following:
- $x$ is fixed (not a random variable).
- $Y \mid X = x \sim N(\beta_1 + \beta_2 x,\ \sigma^2)$, so the mean of $Y$ is linear in $x$ and the variance $\sigma^2$ is constant.
- The $y_i$'s are independent.
- We are interested in $\beta_1, \beta_2$.

For each observation:
$$
Y_i \mid X_i = x_i \sim N(\beta_1 + \beta_2 x_i,\ \sigma^2)
$$

The mean changes with $x_i$, unlike the iid case where every $Y_i$ has the same mean $\mu$.

---
### Likelihood

Multiply the $n$ independent Normal densities:

$$L(\beta_1, \beta_2, \sigma^2) = (2\pi\sigma^2)^{-n/2}\exp\left[-\frac{1}{2\sigma^2}\sum_{i=1}^n (y_i - \beta_1 - \beta_2 x_i)^2\right]$$

---
### Maximizing the likelihood
For any given $\sigma^2$, $L$ is maximized when $\sum (y_i - \beta_1 - \beta_2 x_i)^2$ is minimized. So the MLEs equal the least squares estimates:

$$
\boxed{\hat{\beta}_1 = b_1 = \bar{y} - b_2\bar{x}}
$$ 
and for $\hat{\beta}_{2}$, we have
$$
\boxed{\hat{\beta}_2 = b_2 = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2} = \frac{\sum x_i y_i - n\bar{x}\bar{y}}{\sum x_i^2 - n\bar{x}^2}}
$$

---
## Interpreting the Regression Parameters

The model is $Y_i \mid X_i = x_i \sim N(\beta_1 + \beta_2 x_i,\ \sigma^2)$, so

$$E[Y_i \mid X_i = x_i] = \mu_i = \beta_1 + \beta_2 x_i$$

- **$\beta_1$ (intercept):** the expected value of $Y$ when $X = 0$.
- **$\beta_2$ (slope):** the change in the expected value of $Y$ for a 1-unit increase in $X$.

---
### Alternative Parameterization (Error Form)
This is the same model as
$$
Y_i = \beta_1 + \beta_2 x_i + \epsilon_i, \qquad \epsilon_i \overset{iid}{\sim} N(0, \sigma^2)
$$
where
- $\epsilon_i$ is the **random error**. It is unobserved.
- Solving for it: $\epsilon_i = Y_i - \beta_1 - \beta_2 x_i$.

This is equivalent to

$$Y_i \overset{iid}{\sim} N(\beta_1 + \beta_2 x_i,\ \sigma^2)$$

because adding the constant $\beta_1 + \beta_2 x_i$ to a $N(0, \sigma^2)$ variable shifts its mean and leaves the variance unchanged.

---
## Properties of the Regression Estimators
### Parameters vs. estimates vs. estimators

|Term|Symbol|Meaning|
|---|---|---|
|Parameters|$\beta_1, \beta_2$|True population intercept and slope (fixed, unknown)|
|Estimates|$b_1, b_2$|Values computed from our one sample|
|Estimators|$B_1, B_2$|Random variables: they change from sample to sample|

This matches $\mu$ (parameter), $\bar{X}$ (estimator) and $\bar{x}$ (estimate).

---
### Estimators as random variables

Treat $x$ as a fixed constant and $Y$ as the random variable:

$$B_1 = \bar{Y} - B_2\bar{x}, \qquad B_2 = \frac{\sum (x_i - \bar{x})(Y_i - \bar{Y})}{\sum (x_i - \bar{x})^2}$$

---
### $B_2$ is a linear combination of the $Y_i$'s

Expand the numerator. The $\bar{Y}$ part vanishes because $\sum (x_i - \bar{x}) = 0$:

$$B_2 = \frac{\sum (x_i - \bar{x})Y_i}{\sum (x_i - \bar{x})^2} - \underbrace{\frac{\bar{Y}\sum (x_i - \bar{x})}{\sum (x_i - \bar{x})^2}}_{=\,0} = \frac{\sum (x_i - \bar{x})Y_i}{\sum (x_i - \bar{x})^2}$$

Written out:

$$B_2 = \frac{x_1 - \bar{x}}{\sum (x_i - \bar{x})^2}Y_1 + \frac{x_2 - \bar{x}}{\sum (x_i - \bar{x})^2}Y_2 + \cdots + \frac{x_n - \bar{x}}{\sum (x_i - \bar{x})^2}Y_n$$

The coefficients are constants. $B_1$ is also a linear combination of the $Y_i$'s.

---
### Consequences

- A linear combination of Normal variables is Normal, so $B_1$ and $B_2$ are both Normal.
- They are **unbiased**: $E[B_1] = \beta_1$ and $E[B_2] = \beta_2$.
- The variances depend on $\sigma^2$ (Theorem 10.3.3).

---
### Variance of $B_2$

The $Y_i$ are independent with $\text{Var}(Y_i) = \sigma^2$, so

$$\text{Var}[B_2] = \sum \frac{(x_i - \bar{x})^2}{\left\{\sum (x_i - \bar{x})^2\right\}^2}\,\sigma^2 = \frac{\sum (x_i - \bar{x})^2}{\left\{\sum (x_i - \bar{x})^2\right\}^2}\,\sigma^2 = \frac{\sigma^2}{\sum (x_i - \bar{x})^2}$$

---
### Distribution of $B_2$

$$\boxed{B_2 \sim N\left(\beta_2,\ \frac{\sigma^2}{\sum (x_i - \bar{x})^2}\right)}$$

---
## Confidence Interval and t-test for $\beta_2$
### Why we need $S^2$

The result $B_2 \sim N\left(\beta_2, \frac{\sigma^2}{\sum (x_i - \bar{x})^2}\right)$ involves the unknown $\sigma^2$, so we estimate it.

| Quantity                | Iid Normal case                                      | Regression                                                                |
| ----------------------- | ---------------------------------------------------- | ------------------------------------------------------------------------- |
| Estimator of $\sigma^2$ | $S^2 = \dfrac{\sum (Y_i - \bar{Y})^2}{n-1}$          | $S^2 = \dfrac{\sum (Y_i - B_1 - B_2 x_i)^2}{n-2}$                         |
| Degrees of freedom lost | 1 (since $\mu$ is replaced by $\bar{Y}$)             | 2 (since $\beta_1, \beta_2$ are estimated)                                |
| Chi-square result       | $\dfrac{(n-1)S^2}{\sigma^2} \sim \chi^2_{(n-1)}$     | $\dfrac{(n-2)S^2}{\sigma^2} \sim \chi^2_{(n-2)}$                          |
| Resulting $t$           | $\dfrac{\bar{X} - \mu}{\sqrt{S^2/n}} \sim t_{(n-1)}$ | $\dfrac{B_2 - \beta_2}{\sqrt{S^2/\sum (x_i - \bar{x})^2}} \sim t_{(n-2)}$ |

$S^2$ is an unbiased estimator of $\sigma^2$.

---
### Why $t$

Standardizing with the true $\sigma^2$ gives a $N(0,1)$. Replacing $\sigma^2$ with $S^2$ (a scaled $\chi^2_{(n-2)}$) gives, by the definition of the $t$-distribution:

$$\frac{B_2 - \beta_2}{SE(B_2)} \sim t_{(n-2)}, \qquad SE(B_2) = \sqrt{\frac{S^2}{\sum (x_i - \bar{x})^2}}$$

---
### $\gamma$-level confidence interval for $\beta_2$

$$\boxed{B_2 \pm t_{\frac{1+\gamma}{2},\,(df = n-2)} \cdot SE(B_2)}$$

---
### Testing $H_0: \beta_2 = 0$

$\beta_2 = 0$ means there is no (linear) relationship between $X$ and $Y$. There are two equivalent ways to test it:

1. **Confidence interval:** check whether $0$ is inside the interval.
2. **Test statistic:**

$$T = \frac{B_2 - 0}{SE(B_2)} \sim t_{(n-2)} \quad \text{under } H_0$$

---
### Example ($n = 10$, so $df = 8$)

Given $b_2 = 2.06$, $SE(B_2) = 0.1023$ and $t_{0.975,(8)} = 2.306$:

$$\text{95\% CI: } 2.06 \pm 2.306(0.1023) = (1.824,\ 2.296)$$

$0$ is not inside the interval, so there is evidence of a relationship between $X$ and $Y$.

$$\text{Test statistic: } t = \frac{2.06 - 0}{0.1023} \approx 20.1$$

---
## Coefficient of Determination ($R^2$)
### Sum of squares decomposition

$$\text{TSS} = \sum (y_i - \bar{y})^2 \qquad \text{(total variation in } Y\text{)}$$

TSS splits into two parts:

- **Regression SS (RSS):** $b_2^2 \sum (x_i - \bar{x})^2$, the variation explained by the line.
- **Error SS (ESS):** $\sum (y_i - b_1 - b_2 x_i)^2$, the variation left unexplained.

$$\boxed{\text{TSS} = \text{RSS} + \text{ESS}}$$

**Why (geometric view):** in the $n$-dimensional picture, the vector $Y - \bar{Y}$ is the hypotenuse of a right triangle. Its legs are the fitted part $b_2(X - \bar{X})$ and the error vector. Pythagoras gives $c^2 = a^2 + b^2$, where $c^2 = \text{TSS}$, $a^2 = \text{RSS}$ and $b^2 = \text{ESS}$.

---
### Definition

$$\boxed{R^2 = \frac{\text{RSS}}{\text{TSS}}} \in [0, 1]$$

$R^2$ is the proportion of the variation in $Y$ explained by the model.

- $R^2 = 0$: $X$ is not related to $Y$ at all, so this is a bad model.
- $R^2 = 1$: the model explains all the variation, so it is a perfect fit.

---
### Link to correlation

For **simple linear regression only** (one $X$ variable):

$$R^2 = r^2 \implies |r| = \sqrt{R^2}$$

This does not hold with more than one $X$.

---
### Example 

$$R^2 = \frac{428.527}{437.009} = 0.9806$$

So about $98.05\%$ of the variation in $Y$ is explained by the model (by the variation in $X$).

$$r = \sqrt{0.9806} = 0.9902$$

There is a strong positive relationship between $X$ and $Y$.

---
#### Why is $r$ positive? 

Taking $\sqrt{R^2}$ only gives the size of $r$. The sign of $r$ is the sign of the slope, since

$$r = b_2\sqrt{\frac{\sum (x_i - \bar{x})^2}{\sum (y_i - \bar{y})^2}}$$

Here $b_2 = 2.059 > 0$, so $r$ is positive. If $b_2$ were negative, $r = -\sqrt{R^2}$.

---