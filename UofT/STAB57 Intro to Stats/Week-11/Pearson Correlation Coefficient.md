# Pearson Correlation Coefficient
[[Pearson Correlation Coefficient|Pearson correlation coefficient]] $r$ measures the **linear** relationship between two variables. 
It is unit-free and ranges from $-1$ to $1$.
- $r = 1$: perfect positive correlation.
- $r = -1$: perfect negative correlation.
- $r = 0$: zero correlation.

---
## Formula
We can define the formula as
$$r = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \sum (y_i - \bar{y})^2}}$$

---
## Strength of the relationship

|$\lvert r \rvert$|Strength|
|---|---|
|$0.8 - 1$|Strong|
|$0.5 - 0.8$|Moderate|
|$0.2 - 0.5$|Weak|

---
### Geometric definition 

$$r = \cos(\theta)$$

Here $\theta$ is the angle between the $n$-dimensional vectors $X - \bar{X}$ and $Y - \bar{Y}$.

| $r$  | $\theta$    | Meaning                |
| ---- | ----------- | ---------------------- |
| $1$  | $0^\circ$   | Perfectly positive     |
| $0$  | $90^\circ$  | No linear relationship |
| $-1$ | $180^\circ$ | Perfectly negative     |

---
## Limitation 
Pearson $r$ only detects **linear** relationships. A clear non-linear pattern, such as a wave, can have $r \approx 0$, because the best-fit line is flat.

![image|400](https://notes-media.kthiha.com/Pearson-Correlation-Coefficient/d648de1e0e8a0d0da32f909317bbe3f6.png)

**Spearman correlation** can be used as the alternative. It measures monotonic relationships, where $y$ consistently rises or falls with $x$ even if the shape is not a straight line.

---