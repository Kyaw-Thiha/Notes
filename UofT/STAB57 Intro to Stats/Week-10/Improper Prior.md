# Improper Prior
An [[Improper Prior|improper prior]] is a function used as a prior that is **not** a valid pdf:

$$\int_\Omega \pi(\theta)\, d\theta \neq 1$$

---
## Example
$\text{Beta}(0,0)$ is sometimes used as a prior, even though it is not a valid pdf. Plugging $\alpha = \beta = 0$ into the Beta kernel gives

$$\pi(\theta) \propto \theta^{-1}(1-\theta)^{-1}$$

and its integral over $[0,1]$ diverges, so it cannot be normalized to 1.

---
### Note
An improper prior can still give a valid posterior. With Bernoulli data and a $\text{Beta}(0,0)$ prior, the usual update rule gives

$$\theta \mid s \sim \text{Beta}\left(\textstyle\sum x_i,\ n - \sum x_i\right)$$

This is a proper distribution as long as $0 < \sum x_i < n$, meaning at least one success and at least one failure.

---