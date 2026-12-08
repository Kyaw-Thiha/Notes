# STAB57 Exam Notes
## F-Test
Use F-Test to check if the variances are equal or not. 
$$
F_{obs} = \frac{S^{2}_{x}}{S^{2}_{y}}
$$

---
## T-Test (2 Groups)
We use T-Test to compare the two means when the population std are unknown.

### Equal Population Variance
If we know that the population variance are equal (ie thru F-Test), then we can use 
$$
t = \frac{\bar{x} - \bar{y}}{S_{p} \sqrt{ \frac{1}{n} + \frac{1}{m} }}
\qquad \text{, where } 
S^{2}_{p} = \frac{(n-1)S^{2}_{x} + (m-1) S^{2}_{y}}{n + m - 2} \text{ is pooled variance}
$$
> **Note**: Make sure to convert ot $S^{2}_{p}$ to $S_{p}$ before substituting.
> Also, be careful that $n-1 \neq n$.

### Unequal Population Variance
If we know that the population variances are not equal, we use Welch t-test
$$
t = \frac{(\bar{x} - \bar{y})}{\sqrt{ \frac{s^{2}_{x}}{n} + \frac{s^{2}_{y}}{m} }}
$$

### When its not testing $\mu_{x} = \mu_{y}$
When its testing sth like $H_{0}: \mu_{x} - \mu_{y} = 2$ , we need to use the more generalized form
$$
t = \frac{(\bar{x} - \bar{y}) - (\mu_{x} - \mu_{y})}{\sqrt{ \frac{s^{2}_{x}}{n} + \frac{s^{2}_{y}}{m} }}
$$



---
## T-Test (1 Group)
We can use t-test to compare the mean of a population against a hypothesis.
$$
t = \frac{\bar{x} - \mu_{0}}{s/\sqrt{ n }}
$$

Note that $S^{2} = \frac{1}{n-1} \sum (x_{i} - \bar{x})^{2}$.

---
## Z-Test
We use z-test when we know the population variance $\sigma^{2}$.
$$
\frac{\bar{X} - \mu}{\sigma/\sqrt{ n }} \sim N(0,1)
$$

---
## Power of a Test
First, we have two types of error
- **Type I error:** rejecting $H_0$ when it's true. 
- **Type II error:** failing to reject $H_0$ when it's false.

**Power** of a test can then be defined as 
$$
\text{Power} = P(\text{reject } H_0 \mid H_a \text{ is true})
$$

### Power of Z-Test
Use $\frac{\bar{X} - \mu}{\sigma/\sqrt{ n }}$ to get the rejection region
$$
\frac{\bar{X} - \mu}{\sigma/\sqrt{ n }} > z_{\alpha}
\iff \bar{X} > z_{\alpha} (\sigma/\sqrt{ n }) + \mu
\iff  \bar{X} > \mu_{0}
$$
Now we use this to compare against the hypothesis $\mu_{0}$
$$
\begin{align}
\text{Power}
&= P(\bar{X} > \mu_{0} \mid \mu = \mu_{\alpha}) \\[6pt]
&= P\left( Z > \frac{\mu_{0} - \mu_{\alpha}}{\sigma/\sqrt{ n }} \right) \\[6pt]
&= 1 - \Phi\left( \frac{\mu_{0} - \mu_{\alpha}}{\sigma/\sqrt{ n }} \right)
\end{align}
$$

For the sign, 
- if $\mu_{0} < \mu_{\alpha}$ $\implies$ $P(z > \dots)$ $\implies$ $(1 - \Phi)$
- if $\mu_{0} > \mu_{\alpha}$ $\implies$ $P(z < \dots)$ $\implies$ $\Phi$

---
## Goodness of Fit Test (Testing if Data from Uniform with known $\theta$)
> Can be used to test whether data is from $\text{Uniform}[0, \theta]$ or not (where $\theta$ is **known**).
$$
X^2 = \sum_{i=1}^{k} \frac{(O_i - E_i)^2}{E_i}
$$
where 
- $O_i$ is the observed count in cell $i$
- $E_i = np_i$ is the count if $H_0$ were true

---
### Degrees of Freedom
For degrees of freedom, we can get it as
$$
\text{degrees of freedom} = k - 1 - \text{no. of parameters unknown}
$$
where
- $k$ is the no. of categories
- $d = \text{no. of parameters unknown}$

---
### Reject Region
Reject if $X^{2} > \chi^{2}_{1 - \alpha, \ df=df}$

---
## Testing if Data from Uniform with Unknown $\theta$
$$H_0: \text{data come from Uniform}[0,\theta] \text{ for some } \theta > 0 \qquad H_a: \text{they do not}$$

### Select $\hat{\theta}$
The likelihood for uniform is 
$$L(\theta) = \prod_{i=1}^n \frac{1}{\theta} = \theta^{-n} \quad \text{if } \theta \ge x_{(n)}, \text{ otherwise } 0$$
and since $\theta^{-n}$ is a decreasing function, its MLE is
$$
\hat\theta = \max_i x_i 
$$

### Rebuild Cells + Compute Statistics
Based on $\hat{\theta}$, divide the cells with $\frac{\hat{\theta}}{k}$ difference each. 
Then, compute the goodness of fit test like before. 

---
## Getting posterior 
Remove any terms in prior that doesn't have the parameter of likelihood function.
$$
\begin{align}
\text{Posterior}  
&\propto \text{likelihood} \times \text{prior} \\[6pt]
&\propto \prod^{n}_{i=1} f(n) \times \text{prior}
\end{align}
$$
Collect like terms. Then, compare what you get against the kernel (prior distribution).

---
### Finding Non-Informative Prior
#### Flat Prior
Use a flat prior such that $\pi(\lambda) \propto 1$. So, we get
$$
\begin{align}
\text{Beta}(\alpha, \beta) \propto p^{\alpha-1}(1-p)^{\beta-1}
&\qquad \alpha = 1, \ \beta=1 \\[6pt]
\text{Gamma}(\alpha, \beta) \propto \lambda^{\alpha-1}e^{-\beta\lambda}
&\qquad \alpha=1, \ \beta=0
\end{align}
$$

#### Apply to Posterior Function
Substitute $\alpha$ and $\beta$ into the posterior function as needed. 
Then, we can use that result to find the posterior mode.

---
### Finding Posterior Mode
Put the log on it. (since log is decreasing function).
Then, find its maximum by differentiating it to zero. 
Check with second derivative.

---
## Likelihood Ratio Test
Used to test if two groups have the same mean
$$
H_{0}: \theta_{x} = \theta_{y} 
\qquad \qquad 
H_{\alpha}: \theta_{x} \neq \theta_{y}
$$

- Unrestricted model ($\Omega$): $\theta_x$ and $\theta_y$ can be anything.
- Restricted model ($\Omega_0$): $\theta_x = \theta_y = \theta$

Then, we compare 
$$
\Lambda = \frac{\max_{\Omega_0} L}{\max_{\Omega} L} \le 1
$$
which can be made easier as $-2\ln\Lambda$. If its a large value, then $H_{0}$ is bad. 

---
### Steps
First, find the joint likelihood
$$
\begin{align}
L(\theta_{x}, \theta_{y}) &= \prod^{n}_{i=1} L(\theta_{x}) \cdot L(\theta_{y})
\\[6pt]
\ell(\theta_{x}, \theta_{y}) &= \log(L(\theta_{x}, L(\theta_{y})))
\end{align}
$$

---
#### Unrestricted Model
Since $x$ and $y$ parts dont interact, maximize them separately using first order derivative.
Then, plug it back in to get $\ell(\hat{\theta})$.

---
#### Restricted Model
Set $\theta_x = \theta_y = \theta$ and update the $\ell(\theta)$.
Then, maximize it using first-order derivative.
Then, plug it back in to get $\ell(\hat{\theta})$.

---
#### Form Statistics
Since $\ln\Lambda = \ell(\hat\theta_0) - \ell(\hat\theta)$:

$$-2\ln\Lambda = 2\left[\ell(\hat\theta) - \ell(\hat\theta_0)\right]$$

---
## Pivotal Quantity
The pivot quantity
- involves the data ($\sum X_i$) and the parameter ($\theta$).
- its distribution does not depends on $\theta$.

### Build Confidence Interval
We can use pivotal quantity as
$$
P\left(\chi^2_{1-\frac{\alpha}{2}, \ df} \le \frac{2\sum X_i}{\theta}\le 
\chi^2_{1 + \frac{\alpha}{2}, \ df}\right) = 1 - \alpha
$$

Then, reorder so that there is only $\theta$ in the middle.
Then, we can form the confidence interval.

---
## Sufficient Statistics
A statistic $T(X)$ is sufficient for $\theta$ if it captures all the information the data has about $\theta$.

### Factorization Theorem
Rewrite the joint density as
$$
f(x_1,\dots,x_n\mid\theta) = g\big(T(x),\theta\big)\cdot h(x)
$$
where
- $g$ depends on the data only through $T$, and may depend on $\theta$,
- $h$ depends on the data but not on $\theta$,

Then, $T$ is sufficient.

### Score
The **score** is the derivative of the log-likelihood:

$$S(\theta)=\frac{d}{d\theta}\ell(\theta)$$

### Cramer-Rao Lower Bound (CRLB)
The CRLB is a floor on how precise an unbiased estimator of $\theta$ can be.
$$
\text{Var}(\hat\theta)\ \ge\ \frac{1}{nI(\theta_0)}
$$
- Compute second derivative $\ell''(\theta )$.
- $\text{Fisher Information} = nI(\theta_{0}) = -E[\ell''(\theta_{0})]$ 
- Invert to get CRLB.

---
## Wald Test
For large samples, MLE is approximately normal
$$
\hat\theta\ \approx\ N\!\left(\theta,\ \frac{1}{nI(\theta)}\right)
$$
Then, the wald test is
$$
W=\frac{\hat\theta-\theta_0}{\text{SE}(\hat\theta)}\ \approx\ N(0,1)
$$

### Constructing the Test
- Find log-likelihood $\ell(\theta)$
- Find MLE $\hat{\theta}$ using $\ell'(\theta) = 0$
- Find $\ell''(\hat{\theta})$ using $\ell''(\theta)$
- Compute standard error $SE(\hat{\theta}) = \sqrt{ \frac{1}{-l''(\hat{\theta})} }$
- $\text{Reject }H_0\text{ if }|W|>z_{1-\alpha/2}$

---
