# Wald Test
[[Wald Test|Wald Test]] is a [[Test Statistics|test statistics]] that use the [[Fisher Information|observed-fisher information]] to estimate $SE[\hat{\theta}]$.

$$
\frac{\hat{\theta} - \theta_{0}}{\text{SE}[\hat{\theta}]} \overset{D}{\to}
N(0,1)
$$
where we have
$$
SE[\hat{\theta}] = \sqrt{ \frac{1}{\text{Observed Fisher Info}} }
$$

where $\text{Observed Fisher Info} =  -\frac{\partial}{\partial \theta^{2}} \log f(X_{1}, X_{2}, \dots, X_{n} \mid \theta \mid_{\theta=\hat{\theta}})$. 

---
## Idea
### Asymptotic Distribution of the MLE
For large $n$, the [[Maximum Likelihood Estimation(MLE)|MLE]] is approximately normal around $\theta_0$:

$$\hat{\theta} \overset{D}{\to} N\!\left(\theta_0,\ \frac{1}{nI(\theta_0)}\right)$$

so the true standard deviation of the estimator is

$$\text{true SD}(\hat{\theta}) = \sqrt{\frac{1}{nI(\theta_0)}}$$

---
### True Fisher Information
The quantity $nI(\theta_0)$ is the [[Fisher Information|true Fisher Information]], defined as the expected negative second derivative of the log-likelihood $\ell(\theta)$

$$nI(\theta_0) = \text{True Fisher Info} = -\mathbb{E}\left[\ell''(\theta)\right]\Big|_{\theta=\theta_0}$$

---
### Wald's Proposal
We don't know $\theta_0$, so we can't compute this expectation. Wald proposed plugging in the MLE $\hat{\theta}$ and dropping the expectation. This gives

$$\text{Observed Fisher Info} = -\left[\ell''(\theta)\right]\Big|_{\theta=\hat{\theta}}$$

---
### Wald Test
The Wald test statistic uses the observed Fisher information to estimate $\text{SE}[\hat{\theta}]$:

$$\frac{\hat{\theta} - \theta_0}{\text{SE}[\hat{\theta}]} \overset{D}{\to} N(0,1)$$

where we have
$$\text{SE}[\hat{\theta}] = \sqrt{\frac{1}{\text{Observed Fisher Info}}}$$

Substituting the observed Fisher information, we get

$$  
\frac{\hat{\theta} - \theta_0}{\sqrt{\dfrac{1}{\text{obs. Fisher info}}}}  
= \frac{\hat{\theta} - \theta_0}{\sqrt{\dfrac{1}{-\ell''(\hat{\theta})}}}  
\overset{D}{\to} N(0,1)  
$$

---
## Examples
### Bernoulli Example
Suppose we observe an iid Bernoulli sample:

$$X_1, X_2, \dots, X_n \overset{iid}{\sim} \text{Bern}(\theta)$$


#### Log-likelihood

The log-likelihood is

$$\ell(\theta) = \sum X_i \log\theta + \left(n - \sum X_i\right)\log(1-\theta)$$

#### Score function and MLE

Differentiating once gives the score function $S(\theta)$:

$$\ell'(\theta) = S(\theta) = \frac{\sum X_i}{\theta} - \frac{n - \sum X_i}{1-\theta}$$

Setting $S(\theta) = 0$ and solving gives the MLE:

$$\implies \hat{\theta} = \bar{X}$$

#### Second derivative

Differentiating again gives

$$\ell''(\theta) = -\frac{\sum X_i}{\theta^2} - \frac{n - \sum X_i}{(1-\theta)^2}$$

---
#### Observed Fisher information

Evaluate $-\ell''(\theta)$ at $\theta = \bar{X}$. Since $\sum X_i = n\bar{X}$, this gives

$$  
\text{Obs. Fisher Info} = -\ell''(\theta)\Big|_{\theta=\bar{X}}  
= \frac{n}{\bar{X}} + \frac{n}{1-\bar{X}}  
= \frac{n}{\bar{X}(1-\bar{X})}  
$$

---
#### Wald test statistic

Then $\text{SE}[\hat{\theta}] = \sqrt{\dfrac{1}{\text{Obs. Fisher Info}}} = \sqrt{\dfrac{\bar{X}(1-\bar{X})}{n}}$, so the Wald test statistic is

$$\frac{\bar{X} - \theta_0}{\sqrt{\dfrac{\bar{X}(1-\bar{X})}{n}}} \overset{D}{\to} N(0,1)$$

---
### Poisson Distribution
Suppose we observe an iid Poisson sample and want to test a hypothesis about the rate $\lambda$:

$$X_1, \dots, X_n \overset{iid}{\sim} \text{Pois}(\lambda), \qquad H_0: \lambda = \lambda_0 \ \text{ vs. } \ H_a: \lambda \neq \lambda_0$$

---
#### Likelihood and log-likelihood
The likelihood is

$$L(\lambda) = \frac{e^{-n\lambda}\, \lambda^{\sum X_i}}{\prod X_i!}$$

Taking logs, the factorial term doesn't depend on $\lambda$, so it goes into the constant:

$$\ell(\lambda) = -n\lambda + \sum X_i \log\lambda + \text{const.}$$

---
#### Score function and MLE

Differentiating once and setting it to zero gives the MLE:

$$\ell'(\lambda) = -n + \frac{\sum X_i}{\lambda} = 0 \implies \hat{\lambda} = \bar{X}$$

---
#### Second derivative

Differentiating again gives

$$\ell''(\lambda) = -\frac{\sum X_i}{\lambda^2}$$

---
#### Observed Fisher information

Evaluate $-\ell''(\lambda)$ at $\lambda = \hat{\lambda} = \bar{X}$. Since $\sum X_i = n\bar{X}$, this gives

$$  
\text{Obs. Fisher Info} = -\ell''(\lambda)\Big|_{\lambda=\hat{\lambda}}  
= \frac{\sum X_i}{\bar{X}^2}  
= \frac{n\bar{X}}{\bar{X}^2}  
= \frac{n}{\bar{X}}  
$$

---
#### Wald test statistic
Plugging the observed Fisher information into the Wald statistic, with $\text{SE}[\hat{\lambda}] = \sqrt{\dfrac{1}{\text{Obs. Fisher Info}}} = \sqrt{\dfrac{\bar{X}}{n}}$, gives

$$  
\frac{\hat{\lambda} - \lambda_0}{\sqrt{\dfrac{1}{\text{Obs. Fisher Info}}}}  
= \frac{\bar{X} - \lambda_0}{\sqrt{\dfrac{\bar{X}}{n}}}  
\overset{D}{\to} N(0,1)  
$$

---
#### Chi-square form
Squaring a standard normal gives a $\chi^2_{(1)}$ random variable, so the squared version of the statistic is

$$\frac{(\bar{X} - \lambda_0)^2}{\dfrac{\bar{X}}{n}} \overset{D}{\to} \chi^2_{(1)}$$

This form is convenient for a two-sided test, since you compare it directly to a $\chi^2_{(1)}$ critical value.

---
