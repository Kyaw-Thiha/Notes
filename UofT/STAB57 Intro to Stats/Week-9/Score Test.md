# Score Test
The [[Score Test|score test]] uses the fact that, at the true parameter value, the score function $S(\theta_0)$ has mean $0$ and variance $nI(\theta_0)$. By the CLT:

$$\frac{S(\theta_0) - 0}{\sqrt{nI(\theta_0)}} \overset{D}{\to} N(0,1)$$


In the denominator, we calculate the [[Fisher Information|Fisher Information]] under the null hypothesis, so we evaluate it at $\theta = \theta_0$. This means the score test does not need the MLE $\hat{\theta}$, unlike the [[Wald Test|Wald Test]].

---
## Examples
### Bernoulli Example
Suppose we observe an iid Bernoulli sample:

$$X_1, X_2, \dots, X_n \overset{iid}{\sim} \text{Bern}(\theta)$$

---
#### Log-likelihood
The log-likelihood is defined as
$$\ell(\theta) = \sum X_i \log\theta + \left(n - \sum X_i\right)\log(1-\theta)$$

---
#### Score function
The score function is
$$\ell'(\theta) = S(\theta) = \frac{\sum X_i}{\theta} - \frac{n - \sum X_i}{1-\theta}$$

Evaluate the score at the null value $\theta_0$, using $\sum X_i = n\bar{X}$:

$$S(\theta_0) = \frac{\sum X_i}{\theta_0} - \frac{n - \sum X_i}{1-\theta_0} = \frac{n(\bar{X} - \theta_0)}{\theta_0(1-\theta_0)}$$

---
#### Second derivative

$$\ell''(\theta) = -\frac{\sum X_i}{\theta^2} - \frac{n - \sum X_i}{(1-\theta)^2}$$

---
#### Fisher information under the null

Take the expectation, then evaluate at $\theta = \theta_0$. Since $\mathbb{E}[\sum X_i] = n\theta_0$ under $H_0$:

$$nI(\theta_0) = -\mathbb{E}\left[\ell''(\theta)\right]\Big|_{\theta=\theta_0} = \frac{n}{\theta_0} + \frac{n}{1-\theta_0} = \frac{n}{\theta_0(1-\theta_0)}$$

---
#### Score test statistic

Plugging into $\dfrac{S(\theta_0)}{\sqrt{nI(\theta_0)}}$, the $n$ and $\theta_0(1-\theta_0)$ terms simplify to

$$\frac{\bar{X} - \theta_0}{\sqrt{\dfrac{\theta_0(1-\theta_0)}{n}}} \overset{D}{\to} N(0,1)$$

---
### Poisson Example
Suppose we observe an iid Poisson sample and want to test a hypothesis about the rate $\lambda$:

$$X_1, \dots, X_n \overset{iid}{\sim} \text{Pois}(\lambda), \qquad H_0: \lambda = \lambda_0 \ \text{ vs. } \ H_a: \lambda \neq \lambda_0$$

---
#### Likelihood and log-likelihood

$$L(\lambda) = \frac{e^{-n\lambda}\, \lambda^{\sum X_i}}{\prod X_i!}$$ $$\ell(\lambda) = -n\lambda + \sum X_i \log\lambda + \text{const.}$$

---
#### Score function

The first derivative is the score $S(\lambda)$. Setting it to zero gives the MLE, though the score test doesn't need it:

$$\ell'(\lambda) = S(\lambda) = -n + \frac{\sum X_i}{\lambda} = 0 \implies \hat{\lambda} = \bar{X}$$

---
#### Second derivative

$$\ell''(\lambda) = -\frac{\sum X_i}{\lambda^2}$$

---
#### Fisher information under the null

Take the expectation, then evaluate at $\lambda = \lambda_0$. Since $\mathbb{E}[X_i] = \lambda$:

$$  
nI(\lambda_0) = -\mathbb{E}\left[-\frac{\sum X_i}{\lambda^2}\right]\Bigg|_{\lambda=\lambda_0}  
= \frac{\sum \mathbb{E}[X_i]}{\lambda^2}\Bigg|_{\lambda=\lambda_0}  
= \frac{n\lambda}{\lambda^2}\Bigg|_{\lambda=\lambda_0}  
= \frac{n}{\lambda_0}  
$$

---
#### Score test statistic

Evaluate the score at $\lambda_0$ and divide by $\sqrt{nI(\lambda_0)}$:

$$  
\frac{S(\lambda_0) - 0}{\sqrt{nI(\lambda_0)}}  
= \frac{-n + \dfrac{\sum X_i}{\lambda_0}}{\sqrt{\dfrac{n}{\lambda_0}}}  
= \frac{\bar{X} - \lambda_0}{\sqrt{\dfrac{\lambda_0}{n}}}  
\overset{D}{\to} N(0,1)  
$$

---
#### Chi-square form

Squaring gives the chi-square version, which is convenient for a two-sided test:

$$\frac{\{S(\lambda_0)\}^2}{nI(\lambda_0)} \overset{D}{\to} \chi^2_{(1)}$$

---
