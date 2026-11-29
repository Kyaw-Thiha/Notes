# Conjugate Prior
A [[Conjugate Prior|conjugate prior]] is a prior that gives a posterior from the same family as the prior. 
Only the parameters change.

---
## Examples

|Data|Prior|Posterior|
|---|---|---|
|$\text{Bern}(\theta)$|$\theta \sim \text{Beta}(\alpha, \beta)$|$\text{Beta}\left(\sum x_i + \alpha,\ n - \sum x_i + \beta\right)$|
|$N(\mu, \sigma^2)$|$\mu \sim N(\mu_0, \tau_0^2)$|$N(\mu^*, \sigma^{*2})$|
|$\text{Pois}(\lambda)$|$\lambda \sim \text{Gamma}(\alpha, \beta)$|$\text{Gamma}\left(\alpha + \sum x_i,\ n + \beta\right)$|

In each row the prior and posterior are the same distribution, so the prior is conjugate for that data model. The first two rows are the earlier examples, and the third is worked out below.

---
### Example: Poisson data with Gamma prior

$$X_1, \dots, X_n \overset{iid}{\sim} \text{Pois}(\lambda), \qquad \lambda \sim \text{Gamma}(\alpha, \beta)$$

**Prior:**

$$\pi(\lambda) = \frac{\beta^\alpha}{\Gamma(\alpha)}\lambda^{\alpha-1}e^{-\beta\lambda}$$

**Likelihood:**

$$L(\lambda) = \frac{e^{-n\lambda}\lambda^{\sum x_i}}{\prod x_i!}$$

**Posterior:** drop everything without $\lambda$:

$$  
\begin{align}  
\pi(\lambda \mid x_1, \dots, x_n) &\propto L(\lambda)\,\pi(\lambda) \\[6pt]  
&\propto e^{-n\lambda}\lambda^{\sum x_i}\cdot\lambda^{\alpha-1}e^{-\beta\lambda} \\[6pt]  
&\propto \lambda^{\alpha + \sum x_i - 1}\, e^{-(n+\beta)\lambda}  
\end{align}  
$$

This is the kernel of a Gamma pdf, therefore

$$\boxed{\lambda \mid x_1, \dots, x_n \sim \text{Gamma}\left(\alpha + \sum x_i,\ n + \beta\right)}$$

The prior and posterior are both Gamma, so this is a conjugate prior.

---