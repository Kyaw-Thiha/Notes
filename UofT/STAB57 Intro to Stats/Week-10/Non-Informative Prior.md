# Non-Informative Prior
We use [[Non-Informative Prior|non-informative prior]] when we knows nothing about the prior information of $\theta$.
$$
\begin{align}
\pi(\theta \mid x_1, \dots, x_n)  
&\propto f(x_1, \dots, x_n \mid \theta) \times \pi(\theta) \\[6pt]
&\propto f(x_1, \dots, x_n \mid \theta)  \\[6pt]
\end{align}
$$ 
---
## Examples
**Bernoulli:** $\theta \sim \text{Unif}[0,1]$ is non-informative, and $\text{Unif}[0,1] \equiv \text{Beta}(1,1)$.

**Location Normal:** use the prior $\mu \sim N(\mu_0, \tau_0^2)$ and let $\tau_0^2 \to \infty$. The prior becomes completely flat, so it adds no information. Then

$$\mu^* \to \bar{x}, \qquad \sigma^{*2} \to \frac{\sigma_0^2}{n}$$

so the posterior depends only on the data.

---
### Making the prior parameters "go away"

For a $\text{Beta}(\alpha, \beta)$ prior, the parameters vanish as $\alpha, \beta \to 0$, which is the improper $\text{Beta}(0,0)$ prior. To stay with a valid pdf, use very small values, for example

$$\alpha = 0.0001, \qquad \beta = 0.0001$$

The posterior mean $\dfrac{\sum x_i + \alpha}{n + \alpha + \beta}$ is then essentially $\dfrac{\sum x_i}{n} = \bar{x}$, so the prior has almost no influence.

---
## Retrieving the MLE from Bayesian Analysis
We know

$$\text{posterior} \propto \text{likelihood} \times \text{prior}$$

Under a non-informative prior, the prior is flat and adds no information, so it drops out:

$$\text{posterior} \propto \text{likelihood}$$

The posterior and the likelihood then have the same shape, so they peak at the same place. The peak of the posterior is the posterior mode, and the peak of the likelihood is the MLE:

$$\boxed{\text{posterior mode} \equiv \text{maximum likelihood estimate (MLE)}}$$

---
## Location Normal Example (Non-Informative Prior)
### General posterior
Recall from the [[Credible Interval (Region)#Example Credible Interval for a Normal Mean|example here]] that
$$  
\mu \mid s \sim N\left(\mu^*, \sigma^{*2}\right), \qquad  
\mu^* = \frac{\frac{\bar{x}}{\sigma_0^2/n} + \frac{\mu_0}{\tau_0^2}}{\frac{1}{\sigma_0^2/n} + \frac{1}{\tau_0^2}}, \qquad  
\sigma^{*2} = \frac{1}{\frac{1}{\sigma_0^2/n} + \frac{1}{\tau_0^2}}  
$$

with $\gamma$-level credible interval $\mu^* \pm z_{\frac{1+\gamma}{2}}\,\sigma^*$.

---
### Under a non-informative prior ($\tau_0^2 \to \infty$)

The terms with $\frac{1}{\tau_0^2}$ go to $0$, so

$$\mu^* \to \bar{x}, \qquad \sigma^{*2} \to \frac{\sigma_0^2}{n}$$

The $\gamma$-level credible interval becomes

$$\boxed{\bar{x} \pm z_{\frac{1+\gamma}{2}}\,\frac{\sigma_0}{\sqrt{n}}}$$

This is exactly the $\gamma$-level **confidence interval from Week 4**. 
Under a non-informative prior, the Bayesian answer matches the frequentist one.

---
