# Credible Interval
A [[Credible Interval (Region)|credible interval]] is the Bayesian equivalent of a confidence interval.

![image|350](https://notes-media.kthiha.com/Credible-Interval-(Region)/ab26976a5d6a2b7ece72a142bebc0301.png)

For a confidence interval we wanted

$$P\left[\,l(\,) < \theta < u(\,)\,\right] = \gamma$$

The posterior is already a distribution of $\theta$, so we find two quantiles that cover $100\gamma\%$ of it:

$$P\left[\,l(s) < \theta < u(s) \mid s\,\right] = \int_{l(s)}^{u(s)} \pi(\theta \mid s)\, d\theta = \gamma$$

**Equal-tailed choice:** put the same probability in each tail. For $\gamma = 0.95$, use the 2.5th and 97.5th percentiles of the posterior.

---
## Highest Posterior Density (HPD)
Many different $\gamma$-level credible intervals exist, just as with confidence intervals. 

![image|400](https://notes-media.kthiha.com/Highest-Posterior-Density-(HPD)/e35389e4034ccaa14de7e76de504f957.png)

It makes the most sense to include the $\theta$ values with the [[Highest Posterior Density (HPD)|highest posterior density]].
$$
\text{HPD interval} = \text{the narrowest of all } \gamma\text{-level credible intervals}
$$

Formally, the [[Highest Posterior Density (HPD)|HPD Interval]] is $\{\theta : \pi(\theta \mid s) \ge k\}$, where $k$ is chosen so that this set has posterior probability $\gamma$.

---
## Example: Credible Interval for a Normal Mean 

$X_1, \dots, X_n \sim N(\mu, \sigma_0^2)$ with $\sigma_0^2$ known, and prior $\mu \sim N(\mu_0, \tau_0^2)$. 

![image|400](https://notes-media.kthiha.com/Credible-Interval-(Region)/a6afc50540b87a95d8ecb1aa734eab5b.png)

---
### Posterior
We have the posterior of 
$$\mu \mid s \sim N\left(\mu^*,\ \sigma^{*2}\right)$$

**Posterior mean:**

$$\mu^* = \left(\frac{1}{\tau_0^2} + \frac{n}{\sigma_0^2}\right)^{-1}\left(\frac{1}{\tau_0^2}\mu_0 + \frac{n}{\sigma_0^2}\bar{x}\right)$$

**Posterior variance:**

$$\sigma^{*2} = \left(\frac{1}{\tau_0^2} + \frac{n}{\sigma_0^2}\right)^{-1}$$

---
### $\gamma$-level credible interval

The posterior is Normal, so use $\mu^*$ and $\sigma^*$ directly:

$$\boxed{\mu^* \pm z_{\frac{1+\gamma}{2}} \cdot \sigma^*}$$

Written out in full:

$$\left(\frac{1}{\tau_0^2} + \frac{n}{\sigma_0^2}\right)^{-1}\left(\frac{1}{\tau_0^2}\mu_0 + \frac{n}{\sigma_0^2}\bar{x}\right) \ \pm\ z_{\frac{1+\gamma}{2}}\sqrt{\left(\frac{1}{\tau_0^2} + \frac{n}{\sigma_0^2}\right)^{-1}}$$

The first part is $\mu^*$ and the square root is $\sigma^*$.

---