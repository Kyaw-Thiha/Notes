## Bayesian setting
In the [[Bayesian Inference|Bayesian setting]], the parameter $\theta$ is a random variable with its own distribution.

- **Prior** $\pi(\theta)$: our belief about $\theta$ before seeing data. 
- **Likelihood** $f(x_1, \dots, x_n \mid \theta)$: the data distribution for a given $\theta$.
- **Posterior** $\pi(\theta \mid x_1, \dots, x_n)$: our updated belief after seeing the data. 

---
## Posterior 
- **Prior:** $\pi(\theta)$. **Likelihood:** $L(s \mid \theta) = f(x_1, \dots, x_n \mid \theta)$.
- **Marginal of the data:** $m(s) = \int_\Omega L(s \mid \theta)\,\pi(\theta)\,d\theta$. It is free of $\theta$, so it is just a constant.
- **Posterior:**

$$\pi(\theta \mid s) = \frac{L(s \mid \theta)\,\pi(\theta)}{m(s)} \propto L(s \mid \theta)\,\pi(\theta)$$

- $m(s)$ is the normalizing constant that makes $\int_\Omega \pi(\theta \mid s)\,d\theta = 1$.
- **How to use it:** multiply likelihood by prior, then recognize the resulting distribution. 
  You never need to compute $m(s)$.

---
### Review: Conditional Density
For two random variables $Y$ and $Z$:

$$f(y, z) = f(y \mid z) f(z) = f(z \mid y) f(y)$$

Rearranging to get $f(y \mid z)$, then writing the marginal $f(z)$ by integrating out $y$:

$$f(y \mid z) = \frac{f(y, z)}{f(z)} = \frac{f(z \mid y)\, f(y)}{\int f(z \mid y)\, f(y)\, dy}$$

The denominator has no $y$ left in it, because $y$ is integrated out. 

---
### Deriving the posterior (Bayes' rule)

Apply the same steps with $\theta$ in the role of $y$ and the data in the role of $z$:

$$\pi(\theta \mid x_1, \dots, x_n) = \frac{f(x_1, \dots, x_n, \theta)}{f(x_1, \dots, x_n)} = \frac{f(x_1, \dots, x_n \mid \theta)\, \pi(\theta)}{\int_\theta f(x_1, \dots, x_n \mid \theta)\, \pi(\theta)\, d\theta}$$

The denominator has no $\theta$ left, so the entire denominator is a constant. Call it $c$:

$$c = \int_\theta f(x_1, \dots, x_n \mid \theta)\, \pi(\theta)\, d\theta$$

---
### The key result
Since $c$ doesn't depend on $\theta$, we can drop it and keep proportionality:

$$\boxed{\pi(\theta \mid x_1, \dots, x_n) \propto f(x_1, \dots, x_n \mid \theta) \times \pi(\theta)}$$ $$\text{Posterior} \propto \text{Likelihood} \times \text{Prior}$$

---
## Examples
### Beta Distribution (reference)
If $X \sim \text{Beta}(\alpha, \beta)$, its pdf is

$$f(x) = \frac{\Gamma(\alpha + \beta)}{\Gamma(\alpha)\Gamma(\beta)}\, x^{\alpha - 1}(1-x)^{\beta - 1}, \qquad 0 \le x \le 1$$

When $\alpha = \beta = 1$, this becomes $f(x) = 1$ for $0 \le x \le 1$, so

$$\text{Beta}(1,1) \equiv \text{Unif}[0,1]$$

---
### Example-1: Bernoulli Data with Beta Prior
Suppose we have a Bernoulli distribution with Beta Prior
$$X_1, \dots, X_n \sim \text{Bern}(\theta), \qquad \theta \sim \text{Beta}(\alpha, \beta)$$

Then, we have the prior of 

$$\pi(\theta) = \frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)}\,\theta^{\alpha-1}(1-\theta)^{\beta-1}$$

We have the likelihood of 

$$L(\theta) = \theta^{\sum x_i}(1-\theta)^{n - \sum x_i}$$

This gives us the following posterior
$$  
\begin{align}
\pi(\theta \mid x_1, \dots, x_n) &\propto L(\theta)\,\pi(\theta)  
\propto \theta^{\sum x_i}(1-\theta)^{n-\sum x_i}\cdot\theta^{\alpha-1}(1-\theta)^{\beta-1}  \\[6pt]

&\propto \theta^{\sum x_i + \alpha - 1}(1-\theta)^{n - \sum x_i + \beta - 1}
\end{align}
$$
This is the kernel of a Beta pdf, therefore

$$\boxed{\theta \mid x_1, \dots, x_n \sim \text{Beta}\left(\sum x_i + \alpha,\ n - \sum x_i + \beta\right)}$$

---
### Example-2: Bernoulli Data with Uniform Prior

Suppose we have a Bernoulli distribution with Uniform Prior  

$$X_1, \dots, X_n \sim \text{Bern}(\theta), \qquad \theta \sim \text{Unif}[0,1]$$

Then, we have the prior of

$$\pi(\theta) = 1 \cdot I(0 \le \theta \le 1)$$

Note that this is the same as $\text{Beta}(1,1)$.

We have the likelihood of

$$L(\theta) = \theta^{\sum x_i}(1-\theta)^{n - \sum x_i}$$

This gives us the following posterior  
$$  
\begin{align}  
\pi(\theta \mid x_1, \dots, x_n) &\propto L(\theta),\pi(\theta)  
\propto \theta^{\sum x_i}(1-\theta)^{n-\sum x_i}\cdot 1 \cdot I(0 \le \theta \le 1) \\[6pt]

&\propto \theta^{\sum x_i}(1-\theta)^{n - \sum x_i} \\[6pt]

&\propto \theta^{\sum x_i + 1 - 1}(1-\theta)^{n - \sum x_i + 1 - 1}  
\end{align}  
$$  
This is the kernel of a Beta pdf, therefore

$$\boxed{\theta \mid x_1, \dots, x_n \sim \text{Beta}\left(\sum x_i + 1,\ n - \sum x_i + 1\right)}$$

---
### Example-3: Normal Data with Normal Prior
Suppose we have a Normal distribution with known variance and a Normal Prior  

$$X_1, \dots, X_n \sim N(\mu, \sigma_0^2), \quad \sigma_0^2 \text{ known}, \qquad \mu \sim N(\mu_0, \tau_0^2)$$

Then, we have the prior of

$$\pi(\mu) = \frac{1}{\sqrt{2\pi\tau_0^2}}\exp\left[-\frac{1}{2\tau_0^2}(\mu - \mu_0)^2\right]$$

We have the likelihood of

$$L(\mu) = \left(\frac{1}{\sqrt{2\pi\sigma_0^2}}\right)^n \exp\left[-\frac{1}{2\sigma_0^2}\sum (x_i - \mu)^2\right]$$

This gives us the following posterior. Any term without $\mu$ is a constant, so we drop it:  

$$  
\begin{align}  
\pi(\mu \mid x_1, \dots, x_n) &\propto L(\mu)\,\pi(\mu) \\[6pt]  
&\propto \exp\left[-\frac{1}{2\sigma_0^2}\left(\sum x_i^2 - 2\mu\sum x_i + n\mu^2\right)\right]\exp\left[-\frac{1}{2\tau_0^2}\left(\mu^2 - 2\mu\mu_0 + \mu_0^2\right)\right] \\[6pt]  
&\propto \exp\left[-\frac{1}{2}\left\{\frac{n\mu^2}{\sigma_0^2} - \frac{2\mu\sum x_i}{\sigma_0^2} - \frac{2\mu\mu_0}{\tau_0^2} + \frac{\mu^2}{\tau_0^2}\right\}\right] \\[6pt]  
&\propto \exp\left[-\frac{1}{2}\left\{\mu^2\left(\frac{n}{\sigma_0^2} + \frac{1}{\tau_0^2}\right) - 2\mu\left(\frac{\sum x_i}{\sigma_0^2} + \frac{\mu_0}{\tau_0^2}\right)\right\}\right]  
\end{align}  
$$

Factor out the coefficient of $\mu^2$, using $\sum x_i = n\bar{x}$ and $\frac{n}{\sigma_0^2} = \frac{1}{\sigma_0^2/n}$:

$$\propto \exp\left[-\frac{1}{2}\left(\frac{1}{\sigma_0^2/n} + \frac{1}{\tau_0^2}\right)\left\{\mu^2 - 2\mu\,\underbrace{\frac{\frac{\bar{x}}{\sigma_0^2/n} + \frac{\mu_0}{\tau_0^2}}{\frac{1}{\sigma_0^2/n} + \frac{1}{\tau_0^2}}}_{\mu^*}\right\}\right]$$

Define

$$\sigma^{*2} = \left(\frac{1}{\sigma_0^2/n} + \frac{1}{\tau_0^2}\right)^{-1}$$

Then complete the square by adding and subtracting $\mu^{*2}$. The $-\mu^{*2}$ term has no $\mu$, so it is absorbed into the constant:

$$  
\begin{align}  
&\propto \exp\left[-\frac{1}{2\sigma^{*2}}\left\{\mu^2 - 2\mu\mu^* + \mu^{*2}\right\}\right] \\[6pt]  
&\propto \exp\left[-\frac{1}{2\sigma^{*2}}(\mu - \mu^*)^2\right]  
\end{align}  
$$

This is the kernel of a Normal pdf, therefore

$$\boxed{\mu \mid x_1, \dots, x_n \sim N\left(\mu^*, \sigma^{*2}\right)}$$

---
#### Posterior Mean
**Posterior mean** is a weighted average of $\bar{x}$ and $\mu_0$:
$$\mu^* = \underbrace{\frac{\frac{1}{\sigma_0^2/n}}{\frac{1}{\sigma_0^2/n} + \frac{1}{\tau_0^2}}}_{\text{weight on data}}\bar{x} + \underbrace{\frac{\frac{1}{\tau_0^2}}{\frac{1}{\sigma_0^2/n} + \frac{1}{\tau_0^2}}}_{\text{weight on prior}}\mu_0$$

![image|400](https://notes-media.kthiha.com/Bayesian-Inference/afbf4a2581ce81d112c01d763b15764d.png)

---
#### Posterior Variance

$$\sigma^{*2} = \left(\frac{1}{\sigma_0^2/n} + \frac{1}{\tau_0^2}\right)^{-1}$$

The posterior precision ($\frac{1}{\text{variance}}$) is the data precision plus the prior precision.

---
#### What happens at the extremes
- $\tau_0^2 \to \infty$ (very vague prior): the weight on $\mu_0$ goes to $0$, so $\mu^* \to \bar{x}$ and $\sigma^{*2} \to \sigma_0^2/n$. The data dominate.
- $\tau_0^2 \to 0$ (very confident prior): the weight on $\mu_0$ goes to $1$, so $\mu^* \to \mu_0$ and $\sigma^{*2} \to 0$. The prior dominates and the data are essentially ignored.

---
## Inference Using the Posterior Distribution

The posterior is just a pdf (or pmf) of $\theta$, so we summarize it like any distribution. Each summary gets the word "posterior" in front of its usual name:

|Summary|Name|
|---|---|
|Mean|Posterior mean $E[\theta \mid s]$|
|Variance|Posterior variance|
|50th percentile|Posterior median|
|Maximum of the density|Posterior mode|

---
### Posterior mean

For any $\text{Beta}(\alpha, \beta)$ distribution, the mean is $\dfrac{\alpha}{\alpha+\beta}$.

**Uniform prior:** $\theta \mid s \sim \text{Beta}\left(\sum x_i + 1,\ n - \sum x_i + 1\right)$, so

$$E[\theta \mid s] = \frac{\sum x_i + 1}{n + 2}$$

**Beta prior:** $\theta \mid s \sim \text{Beta}\left(\sum x_i + \alpha,\ n - \sum x_i + \beta\right)$, so

$$E[\theta \mid s] = \frac{\sum x_i + \alpha}{n + \alpha + \beta}$$

**Normal example:** $\theta \mid s \sim N(\mu^*, \sigma^{*2})$, so the posterior mean is $\mu^*$.

---
### Posterior median

Solve for $m$ in

$$\int_{-\infty}^{m} \pi(\theta \mid s)\, d\theta = \frac{1}{2}$$

---
### Posterior mode

The value of $\theta$ at which the posterior density is the maximum.

---

