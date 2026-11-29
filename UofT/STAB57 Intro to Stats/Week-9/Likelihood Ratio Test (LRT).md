# Likelihood Ratio Test
### General Definition
Suppose we are testing

$$H_0: \theta \in \Omega_0 \quad \text{vs.} \quad H_1: \theta \in \Omega_1$$

Let $L(\theta)$ be the likelihood function. The generalized likelihood ratio compares the best likelihood under each hypothesis:

$$\Lambda^* = \frac{\max_{\theta \in \Omega_0} L(\theta)}{\max_{\theta \in \Omega_1} L(\theta)}$$

A small value of $\Lambda^*$ provides evidence against $H_0$. 
Finding the exact distribution of $\Lambda^*$ might be very difficult.

---
### Intuition

![image|400](https://notes-media.kthiha.com/Likelihood-Ratio-Test-(LRT)/30474bb70082d7a47fe41dea5f846074.png)

---
## LRT: A Special Case
A common special case compares the best likelihood under $H_0$ to the best likelihood over the whole parameter space $\Omega$. 

$$\Lambda = \frac{\max_{\theta \in \Omega_0} L(\theta)}{\max_{\theta \in \Omega} L(\theta)} = \frac{\max_{\theta \in \Omega_0} L(\theta)}{L(\hat{\theta})}, \qquad \hat{\theta} = \text{MLE of } \theta$$

---
### Intuition
Consider the following

![image|300](https://notes-media.kthiha.com/Likelihood-Ratio-Test-(LRT)/9d892d94c3c56e77d1018405b5ca4841.png)

---
### Distribution of the test statistic
The exact distribution of $\Lambda$ is hard to find, so we transform it. By Wilks' theorem:

$$-2\ln\Lambda \overset{D}{\to} \chi^2_{(p-d)}$$

The transformation takes the ranges as follows:
$$\Lambda \in [0,1] \implies \ln\Lambda \in (-\infty, 0) \implies -2\ln\Lambda \in (0, \infty)$$

This matches the support of a $\chi^2$ distribution. Here:

- $p$ = number of free (unknown) parameters to begin with.
- $d$ = number of free (unknown) parameters after considering $H_0$.

So the degrees of freedom $p - d$ is the number of parameters that $H_0$ pins down. We reject $H_0$ when $-2\ln\Lambda$ is large, which corresponds to $\Lambda$ close to $0$.

---
## LRT for Single Population
### LRT for a Normal Mean (known $\sigma_0^2$)
**Main Idea:** the algebra is just one identity, and the result is the squared z-statistic.

#### Setup

$$X_1, \dots, X_n \overset{iid}{\sim} N(\mu, \sigma_0^2), \quad \sigma_0^2 \text{ known}, \qquad H_0: \mu = \mu_0 \ \text{ vs. } \ H_a: \mu \neq \mu_0$$

Only $\mu$ is unknown, so $p = 1$. Under $H_0$, $\mu$ is fixed, so $d = 0$ and $\text{df} = p - d = 1$.

---
#### Step 1: Likelihoods

$$L(\mu) = \left(2\pi\sigma_0^2\right)^{-n/2} \exp\left[-\frac{1}{2\sigma_0^2}\sum (X_i - \mu)^2\right]$$

- **Denominator (red line):** the MLE is $\hat{\mu} = \bar{X}$, so $L(\hat{\mu})$ replaces $\mu$ with $\bar{X}$.
- **Numerator (blue line):** under $H_0$ there is nothing to maximize, so $L(\mu_0)$ replaces $\mu$ with $\mu_0$.

---
#### Step 2: Ratio

The constants $\left(2\pi\sigma_0^2\right)^{-n/2}$ cancel, leaving

$$\Lambda = \frac{L(\mu_0)}{L(\hat{\mu})} = \exp\left(-\frac{1}{2\sigma_0^2}\left[\sum (X_i - \mu_0)^2 - \sum (X_i - \bar{X})^2\right]\right)$$

---
#### Step 3: Key identity (Week 3)

$$\sum (X_i - \mu)^2 = \sum (X_i - \bar{X})^2 + n(\bar{X} - \mu)^2$$

Setting $\mu = \mu_0$, the two sums differ by exactly $n(\bar{X} - \mu_0)^2$:

$$\Lambda = \exp\left(-\frac{n(\bar{X} - \mu_0)^2}{2\sigma_0^2}\right)$$

---
#### Step 4: Test statistic

$$-2\ln\Lambda = \frac{n(\bar{X} - \mu_0)^2}{\sigma_0^2} = \left(\frac{\bar{X} - \mu_0}{\sigma_0/\sqrt{n}}\right)^2 \sim \chi^2_{(1)}$$

---
#### Decision rule
Reject $H_0$ if

$$-2\ln\Lambda > \chi^2_{1-\alpha,\,(1)}$$

---
#### Takeaways

- The LRT statistic here is the square of the usual z-statistic, which is why it is $\chi^2_{(1)}$.
- Here the $\chi^2_{(1)}$ distribution is exact. In general, Wilks' theorem only gives it asymptotically.
- Wald, score and LRT all agree for this problem.

---
### LRT for a Non-Normal Distribution (Exponential)
The LRT only needs the likelihood evaluated at $\theta_0$ and at $\hat{\theta}$, so it works for non-normal models too.

#### Setup

Patient wait times are modelled as exponential, with $E(X) = \theta$:

$$X_i \overset{iid}{\sim} \text{Exp}(\theta), \qquad f(x) = \frac{1}{\theta} e^{-x/\theta}$$

The hospital claims the average wait is 60 minutes. We observe $n = 100$ patients with $\bar{x} = 75$.

$$H_0: \theta = 60 \quad \text{vs.} \quad H_a: \theta \neq 60$$

Here $p = 1$ and $d = 0$, so $\text{df} = p - d = 1$.

---
#### Likelihood and MLE

$$L(\theta) = \left(\frac{1}{\theta}\right)^n \exp\left(-\frac{1}{\theta}\sum x_i\right), \qquad \hat{\theta} = \bar{x}$$

---
#### Likelihood ratio

Dividing $L(\theta_0)$ by $L(\hat{\theta})$ and using $\sum x_i = n\bar{x}$:

$$\Lambda = \frac{L(\theta_0)}{L(\hat{\theta})} = \left(\frac{\bar{x}}{\theta_0}\right)^n \exp\left(n\left(1 - \frac{\bar{x}}{\theta_0}\right)\right)$$

---
#### Test statistic

$$-2\ln\Lambda = -2n\left(\ln\bar{x} - \ln\theta_0 + 1 - \frac{\bar{x}}{\theta_0}\right) \sim \chi^2_{(1)}$$

---
#### Plugging in the data

Using $\theta_0 = 60$, $n = 100$ and $\bar{x} = 75$:

$$-2\ln\Lambda = -2(100)\left(\ln 75 - \ln 60 + 1 - \frac{75}{60}\right) = 5.37$$

---
#### Decision

The rejection region is $(\chi^2_{0.95,\,(1)}, \infty) = (3.84, \infty)$. Since $5.37 > 3.84$, the statistic falls in the rejection region, so we **reject $H_0$** at the 5% level. The data do not support the hospital's claim of 60 minutes.

---
#### p-value

$$p\text{-value} = P\left(\chi^2_{(1)} > 5.37\right) = 1 - \texttt{pchisq(5.37, df=1)} \approx 0.02$$

Since $0.02 < 0.05$, this agrees with the rejection.

---
## LRT for Two Populations
### Comparing Two Normal Populations (LRT)
#### Setup
Two independent Normal samples with known variances:

$$X_1, \dots, X_n \sim N(\mu_x, \sigma_x^2), \qquad Y_1, \dots, Y_m \sim N(\mu_y, \sigma_y^2), \qquad \sigma_x^2,\ \sigma_y^2 \text{ known}$$

We want to test $H_0: \mu_x = \mu_y$ using the LRT.

---
#### Parameters
- Since the variances are known, the only unknowns are $\mu_x$ and $\mu_y$, so $p = 2$.
- Under $H_0$, $\mu_x = \mu_y = \mu$, so only one parameter remains and $d = 1$.
- Therefore $\text{df} = p - d = 1$.

---
#### Unrestricted likelihood (denominator, full model)
The two samples are independent, so the likelihood is a product:

$$L(\mu_x, \mu_y) = (2\pi\sigma_x^2)^{-n/2} \exp\left(-\frac{1}{2\sigma_x^2}\sum (X_i - \mu_x)^2\right) \cdot (2\pi\sigma_y^2)^{-m/2} \exp\left(-\frac{1}{2\sigma_y^2}\sum (Y_i - \mu_y)^2\right)$$

The MLEs are the sample means, $\hat{\mu}_x = \bar{X}$ and $\hat{\mu}_y = \bar{Y}$, which gives $L(\bar{X}, \bar{Y})$.

---
#### Likelihood under $H_0$ (numerator)
Replace both means with the single common $\mu$:

$$L(\mu) = (2\pi\sigma_x^2)^{-n/2} \exp\left(-\frac{1}{2\sigma_x^2}\sum (X_i - \mu)^2\right) \cdot (2\pi\sigma_y^2)^{-m/2} \exp\left(-\frac{1}{2\sigma_y^2}\sum (Y_i - \mu)^2\right)$$

The MLE $\hat{\mu}$ is a function of $\bar{x},\ \bar{y},\ \sigma_x^2,\ \sigma_y^2,\ n,\ m$. Plugging it in gives $L(\hat{\mu})$.

---
#### Test statistic

$$-2\ln\Lambda = -2\ln\frac{L(\hat{\mu})}{L(\hat{\mu}_x, \hat{\mu}_y)} \sim \chi^2_{(df=1)} \quad \text{under } H_0$$

Reject $H_0$ when $-2\ln\Lambda > \chi^2_{1-\alpha,\,(1)}$.

---
### Two Normals Example
#### Data

$$X_1, \dots, X_{15} \sim N(\mu_x, \sigma_x = 3), \qquad Y_1, \dots, Y_{10} \sim N(\mu_y, \sigma_y = 4)$$

- $x$: 16.27, 11.66, 14.05, 15.43, 18.74, 13.42, 17.39, 18.71, 11.18, 13.52, 16.74, 5.43, 16.45, 10.75, 19.06
- $y$: 10.89, 7.57, 15.39, 8.43, 12.33, 7.43, 5.56, 18.07, 0.35, 7.62

$$H_0: \mu_x = \mu_y$$

---
#### Calculation

1. **Unrestricted MLEs** (sample means):  
    $$\hat{\mu}_x = \bar{x} = 14.587, \qquad \hat{\mu}_y = \bar{y} = 9.364$$
2. **MLE under $H_0$** (common mean):  
    $$\hat{\mu} = 13.162$$
3. **Likelihood under $H_0$:**  
    $$L(\hat{\mu}) = 2.098396 \times 10^{-34}$$
4. **Likelihood of the full model:**  
    $$L(\hat{\mu}_x, \hat{\mu}_y) = 1.033094 \times 10^{-31}$$
5. **Test statistic and p-value:**  
    $$-2\ln\Lambda = -2\ln\frac{L(\hat{\mu})}{L(\hat{\mu}_x, \hat{\mu}_y)} = 12.398 \implies p\text{-value} = 0.00043$$

---

#### Conclusion
Since $p = 0.00043 < 0.05$, we reject $H_0$. The data give strong evidence that $\mu_x \neq \mu_y$.

---
### Comparing Two Poisson Rates (LRT)
#### Setup
Two independent Poisson samples:

$$X_1, \dots, X_n \sim \text{Pois}(\lambda_x), \qquad Y_1, \dots, Y_m \sim \text{Pois}(\lambda_y)$$ $$H_0: \lambda_x = \lambda_y \quad \text{vs.} \quad H_a: \lambda_x \neq \lambda_y$$

Both rates are unknown, so $p = 2$. Under $H_0$ only one common rate remains, so $d = 1$ and $\text{df} = p - d = 1$.

#### Full likelihood

The samples are independent, so the likelihood is a product:

$$L(\lambda_x, \lambda_y) = \frac{e^{-n\lambda_x}\lambda_x^{\sum X_i}}{\prod X_i!} \cdot \frac{e^{-m\lambda_y}\lambda_y^{\sum Y_j}}{\prod Y_j!}$$

#### Under $H_a$ (denominator, red line)

The MLEs are the sample means, $\hat{\lambda}_x = \bar{X}$ and $\hat{\lambda}_y = \bar{Y}$:

$$L(\bar{X}, \bar{Y}) = \frac{e^{-n\bar{X}}\bar{X}^{\sum X_i}}{\prod X_i!} \cdot \frac{e^{-m\bar{Y}}\bar{Y}^{\sum Y_j}}{\prod Y_j!}$$

#### Under $H_0$ (numerator, blue line)

Set $\lambda_x = \lambda_y = \lambda$ and combine the exponents:

$$L(\lambda) = \frac{e^{-(n+m)\lambda}\,\lambda^{\left(\sum X_i + \sum Y_j\right)}}{\prod X_i!\ \prod Y_j!}$$

The MLE is the pooled mean:

$$\hat{\lambda} = \frac{\sum X_i + \sum Y_j}{n + m}$$

#### Test statistic

$$-2\ln\frac{L(\hat{\lambda})}{L(\hat{\lambda}_x, \hat{\lambda}_y)} \overset{D}{\to} \chi^2_{(1)}$$

---
