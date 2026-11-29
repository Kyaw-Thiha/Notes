# Goodness of Fit Test
## Chi-Square Goodness-of-Fit Test
### Purpose

The test checks whether a categorical variable $W \in \{1, 2, \dots, k\}$ follows a specified probability distribution:

$$H_0: p_i = p_{i,0} \ \text{ for all } i \quad \text{vs.} \quad H_a: \text{at least one } p_i \text{ differs}$$

**Discrete variable with infinitely many values:** partition the values into $k$ categories. **Continuous variable:** partition the real line into $k$ sub-intervals.

---
### Binomial (the $k = 2$ case)

Ask $n$ different people a yes/no question, and let $Y_i \in \{0, 1\}$ be person $i$'s answer. Then

$$X = \sum_{i=1}^n Y_i \sim \text{Bin}(n, \theta), \qquad P(X = x) = \binom{n}{x}\theta^x(1-\theta)^{n-x}, \qquad E[X] = n\theta$$

In terms of two category counts, $X_1 = X$ (the number of 1s) and $X_2 = n - X_1$ (the number of 0s). Since $\theta_1 + \theta_2 = 1$, we have $\theta_2 = 1 - \theta_1$. Written in terms of both counts:

$$P(X_1 = x_1, X_2 = x_2) = \frac{n!}{x_1!\,x_2!}\theta_1^{x_1}\theta_2^{x_2}$$

This is the same pmf as the Binomial, so the Binomial is the Multinomial with $k = 2$.

---
### Generalization: Multinomial

Now ask the same $n$ people a question with $k$ possible answers. For example: "How many vaccines did you get?" with answers $0, 1, 2, 3{+}$ gives $k = 4$.

- Counts: $X_1, \dots, X_k$ with $\sum_{i=1}^k X_i = n$
- Probabilities: $p_1, \dots, p_k$ (also written $\theta_1, \dots, \theta_k$) with $\sum_{i=1}^k p_i = 1$

$$(X_1, \dots, X_k) \sim \text{Multinomial}(n, p_1, \dots, p_k)$$ $$P(X_1 = x_1, \dots, X_k = x_k) = \frac{n!}{x_1!\,x_2!\cdots x_k!}\,p_1^{x_1}p_2^{x_2}\cdots p_k^{x_k}, \qquad E[X_i] = np_i$$

---
### Test statistic

Compare each observed count $X_i$ with its expected count $np_i$:

$$X^2 = \sum_{i=1}^k \frac{(X_i - np_i)^2}{np_i} \overset{D}{\to} \chi^2_{(df = k-1)}$$

- **Why $k - 1$ degrees of freedom:** the counts must sum to $n$, so only $k - 1$ of them are free.
- **Reject $H_0$** when $X^2 > \chi^2_{1-\alpha,\,(k-1)}$. A large value means the observed counts are far from what $H_0$ predicts.
- **Condition:** it is recommended that $E[X_i] = np_i \ge 1$ for every $i$. If a category is too small, combine it with a neighbouring category.

---
### Re-wording the Test Statistic
The same test statistic can be written in words

$$X^2 = \sum_{i=1}^k \frac{\left(\text{Observed count of } i - \text{Expected count of } i\right)^2}{\text{Expected count of } i} \overset{D}{\to} \chi^2_{(df = k-1)}$$

This is identical to the earlier form, with the observed count $O_i = X_i$ and the expected count $E_i = np_i$ under $H_0$:

$$X^2 = \sum_{i=1}^k \frac{(O_i - E_i)^2}{E_i}$$

Squaring keeps positive and negative differences from cancelling.

---
### Example
#### Setup
We have $n = 10{,}000$ random numbers split into $k = 10$ equal-length bins.

$$H_0: \text{observations} \sim \text{Unif}[0,1] \quad \text{vs.} \quad H_a: \text{not Unif}[0,1]$$

Under $H_0$, each bin has probability $\frac{1}{10}$, so each expected count is $10000 \times \frac{1}{10} = 1000$.

|$i$|1|2|3|4|5|6|7|8|9|10|
|---|---|---|---|---|---|---|---|---|---|---|
|Observed|993|1044|1061|1021|1017|973|975|965|996|955|
|Expected|1000|1000|1000|1000|1000|1000|1000|1000|1000|1000|

#### Test statistic

$$X^2 = \frac{(993-1000)^2}{1000} + \frac{(1044-1000)^2}{1000} + \cdots + \frac{(955-1000)^2}{1000} = 11.056 \ \sim\ \chi^2_{(9)}$$

Here $\text{df} = k - 1 = 9$.

---
#### Decision (two equivalent ways)

**p-value approach:**

$$p\text{-value} = P\left(\chi^2_{(9)} > 11.056\right) = 1 - \texttt{pchisq(11.056, df=9)} = 0.27189$$

The p-value is high, so we fail to reject $H_0$.

**Rejection region approach** ($\alpha = 0.05$):

$$\text{R.R.} = \left(\chi^2_{0.95,\,(9)},\ \infty\right) = (16.9,\ \infty)$$

Since $11.056 \notin \text{R.R.}$, we fail to reject $H_0$.

**Conclusion:** there is no evidence against $\text{Unif}[0,1]$. In plain words, "they look uniform".

---
## Chi-Square GOF with Unknown Probabilities
If $p_1, \dots, p_k$ are unknown, we need to estimate them. Under $H_0$ they are functions of an associated parameter $\theta$:

$$(X_1, \dots, X_k) \sim \text{Multinomial}\left(n,\ p_1(\theta),\ p_2(\theta),\ \dots,\ p_k(\theta)\right)$$

After estimating $\theta$ by $\hat{\theta}$, plug it into the test statistic:

$$X^2 = \sum_{i=1}^k \frac{\left(X_i - np_i(\hat{\theta})\right)^2}{np_i(\hat{\theta})} \overset{D}{\to} \chi^2_{(df = k - 1 - \dim(\Omega))}$$

Here $\dim(\Omega)$ is the number of parameters we need to estimate from the data in order to calculate the $p_i$'s. Each estimated parameter costs one degree of freedom.

---
### Example: Testing for Exponentiality
#### Setup
Light bulb lifetimes are modelled as $Y_i \sim \text{Exp}(\beta)$ with $\beta$ unknown. We only have counts in four bins, from a sample of $n = 30$:

|Bin|$(0,1]$|$(1,2]$|$(2,3]$|$(3,\infty)$|
|---|---|---|---|---|
|Observed|5|16|8|1|

$$H_0: \text{the true model is Exp}(\beta)$$

Since $\beta$ is unknown, we must estimate it before computing the expected counts.

---
#### Step 1: Estimate $\beta$

**Option 1: raw data available.** If we had the 30 lifetimes, the likelihood and MLE would be

$$L(\beta) = \beta^{30}\exp\left[-\beta\sum y_i\right] \implies \hat{\beta} = \frac{1}{\bar{y}}$$

**Option 2: only bin counts (our case).** Each bulb contributes the probability of its bin, so the likelihood is

$$L(\beta) = \left(1 - e^{-\beta}\right)^5 \left(e^{-\beta} - e^{-2\beta}\right)^{16} \left(e^{-2\beta} - e^{-3\beta}\right)^8 \left(e^{-3\beta}\right)^1$$

**Why this form:** if we knew $y_1 = 0.78$, its contribution would be the density $\beta e^{-\beta y_1}$. We only know $Y_1 \in (0,1]$, so its contribution is the probability $P(Y_1 \in (0,1]) = F_\beta(1) - F_\beta(0) = 1 - e^{-\beta}$. Five bulbs fall in this bin, which gives $(1 - e^{-\beta})^5$. The other bins work the same way.

There is no closed form, so maximize numerically in R. This gives $\hat{\beta} = 0.603535$.

---
#### Step 2: Bin probabilities and expected counts

|Bin|Probability|Expected count ($30 \cdot p_i$)|
|---|---|---|
|$(0,1]$|$p_1 = 1 - e^{-\hat{\beta}} = 0.453125$|13.59375|
|$(1,2]$|$p_2 = e^{-\hat{\beta}} - e^{-2\hat{\beta}} = 0.247803$|7.43409|
|$(2,3]$|$p_3 = e^{-2\hat{\beta}} - e^{-3\hat{\beta}} = 0.135517$|4.06551|
|$(3,\infty)$|$p_4 = e^{-3\hat{\beta}} = 0.163555$|4.90665|

---
#### Step 3: Test statistic and degrees of freedom

$$X^2 = \frac{(5 - 13.59375)^2}{13.59375} + \frac{(16 - 7.43409)^2}{7.43409} + \cdots \approx 22.22$$

With $k = 4$ bins and one estimated parameter ($\beta$):

$$\text{df} = k - 1 - \dim(\Omega) = 4 - 1 - 1 = 2$$

Without the estimation adjustment the df would have been $4 - 1 = 3$. That is the common mistake here.

---
#### Step 4: Decision

$$p\text{-value} = 1 - \texttt{pchisq(22.22, df=2)} = 0.000015$$

We reject $H_0$. There is strong evidence against $\text{Exp}(\beta)$ being the true model for these data.

---