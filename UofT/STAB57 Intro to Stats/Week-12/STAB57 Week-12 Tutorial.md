# Week-12
A researcher records 

![image|400](https://notes-media.kthiha.com/STAB57-Week-12-Tutorial/f8549a133f49373589cea85759ef2902.png)

---
## Question-(a)
Calculate the maximum likelihood estimates $b_{1}$ and $b_{2}$ for $\beta_{1}$ and $\beta_{2}$. Interpret $b_{2}$ in context. You may use the least squares formula directly. 

### Solution
Formulas: $b_{2} = \frac{\sum(x_{i} - \bar{x})(y-\bar{y})}{\sum (x^{\bar{b}}_{i} - \bar{x})^{2}}$ and $b_{1} = \bar{y} - b_{2} \bar{x}$.

We have the following
$$
\begin{align}
&\sum x_{i} = 18 \qquad \sum y_{i} = 36 \qquad n=6 \\[6pt]
&\bar{x} = \frac{1}{n} \sum x_{i} \qquad \bar{y} = \frac{1}{n} \sum y_{i} \\[6pt]
&\bar{x} = \frac{18}{6} = 3 \qquad \bar{y} = \frac{36}{6} = 6
\end{align}
$$
Then, we have
$$
b_{2} = \frac{10}{10} = 1 \qquad b_{1} = 6-1 \cdot 3 = 3
$$
So, we get
$$
\hat{y} = 3 + 1\cdot x = 3 + x
$$
> So each additional hour of studying is associated with a $\text{1-point}$ increase in the predicted quiz score.

---
## Question-(b)
Calculate the coefficient of determination $R^{2}$ and interpret it in context.

### Solution
First, recall the formula $R^{2} = \frac{\text{RSS}}{\text{TSS}} = \frac{b_{2}^{2} \cdot \sum(x_{i} - \bar{x})^{2}}{\sum (y_{i} - \bar{y})^{2}}$.

Using that, we get
$$
R^{2} = \frac{\text{RSS}}{\text{TSS}} 
= \frac{b_{2}^{2} \cdot \sum(x_{i} - \bar{x})^{2}}{\sum (y_{i} - \bar{y})^{2}}
= \frac{1^{2} \cdot 10}{16} = \frac{10}{16} = 0.625
$$
The regression model explains $62.5\%$ of the observation variation in quiz score.

---
## Question-(c)
At the $\alpha=0.05$ significant level, test $H_{0}:\beta_{2} = 0$ against $H_{\alpha}:\beta_{2} \neq 0$. Show the test statistics and degrees of freedom, and state your conclusion in context.

### Solution
We are doing $H_{0} = \beta_{2} = 0 \ \text{vs} \ H_{\alpha} = \beta_{2} \neq 0$.
$$
\begin{align}
S^{2} = \frac{\text{ESS}}{n-2} 
\qquad SE(\beta_{2}) = \sqrt{ \frac{S^{2}}{\sum(x_{i} - \bar{x})^{2}} }
\qquad t_{obs} = \frac{b_{2} - \beta_{2}^{O}}{SE(\beta_{2})} \\[6pt]
\end{align}
$$
Hence, we get
$$
S^{2} = \frac{6}{6-2} = 1.5
\qquad SE(\beta_{2}) = \sqrt{ \frac{1.5^{2}}{10} } \approx 0.3873 
\qquad t_{obs} = \frac{1-0}{0.3873} = 2.582
$$
Our degrees of freedom and t-value are
$$
df=6-2=4 \qquad t_{0.975,4} = 2.776
$$
Since $|2.582| < 2.776$, we fail to reject $H_{0}$.

---
