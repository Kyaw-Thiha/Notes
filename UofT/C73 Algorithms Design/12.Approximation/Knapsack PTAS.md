# Knapsack PTAS
For any $\varepsilon > 0$, we can find a knapsack whose value is **at least $(1-\varepsilon) \cdot OPT$** in $O(n^3/\varepsilon)$ time: **scale the values down**, then run an exact DP indexed by **value**.

![image|800](https://notes-media.kthiha.com/Knapsack-PTAS/0e872a86bc4e537af58f3dcb4cc02e91.png)

This is a **PTAS**, and in fact an **FPTAS**: the running time is polynomial in both $n$ and $1/\varepsilon$.

---
## Formal Definition
> **Input**: values $v_i$, weights $w_i$ (positive integers) for $i \in [1..n]$, and capacity $C$.
> **Output**: $S \subseteq [1..n]$ with $\sum_{i \in S} w_i \le C$ maximizing $\sum_{i \in S} v_i$.

- **PTAS**: for every $\varepsilon > 0$, a $(1-\varepsilon)$-approximation (for maximization) running in time polynomial in $n$ for each fixed $\varepsilon$.
- **FPTAS**: the running time is also polynomial in $1/\varepsilon$. Here it is $O(n^3/\varepsilon)$, so 99% quality costs $100\times$ the time. These are rare. Other schemes can look like $O(n^3 \cdot 2^{1/\varepsilon})$.

---
## Main Idea
### Step 0: A DP indexed by value
The usual DP $K(i, w)$ takes $O(nC)$ time, which is pseudo-polynomial in the **weights**. Swap the roles of value and weight:
$$
L(i, v) = \text{min weight of a subset of items } 1..i \text{ with value} \ge v
$$
for $v \in [0..V[i]]$, where $V[i] = \sum_{j \le i} v_j$. Answer: $\max \{ v : L(n,v) \le C \}$.

![image|800](https://notes-media.kthiha.com/Knapsack-PTAS/8192a6044970dd82875aff3c57b96fc1.png)

**Recurrence** (item $i$ is either skipped or taken):
$$
L(i, v) = \begin{cases}
L(i-1, \max(0, v - v_i)) + w_i, & v > V[i-1] \text{ (must take } i) \\[4pt]
\min\big( L(i-1, v),\ L(i-1, \max(0, v - v_i)) + w_i \big), & \text{otherwise}
\end{cases}
$$
Time $O(n \sum_i v_i)$, which is pseudo-polynomial in the **values**. So: make the values small.

### Step 1: Scale the values
If the values were $86{,}302{,}117$, $105{,}735{,}763$, $25{,}201{,}101$, then using $86, 106, 25$ instead barely changes which set is best, but makes the DP $10^6$ times faster.

**Proper scaling**:
$$
\hat v_i = \left\lfloor \frac{v_i}{v_{\max}} \cdot \sigma \right\rfloor, \qquad \sigma = \frac{n}{\varepsilon}
$$
- $\frac{v_i}{v_{\max}} \in [0,1]$ normalizes; $\sigma$ sets how many "levels" we keep.
- Rounding down loses less than 1 scaled unit per item, which is $v_{\max}/\sigma$ real units. Over $\le n$ items that's $\le n\, v_{\max}/\sigma = \varepsilon\, v_{\max} \le \varepsilon \cdot OPT$.

---
## Pseudocode
```python
Knapsack2(v, w, C):                  # exact, value-indexed DP
	V[0] := 0
	for i := 1 to n: V[i] := V[i-1] + v[i]
	for i := 0 to n: L(i, 0) := 0
	for i := 1 to n:
		for v := 1 to V[i]:
			if v > V[i-1]: L(i, v) := L(i-1, max(0, v - v[i])) + w[i]
			else:          L(i, v) := min(L(i-1, v), L(i-1, max(0, v - v[i])) + w[i])
	return max{ v : L(n, v) ≤ C }     # trace back to get the set

KnapsackPTAS(v, w, C, ε):
	discard items with w[i] > C           # they never fit
	vmax := max v[i];  σ := n / ε
	for each i: v̂[i] := floor(v[i] / vmax · σ)
	Ŝ := optimal set from Knapsack2(v̂, w, C)
	return Ŝ
```

### Running Time
$\hat v_i \le \sigma = n/\varepsilon$, so $\sum \hat v_i \le n^2/\varepsilon$, and the DP costs
$$
O\Big(n \sum_i \hat v_i\Big) = O\left(\frac{n^3}{\varepsilon}\right)
$$

---
## Proof
### Strategy
> $\hat S$ is optimal for the **scaled** values, so it beats $S^*$ there. Converting back to real values loses at most 1 scaled unit per item of $S^*$, i.e. $\le n \cdot v_{\max}/\sigma$ in total. Since we discarded items that can't fit, $v_{\max} \le OPT$, so the loss is $\le \frac n\sigma OPT = \varepsilon \cdot OPT$.

### Theorem
$\sum_{i \in \hat S} v_i \ge (1 - \varepsilon) \sum_{i \in S^*} v_i$, where $S^*$ is optimal for the real values.

$$
\begin{aligned}
\sum_{i \in \hat S} v_i
&\ge \sum_{i \in \hat S} \hat v_i \cdot \frac{v_{\max}}{\sigma} && \left(\hat v_i \le \tfrac{v_i}{v_{\max}}\sigma\right) \\
&\ge \frac{v_{\max}}{\sigma} \sum_{i \in S^*} \hat v_i && (\hat S \text{ optimal for scaled values}) \\
&\ge \frac{v_{\max}}{\sigma} \sum_{i \in S^*} \left(\frac{v_i}{v_{\max}}\sigma - 1\right) && (\lfloor x \rfloor \ge x - 1) \\
&= \sum_{i \in S^*} v_i - \frac{v_{\max}}{\sigma} |S^*| \\
&\ge \sum_{i \in S^*} v_i - \frac{n}{\sigma} \sum_{i \in S^*} v_i && \left(|S^*| \le n,\ v_{\max} \le \textstyle\sum_{S^*} v_i\right) \\
&= \left(1 - \frac n\sigma\right) \sum_{i \in S^*} v_i = (1 - \varepsilon) \cdot OPT
\end{aligned}
$$

> Why $v_{\max} \le OPT$: every remaining item fits alone ($w_i \le C$), so the single most valuable item is a feasible knapsack.

∎

---
## See Also
- [[Approximation Algorithms]]
- [[Integer Linear Programming]] (knapsack as a 0-1 LP)
- [[Fractional Knapsack]]
- [[Dynamic Programming]]
