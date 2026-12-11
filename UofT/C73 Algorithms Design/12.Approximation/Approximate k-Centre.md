# Approximate k-Centre
Place $k$ centres (fire stations) so that the **farthest** site (village) from its nearest centre is as close as possible. **Greedy farthest-first** (keep adding the most inconvenienced site) is a **2-approximation**, and no poly-time algorithm can do better unless P = NP.

![image|700](https://notes-media.kthiha.com/Approximate-k-Centre/5d460f470799b48b67085a8df45aaa8c.png)

Also used in clustering: sites are data points, distance = dissimilarity, and centres = cluster representatives.

---
## Formal Definition
### Metric space $(M, d)$
$d: M \times M \to \mathbb{R}$ with
- **non-negativity**: $d(x,y) \ge 0$, and $d(x,y) = 0 \iff x = y$
- **symmetry**: $d(x,y) = d(y,x)$
- **triangle inequality**: $d(x,z) \le d(x,y) + d(y,z)$

> Examples: Euclidean, Manhattan $\sum |x_i - y_i|$, Chebyshev $\max |x_i - y_i|$ on $\mathbb{R}^k$; Hamming distance on strings.

### The problem
For sites $S \subseteq M$ and centres $C \subseteq M$:
$$
\delta(s, C) = \min_{c \in C} d(s,c), \qquad r(C) = \max_{s \in S} \delta(s, C)
$$
$r(C)$ is the **radius**: the smallest radius such that circles around the centres contain every site.

> **Input**: metric space $(M,d)$, $n$ sites $S \subseteq M$, $k \in \mathbb{Z}^+$.
> **Output**: $C \subseteq M$ with $|C| = k$ minimizing $r(C)$.

NP-hard. Note that centres may be **any** points of $M$, not just sites.

---
## Main Idea
### Greedy farthest-first
1. Pick **any** site as the first centre.
2. Repeat until there are $k$ centres: add the site **farthest from its nearest centre**, i.e. the one that currently determines the radius.

![image|1000](https://notes-media.kthiha.com/Approximate-k-Centre/4c94b9f8181cf2c5b46caafab33813fb.png)

Greedy only ever picks **sites**, yet it still gets within $2\times$ of an optimum that may use any points of $M$.

### Why 2? (proof picture)
![image|800](https://notes-media.kthiha.com/Approximate-k-Centre/6548e5725dd4e06e4491a318edeced6c.png)

Run greedy for **one extra** step to get $k+1$ centres. They are all far apart (at least the current radius). But OPT covers them with only $k$ circles of radius $r^*$, so two of them share a circle, and are therefore within $2r^*$ of each other.

---
## Pseudocode
```python
GreedyCentre((M, d), S, k):
	s := any element of S
	C := {s}
	while |C| < k:
		s := element of S maximizing δ(s, C)     # ties arbitrary
		C := C ∪ {s}
	return C
```

### Running Time
Keep an array of $\delta(s', C)$ for all sites. Each iteration finds the max in $O(n)$ and updates each entry with the new centre in $O(n)$ (assuming $d$ is $O(1)$ to compute):
$$
O(nk)
$$

---
## Proof
### Strategy
> 1. **Claim**: when greedy adds its $i$-th new centre, all centres so far are pairwise $\ge$ the radius just before that step. (Each new centre was the farthest site, and the farthest distance only shrinks over time.)
> 2. **Pigeonhole**: $k+1$ such centres versus $k$ optimal circles, so two greedy centres $s, s'$ share an optimal centre $c^*$.
> 3. **Triangle inequality**: $d(s,s') \le d(s,c^*) + d(c^*,s') \le 2r^*$.

**Notation**: $C_i$ = centres after iteration $i$ ($|C_i| = i+1$), and $s_i$ = the site added in iteration $i$. Greedy returns $C_{k-1}$.

### Claim 7.3.1
For all $i \ge 1$ and distinct $s, s' \in C_i$: $r(C_{i-1}) \le d(s, s')$.

Since $s_i$ is the most inconvenienced site, $r(C_{i-1}) = \delta(s_i, C_{i-1})$. Two cases:
- **Case 1**: one of them is $s_i$, say $s = s_i$, so $s' \in C_{i-1}$. Then $\delta(s_i, C_{i-1}) = \min_{c \in C_{i-1}} d(s_i, c) \le d(s_i, s')$.
- **Case 2**: both are in $C_{i-1}$, added in iterations $j' < j < i$:
$$
\begin{aligned}
\delta(s_i, C_{i-1}) &\le \delta(s_i, C_{j-1}) && (C_{j-1} \subseteq C_{i-1}) \\
&\le \delta(s_j, C_{j-1}) && (s_j \text{ was farthest in iteration } j) \\
&\le d(s_j, s_{j'}) && (s_{j'} \in C_{j-1}) = d(s,s')
\end{aligned}
$$
∎

### Theorem 7.3: $r(C_{k-1}) \le 2r(C^*)$
Run one more iteration to get $C_k$, with $k+1$ sites. Each is within $r(C^*)$ of some centre of $C^*$, and $|C^*| = k$. By **pigeonhole**, some distinct $s, s' \in C_k$ are both within $r(C^*)$ of the same $c^* \in C^*$. Then
$$
\begin{aligned}
r(C_{k-1}) &\le d(s,s') && \text{(Claim 7.3.1 with } i = k) \\
&\le d(s,c^*) + d(c^*,s') && \text{(triangle inequality)} \\
&\le 2r(C^*)
\end{aligned}
$$
∎

### Tightness
![image|750](https://notes-media.kthiha.com/Approximate-k-Centre/49bd9236de053fb92abc0f7dc7b4ea29.png)

Approximating k-centre within **any ratio $< 2$** is NP-hard, so greedy is the best possible.

---
## See Also
- [[Approximation Algorithms]]
- [[Approximate Metric TSP]] (also relies on the triangle inequality)
- [[Greedy Algorithm]]
