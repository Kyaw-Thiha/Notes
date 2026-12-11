# Approximate Metric TSP
Find the shortest tour that visits every city exactly once and returns to the start. When distances obey the **triangle inequality**, the **MST-doubling** algorithm (build a minimum spanning tree, walk around it, skip repeated cities) gives a tour **at most 2× optimal**.

![image|700](https://notes-media.kthiha.com/Approximate-Metric-TSP/f236a4296f043144887038cc3ca8f12f.png)

> This topic is not in the course notes (§7.5–7.7). This note uses the standard MST-based 2-approximation; check it against the lecture slides.

---
## Formal Definition
> **Input**: $n$ cities with distances $d(u,v) \ge 0$ forming a **metric**: symmetric, and $d(u,w) \le d(u,v) + d(v,w)$.
> **Output**: a **tour** (Hamiltonian cycle) $v_1, v_2, \dots, v_n, v_1$ minimizing $\sum_i d(v_i, v_{i+1})$.

- NP-hard, even with the metric assumption.
- **General TSP** (no triangle inequality) has **no** $c$-approximation for any constant $c$ unless P = NP. A $c$-approximation would decide Hamiltonian cycle: give graph edges distance 1 and non-edges distance $cn + 1$.

---
## Main Idea
### Three steps
![image|1100](https://notes-media.kthiha.com/Approximate-Metric-TSP/a5570607536d025c634a377dbd753e12.png)

1. **MST**: compute a minimum spanning tree $T$ (Prim/Kruskal).
2. **Full walk**: DFS around $T$, which uses every tree edge exactly twice (down and back up). Cost $= 2 \cdot w(T)$.
3. **Shortcut**: list the cities in the order DFS **first** visits them (preorder), then return to the start. Skipping repeats never increases the length, by the triangle inequality.

### The two key inequalities
- **$w(T) \le OPT$**: deleting any edge from the optimal tour leaves a spanning path, which is a spanning tree, so its weight is $\ge w(T)$.
- **shortcut $\le$ walk**: replacing $u \to v \to w$ by $u \to w$ can't increase length, since $d(u,w) \le d(u,v) + d(v,w)$.

---
## Pseudocode
```python
ApproxMetricTSP(V, d):
	T := MST of the complete graph on V with weights d     # Prim: O(n²)
	r := any city
	order := preorder DFS of T from r                       # first-visit order
	return order + [r]                                      # the tour
```

### Running Time
Prim on a complete graph is $O(n^2)$ (that is, $O(m)$ with $m = \Theta(n^2)$), and DFS is $O(n)$:
$$
O(n^2)
$$

---
## Proof
### Strategy
> Lower-bound OPT by the MST, upper-bound the tour by twice the MST:
$$
\text{tour} \;\le\; \text{full walk} \;=\; 2\,w(T) \;\le\; 2\cdot OPT
$$

![image|800](https://notes-media.kthiha.com/Approximate-Metric-TSP/1cea9997fe3354aa9b6aa27ef865b88c.png)

### Theorem: tour $\le 2 \cdot OPT$
1. **$w(T) \le OPT$**: let $H^*$ be an optimal tour. Removing one edge $e$ gives a spanning path $P$, so $w(T) \le w(P) = OPT - d(e) \le OPT$.
2. **Full walk $W$**: DFS crosses each tree edge twice, so $w(W) = 2w(T)$.
3. **Shortcutting**: the tour visits the cities in the order $W$ first reaches them. Each tour edge $(u, w)$ replaces a sub-walk $u \to x_1 \to \dots \to w$ of $W$. By repeated triangle inequality, $d(u,w) \le d(u,x_1) + \dots + d(x_k,w)$. Summing over tour edges gives tour $\le w(W)$.

$$
\text{tour} \le w(W) = 2w(T) \le 2\cdot OPT
$$
∎

---
## Notes
- **Christofides** (1976): instead of doubling $T$, add a minimum-weight perfect matching on the odd-degree nodes of $T$, then shortcut an Euler tour. This gives a $\frac32$-approximation.
- **Euclidean TSP** (points in the plane) even has a PTAS.

---
## See Also
- [[Approximation Algorithms]]
- [[Approximate k-Centre]] (also uses the triangle inequality)
- [[Minimum Spanning Tree]]
