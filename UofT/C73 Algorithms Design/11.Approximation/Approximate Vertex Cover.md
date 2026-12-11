# Approximate Vertex Cover
Minimum vertex cover is NP-hard in general graphs, but two simple poly-time algorithms are guaranteed to return a cover **at most twice** the minimum: **LP relaxation + rounding**, and **greedy maximal matching**.

![image|650](https://notes-media.kthiha.com/Approximate-Vertex-Cover/44e753a6a9880a43741a16f9e83ddd26.png)

---
## Formal Definition
> **Input**: undirected graph $G = (V, E)$.
> **Output**: a minimum-size $R \subseteq V$ such that every edge has at least one endpoint in $R$.

**Weighted version**: nodes have weights $wt(u)$; minimize $\sum_{u \in R} wt(u)$.

### As a 0-1 LP $P$
- **Variables**: $x_u$ for $u \in V$ ($1$ = $u$ in the cover)
- **Objective**: $\min \sum_u x_u$
- **Constraints**: $(1)$ $x_u + x_v \ge 1$ for each $\{ u,v \} \in E$; $(2)$ $x_u \in \{ 0,1 \}$

---
## Main Idea
### Algorithm 1: LP relaxation + rounding
1. **Relax** $(2)$ to $0 \le x_u \le 1$. This gives an ordinary LP $P'$.
2. **Solve** $P'$ in poly time, getting $x^*$ (possibly fractional).
3. **Round**: $\hat x_u = 1$ if $x^*_u \ge \tfrac12$, else $0$.
4. Output $\hat R = \{ u : \hat x_u = 1 \}$.

![image|800](https://notes-media.kthiha.com/Approximate-Vertex-Cover/f55ef2c009948d190ab3766433f02c2f.png)

Why $\tfrac12$? Each edge constraint $x^*_u + x^*_v \ge 1$ forces **at least one endpoint $\ge \tfrac12$**, so rounding at $\tfrac12$ keeps every edge covered while at most doubling each value.

### Algorithm 2: Greedy maximal matching
A matching $M$ is **maximal** if no edge can be added to it (different from **maximum**!). Find one greedily in linear time, then output **both endpoints of every edge in $M$**.

![image|800](https://notes-media.kthiha.com/Approximate-Vertex-Cover/edaa0142b4b118ccc124b5fc8c9b256f.png)

### Comparison
| | LP rounding | Maximal matching |
|---|---|---|
| ratio | 2 | 2 |
| time | poly (LP solver) | $O(n + m)$ |
| weighted version? | ✓ (same rounding) | ✗ |

> **Greedy by max degree** (repeatedly take the node covering the most uncovered edges) is only an $O(\ln n)$-approximation: it's [[Approximate Set Cover|greedy set cover]] in disguise.

---
## Pseudocode
```python
VC_LPRounding(G):                     # G = (V, E)
	P' := minimize Σ x_u
	      subject to x_u + x_v ≥ 1   for each {u, v} in E
	                 0 ≤ x_u ≤ 1     for each u in V
	x* := LPSolve(P')                 # n variables, m + 2n constraints
	return { u : x*_u ≥ 1/2 }

VC_MaximalMatching(G):
	M := ∅;  R := ∅
	for each edge {u, v} in E:
		if u ∉ R and v ∉ R:           # both endpoints still free
			M := M ∪ {{u, v}}
			R := R ∪ {u, v}
	return R
```

### Running Time
- LP rounding: build $P'$ in $O(n + m)$, solve in polynomial time, round in $O(n)$
- Maximal matching: $O(n + m)$

---
## Proof (LP rounding)
### Strategy
> **Feasible**: an edge with both endpoints rounded to 0 would have $x^*_u + x^*_v < 1$.
> **Ratio**: the LP optimum is a **lower bound** on OPT (looser constraints), and rounding at most doubles each variable.
$$
|\hat R| \le 2 \cdot LP \le 2 \cdot OPT
$$

### (1) $\hat R$ is a vertex cover
Suppose $\{ u,v \} \in E$ with $u, v \notin \hat R$. Then $x^*_u < \tfrac12$ and $x^*_v < \tfrac12$, so $x^*_u + x^*_v < 1$, contradicting that $x^*$ is feasible. ∎

### (2) $|\hat R| \le 2|R|$, where $R$ is a minimum cover
Let $x$ be an optimal solution of the 0-1 LP $P$, so $|R| = \sum_u x_u$.
- $P'$ has the same objective but looser constraints, so $\sum_u x^*_u \le \sum_u x_u$.
- By the rounding rule, $\hat x_u \le 2x^*_u$ for every $u$ (if $\hat x_u = 1$ then $x^*_u \ge \tfrac12$).

$$
|\hat R| = \sum_u \hat x_u \le 2\sum_u x^*_u \le 2 \sum_u x_u = 2|R|
$$
∎

### Tightness
![image|650](https://notes-media.kthiha.com/Approximate-Vertex-Cover/5a12be2b62b6b284b56134d00fda0583.png)

On the 4-cycle, $x^* = (\tfrac12, \tfrac12, \tfrac12, \tfrac12)$ is optimal (summing the 4 edge constraints gives $2\sum x \ge 4$, so $\sum x \ge 2$). Rounding keeps all 4 nodes, while $OPT = 2$. So ratio 2 is the best this analysis can give.

---
## Proof (maximal matching)
### Strategy
> **Feasible**: an uncovered edge could be added to $M$, contradicting maximality.
> **Ratio**: $|M|$ is a **lower bound** on OPT, because matching edges are disjoint and each needs its own cover node.

### (1) $R$ is a vertex cover
Suppose $\{ u,v \}$ has $u, v \notin R$. Then neither endpoint is matched, so $M \cup \{ \{ u,v \} \}$ is still a matching, contradicting that $M$ is maximal. ∎

### (2) $|R| \le 2 \cdot OPT$
Any cover $R^*$ contains at least one endpoint of each edge of $M$. The edges of $M$ share no endpoints, so these are $|M|$ **distinct** nodes: $|M| \le |R^*|$. Therefore
$$
|R| = 2|M| \le 2|R^*|
$$
∎ The example above ($6 = 2 \cdot 3$) shows this is tight too.

---
## Notes
- The best known poly-time ratio is $2 - \Theta(1/\sqrt{\log n})$, barely better than 2.
- Approximating within $1.3606$ is NP-hard, so **no PTAS** exists unless vertex cover is in P.

---
## See Also
- [[Approximation Algorithms]]
- [[Approximate Set Cover]]
- [[Bipartite Vertex Cover]] (exact in bipartite graphs)
- [[Integer Linear Programming]]
