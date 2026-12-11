# Johnson Algorithm

[[Johnson Algorithm|Johnson's algorithm]] solves all-pairs shortest paths with negative edges by reweighting every edge to be $\geq 0$, then running [[Dijkstra]] from every node. It beats [[Floyd-Warshall]] on **sparse** graphs.

![image|400](https://notes-media.kthiha.com/Johnson-Algorithm/3345123194586bdfec970e29bea6a510.png)

---

## Formal Definition

> **Input**: Directed graph $G=(V,E)$, weights $wt: E \to \mathbb{Z}$ (may be negative).  
> **Output**: `"negative-weight cycle"` if $G$ has one, otherwise $\Delta(u,v) =$ weight of a shortest $u \to v$ path, $\forall u,v \in V$.

### Goal of Reweighting

Find new weights $\hat{wt}$ such that

- $(a)$ $\hat{wt}(e) \geq 0$ for every edge, so [[Dijkstra]] works, and
- $(b)$ shortest paths are preserved: a shortest path under $\hat{wt}$ is a shortest path under $wt$.

---

## Main Idea

### Why not just add a constant?

![image|500](https://notes-media.kthiha.com/Johnson-Algorithm/a1bc4f07f7de93027a1283b99ef403f0.png)

Adding $c$ to every edge adds $c \times (\text{no. of edges})$ to a path. Paths with many edges get punished more, so $(b)$ breaks.

---

### Node Potentials

Give each node a number $x_{u}$ and set $$ \hat{wt}(u,v) = wt(u,v) + x_{u} - x_{v} $$

![image|500](https://notes-media.kthiha.com/Johnson-Algorithm/09df1b4100cc9d46da9647a76bb1ce05.png)

For any path $p = u_{1}, u_{2}, \dots, u_{k}$ the middle terms cancel (telescoping sum): $$ \begin{align} \hat{wt}(p) = & \ \hat{wt}(u_{1}, u_{2}) + \dots + \hat{wt}(u_{k-1}, u_{k}) \\[6pt] = & \ wt(u_{1}, u_{2}) + x_{u_{1}} - x_{u_{2}} \\[6pt] & \ + wt(u_{2}, u_{3}) + x_{u_{2}} - x_{u_{3}} \\[6pt] & \quad \quad \quad \quad \quad \vdots \\[6pt] & \ + wt(u_{k-1}, u_{k}) + x_{u_{k-1}} - x_{u_{k}} \\[6pt] = & \ wt(p) + x_{u_{1}} - x_{u_{k}} \end{align} $$

> Every $u_{1} \to u_{k}$ path shifts by the **same** amount $x_{u_{1}} - x_{u_{k}}$. So the shortest one stays shortest. That gives $(b)$ **for any choice of $x$**.

---

### Choosing x for (a)

We need, for every edge $(u,v) \in E$: $$ \begin{align} \hat{wt}(u,v) = & \ wt(u,v) + x_{u} - x_{v} \geq 0 \\[6pt] \iff & \ x_{v} - x_{u} \leq wt(u,v) \end{align} $$ One such inequality per edge. Together they are the **difference constraints** associated with $G$ and $wt$.

> **Key insight**: $x_{v} \leq x_{u} + wt(u,v)$ is exactly the **triangle inequality** for shortest-path distances: $\delta(v) \leq \delta(u) + wt(u,v)$. So just let $x_{u}$ be shortest distances from some source that reaches every node.

**Building that source**: Add a new node $s$ with a $0$-weight edge to every node. Call the result $G_{s}$: $$ \begin{align} &V_{s} = V \cup \{ s \}, \qquad E_{s} = E \cup \{ (s,u): u \in V \} \\[6pt] &wt_{s}(u,v) = \begin{cases} 0 & \text{, if } u=s \\[6pt] wt(u,v) & \text{, otherwise} \end{cases} \end{align} $$

- Every node is reachable from $s$, so every $x_{u}$ is finite.
- No edge enters $s$, so adding $s$ creates **no new cycles**.

Run [[Bellman-Ford SSSP Algorithm|Bellman-Ford]] on $G_{s}$ from $s$ (it handles the negative edges) and set $x_{u} = \delta_{s}(u)$.

---

### Converting Back

Dijkstra gives $\hat{\delta}(u,v)$ under $\hat{wt}$. Undo the shift: $$ \Delta(u,v) = \hat{\delta}(u,v) - x_{u} + x_{v} $$

---

## Example

![image|400](https://notes-media.kthiha.com/Johnson-Algorithm/406fc3096711198c30713e415b66f1d7.png)

**Difference constraints** (one per edge):

- $x_{B} - x_{A} \leq -4$
- $x_{C} - x_{A} \leq -2$
- $x_{C} - x_{B} \leq 1$
- $x_{D} - x_{C} \leq 1$
- $x_{A} - x_{D} \leq 3$

**Bellman-Ford from $s$** gives $x_{A} = 0$, $x_{B} = -4$, $x_{C} = -3$, $x_{D} = -2$. (e.g. $x_{C} = \min(0, \ x_{A} - 2, \ x_{B} + 1) = \min(0, -2, -3) = -3$)

**Reweighted edges**: $\hat{wt}(u,v) = wt(u,v) + x_{u} - x_{v}$

|Edge|$wt$|$+x_{u}$|$-x_{v}$|$\hat{wt}$|
|:-:|:-:|:-:|:-:|:-:|
|$A \to B$|$-4$|$0$|$+4$|$0$|
|$A \to C$|$-2$|$0$|$+3$|$1$|
|$B \to C$|$1$|$-4$|$+3$|$0$|
|$C \to D$|$1$|$-3$|$+2$|$0$|
|$D \to A$|$3$|$-2$|$0$|$1$|

All $\geq 0$, so Dijkstra can run from each node.

**Undo check**: $\hat{\delta}(A,C) = 0$ via $A\to B\to C$. So $\Delta(A,C) = 0 - x_{A} + x_{C} = 0 - 0 - 3 = -3$. Matches $-4 + 1 = -3$ in the original graph ✓

---

## Pseudocode

```python
Johnson(G, wt):
	construct G_s and wt_s from G and wt
	r := BellmanFord(G_s, s, wt_s)
	if r = "negative-weight cycle", then:
		return r
	else:                                    # r(u) = shortest s→u weight
		for each node u of G, do:
			x*_u := r(u)
		for each edge (u,v) of G, do:
			ŵt(u,v) := wt(u,v) + x*_u - x*_v
		for each node u of G, do:
			δ̂ := Dijkstra(G, u, ŵt)          # δ̂(v) = shortest u→v under ŵt
			for each node v of G, do:
				Δ(u,v) := δ̂(v) - x*_u + x*_v
		return Δ
```

---

### Running Time

- Bellman-Ford on $G_{s}$: $\Theta(mn)$
- Reweighting: $\Theta(m+n)$
- $n$ runs of Dijkstra: $n \cdot \Theta((m+n) \log n)$ (this dominates)

$$ \text{Running Time} = \Theta\big((m+n) \ n \log n\big) $$ For sparse graphs (e.g. $m = O(n \log n)$) this beats [[Floyd-Warshall]]'s $\Theta(n^{3})$.

---

## Proof

### Strategy

> **Two claims.** $(1)$ Reweighting preserves shortest paths, for **any** $x$. (Telescoping, shown [[#Node Potentials|above]].) $(2)$ Theorem 4.10: the constraints are satisfiable $\iff$ no negative cycle, and $x_{u} = \delta_{s}(u)$ satisfies them.

---

### Theorem 4.10

> $(a)$ If the difference constraints associated with $G$ and $wt$ are satisfiable, then $G$ has no negative-weight cycles. $(b)$ If $G$ has no negative-weight cycle, then taking $x_{u} = \text{weight of a shortest } s\to u \text{ path in } G_{s}$, $\forall u \in V$, satisfies the difference constraints.

---

#### Proof-(a)

**Strategy**: Add up the constraints around a cycle. The left side telescopes to $0$.

Let $C = u_{1}, u_{2}, \dots, u_{k}, u_{1}$ be any cycle and $x^{*}$ satisfy the constraints: $$ \begin{align} x^{*}_{u_{2}} - x^{*}_{u_{1}} &\leq wt(u_{1}, u_{2}) \\[6pt] x^{*}_{u_{3}} - x^{*}_{u_{2}} &\leq wt(u_{2}, u_{3}) \\[6pt] &\ \ \ \vdots \\[6pt] x^{*}_{u_{1}} - x^{*}_{u_{k}} &\leq wt(u_{k}, u_{1}) \\[6pt] \hline 0 &\leq wt(C) \end{align} $$ So every cycle has weight $\geq 0$.

---

#### Proof-(b)

**Strategy**: The constraint is the triangle inequality.

- $G_{s}$ has no negative cycle: no edge enters $s$, so any cycle in $G_{s}$ is also in $G$.
- Every node is reachable from $s$, so $x^{*}_{w} = \delta_{s}(w)$ is well-defined and finite.
- For any edge $(u,v)$: going to $u$ optimally, then taking $(u,v)$, is **a** path to $v$. So $$ x^{*}_{v} \leq x^{*}_{u} + wt(u,v) \iff x^{*}_{v} - x^{*}_{u} \leq wt(u,v) $$

---

### Putting It Together

- Bellman-Ford says "negative cycle" $\iff$ $G_{s}$ has one $\iff$ $G$ has one. ✓
- Otherwise, by $(b)$, $\hat{wt} \geq 0$, so Dijkstra is correct on $\hat{wt}$.
- By $(1)$, shortest paths under $\hat{wt}$ are shortest under $wt$, shifted by exactly $x_{u} - x_{v}$. Undoing the shift gives $\Delta$. ✓

> **Bonus**: [[Bellman-Ford SSSP Algorithm|Bellman-Ford]] on $G_{s}$ is a general way to **solve any system of difference constraints**.

---

## See Also

- [[Bellman-Ford SSSP Algorithm]]
- [[Dijkstra]]
- [[Floyd-Warshall]]