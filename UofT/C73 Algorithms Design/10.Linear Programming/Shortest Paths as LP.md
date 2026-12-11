# Shortest Paths as LP
The single-pair shortest path problem can be written as an LP in two ways: **SPLP1** (one variable per **node**, maximize) and **SPLP2** (one variable per **edge**, a min-cost flow).

![image|750](https://notes-media.kthiha.com/Shortest-Paths-as-LP/616c459ad1b150ddc12ef5d83ef7c9d4.png)

Dijkstra/Bellman-Ford are much faster. These reductions are here because they are instructive: the three possible LP outcomes line up neatly with the three graph situations.

---
## Formal Definition
> **Input**: directed $G = (V,E)$, weights $wt: E \to \mathbb{R}$ (negative allowed), nodes $s, t$.
> **Output**: a shortest $s \leadsto t$ path, or "none exists".

No shortest path exists if $(a)$ there is **no** $s \leadsto t$ path, or $(b)$ a path can go through a **negative-weight cycle**.

**Assumption**: every node other than $s, t$ lies on some $s \leadsto t$ path (other nodes are irrelevant and can be deleted). For SPLP2, also assume no edge enters $s$ or leaves $t$.

### SPLP1
- **Variables**: $x_u$ for each $u \in V$ (a **lower bound** on $\text{dist}(s,u)$)
- **Objective**: $\max\; x_t$
- **Constraints**:
	- $(1)$ $x_s = 0$
	- $(2)$ $x_v - x_u \le wt(u,v)$ for each $(u,v) \in E$ (triangle inequality)

### SPLP2
Treat $G$ as a flow network with **infinite** capacities, and edge weight = cost per unit of traffic.
- **Variables**: $x_e$ for each $e \in E$ (traffic on $e$)
- **Objective**: $\min \sum_e wt(e)\, x_e$
- **Constraints**:
	- $(1)$ $x_e \ge 0$
	- $(2)$ conservation at every $u \ne s, t$
	- $(3)$ $\sum_{e \in \text{out}(s)} x_e = 1$

---
## Main Idea
### SPLP1: why *maximize* a shortest path?
![image|700](https://notes-media.kthiha.com/Shortest-Paths-as-LP/c1c14f4e61d2420fcd7dcb2b6301ac34.png)

Each $x_u$ is only a *lower bound* on the distance, and the best lower bound is the distance itself. **String model** (for $w \ge 0$): edges are strings of length $wt(e)$. Pull $s$ and $t$ apart as far as possible: the shortest path goes **taut**, and other strings hang slack.

**Example** (diagram above): $x = (x_s, x_a, x_b, x_t) = (0, 2, 3, 5)$ is optimal, and the **tight** constraints $s \to a \to b \to t$ form the shortest path, of length 5.

### SPLP2: a unit of flow = a path
A simple path $p$ gives a binary flow ($1$ on $p$, $0$ elsewhere) of value 1 whose **cost = $wt(p)$**. So a shortest path is a min-cost unit flow.

But the LP optimum might be **fractional** (several paths mixed together):

![image|750](https://notes-media.kthiha.com/Shortest-Paths-as-LP/e2ad7b0f5e41d50b173c4653a8414849.png)

By flow decomposition, a fractional unit flow is a **weighted average** of paths (plus cycles), so it can never cost less than the shortest path.

### Outcomes line up
| Graph situation | SPLP1 | SPLP2 |
|---|---|---|
| negative cycle (and an $s \leadsto t$ path) | **infeasible** | **unbounded** |
| no $s \leadsto t$ path, no negative cycle | **unbounded** | **infeasible** |
| path exists, no negative cycle | optimum $=$ dist$(s,t)$ | optimum $=$ dist$(s,t)$ |

---
## Pseudocode
```python
ShortestPathViaSPLP1(G, wt, s, t):
	LP := variables x_u for u in V
	      maximize x_t
	      subject to x_s = 0
	                 x_v − x_u ≤ wt(u, v)   for all (u, v) in E
	result := LPSolve(LP)
	if result = INFEASIBLE: return "negative-weight cycle"
	if result = UNBOUNDED:  return "no s→t path"
	return x*_t                         # = dist(s, t)
```

---
## Proof (SPLP1)
### Strategy
> **Upper bound**: any feasible $x$ satisfies $x_t \le wt(p)$ for every path $p$ (chain constraint (2) along $p$).
> **Lower bound**: the true distances form a feasible solution.
> Together: optimum $=$ dist$(s,t)$. The infeasible/unbounded cases fall out of the same two lemmas.

### Lemma 6.3
If $p = u_1, \dots, u_k$ is a path and $x$ is feasible, then $x_{u_k} \le x_{u_1} + wt(p)$.

**Proof.** Apply (2) along the edges $(u_{k-1}, u_k), \dots, (u_1, u_2)$ and add them up (telescoping). ∎

### Lemma 6.4
If $G$ has no negative cycle, let $\hat x_u = \text{dist}(s,u)$ (and $\hat x_t$ = anything if $t$ is unreachable). Then $\hat x$ is feasible.

**Proof.** $\hat x_s = 0$. Constraint (2) is the triangle inequality $\text{dist}(s,v) \le \text{dist}(s,u) + wt(u,v)$. If $t$ is unreachable, $t$ has no in-edges (by the assumption), so nothing constrains $\hat x_t$. ∎

### Theorem 6.5
- **(a)** SPLP1 infeasible $\iff$ $G$ has a negative cycle.
	- $[\Leftarrow]$ Contrapositive: if $x$ is feasible and $c$ is a cycle through $u_1$, Lemma 6.3 gives $x_{u_1} \le x_{u_1} + wt(c)$, so $wt(c) \ge 0$.
	- $[\Rightarrow]$ Contrapositive of Lemma 6.4.
- **(b)** SPLP1 unbounded $\iff$ no negative cycle and no $s \leadsto t$ path.
	- $[\Leftarrow]$ $\hat x_t$ in Lemma 6.4 can be any number.
	- $[\Rightarrow]$ Feasible, so no negative cycle by (a). If there were a path $p$, Lemma 6.3 would give $x_t \le x_s + wt(p) = wt(p)$, so the LP would be bounded.
- **(c)** Path exists and no negative cycle $\Rightarrow$ optimum $=$ dist$(s,t)$. Let $\hat p$ be a shortest path.
	- $x^*_t \le wt(\hat p)$ by Lemma 6.3 and $x^*_s = 0$.
	- $x^*_t \ge \hat x_t = wt(\hat p)$, since $\hat x$ is feasible (Lemma 6.4) and $x^*$ is optimal. ∎

---
## Proof (SPLP2)
### Strategy
> Feasible solutions = **flows of value 1** (Lemma 6.6). Decompose such a flow into paths and cycles; with no negative cycle, its cost is an average of path lengths, hence $\ge$ the shortest (Lemma 6.7). A single shortest path achieves that bound.

### Lemma 6.7
If there is an $s \leadsto t$ path and no negative cycle, then every feasible $x$ has $F(x) = \sum_e wt(e) x_e \ge wt(\hat p)$.

**Proof.** By flow decomposition, $f_x = \sum_{p \in P} d_p f_p + \sum_{c \in C} d_c f_c$ with $\sum_p d_p = \mathcal{V}(f_x) = 1$. Then
$$
\begin{aligned}
F(x) &= \sum_{p \in P} d_p\, wt(p) + \sum_{c \in C} d_c\, wt(c) \\
&\ge \sum_{p \in P} d_p\, wt(p) && \text{(no negative cycle)}\\
&\ge \sum_{p \in P} d_p\, wt(\hat p) = wt(\hat p) && (\textstyle\sum d_p = 1)
\end{aligned}
$$
∎

### Theorem 6.8
- **(a)** SPLP2 infeasible $\iff$ no $s \leadsto t$ path. (A feasible flow of value 1 decomposes into at least one path. Conversely, any simple path gives a feasible 0/1 solution.)
- **(b)** SPLP2 unbounded $\iff$ path exists and there is a negative cycle $c$. $[\Leftarrow]$ Add $k$ extra units around $c$: still feasible, and the cost drops by $k \cdot |wt(c)|$ for any $k$. $[\Rightarrow]$ Otherwise Lemma 6.7 bounds the cost.
- **(c)** Otherwise the optimum $=$ dist$(s,t)$: $F(x^*) \ge wt(\hat p)$ by Lemma 6.7, and the 0/1 solution on $\hat p$ has cost exactly $wt(\hat p)$. ∎

---
## See Also
- [[Reductions to LP]]
- [[Bellman-Ford SSSP Algorithm]]
- [[Johnson Algorithm]] (also uses the constraints $x_v - x_u \le wt(u,v)$)
- [[Edge-Disjoint Paths]] (flow decomposition)
