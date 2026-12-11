# Dijkstra Algorithm
[[Dijkstra|Dijkstra's algorithm]] finds the shortest path from one starting node to every other node in a graph with non-negative edge weights.

![image|650](https://notes-media.kthiha.com/Dijkstra/6c7c9c692918adab610d4775a7ba4a67.png)

It is **greedy**: it repeatedly finalizes the closest node that isn't finished yet. Mapping apps (e.g. Google Maps) are built on it, with extras like A* search and bidirectional search.

---
## Formal Definition
> **Input**: directed graph $G = (V,E)$, source $s \in V$, weights $wt: E \to \mathbb{R}$ with **$wt(e) \ge 0$ for all $e$**.
> **Output**: $\delta(v)$ for every $v \in V$, where $\delta(v)$ = weight of a shortest $s \to v$ path ($\infty$ if none). With predecessors $p(v)$, this also gives the shortest-path tree.

### R-path
For a set of nodes $R$, an **$R$-path to $v$** is an $s \to v$ path in which **every node except possibly the last** is in $R$.
> If $R = \emptyset$, the only $R$-path is the single node $s$, with weight $0$.

---
### Properties of Quantities being Computed
Set of nodes $R$ and $d(v),$ $\forall v \in V$ $s.t.$
$$
\forall v \in V, d(v) = \begin{cases}
\text{min weight of } s\to v \text{ path in which all nodes} \neq v  
\text{ are in } R , \ \text{ if such a path exists}
\\[6pt]
\infty , \ \text{otherwise}
\end{cases}
$$
 $$
\forall v \in R, d(v) = \delta(v)
$$

- The first property (textbook 4.6) means $d(v) \ge \delta(v)$ always: **$d$ is an upper bound**.
- The second (4.7) means that for nodes in $R$, the bound is **exact**.
- When $R = V$, every $d(v) = \delta(v)$, so we are done.

---
## Main Idea
![image|750](https://notes-media.kthiha.com/Dijkstra/31a357d07a7a66556068cfd4911f7ea5.png)

- $R$ = the **explored** region, whose distances are final.
- Each iteration:
	1. pick the node $u \notin R$ with the **smallest $d(u)$**, and add it to $R$
	2. **relax** each edge $(u, v)$: going through $u$ might give $v$ a shorter $R$-path
- Each step allows more $R$-paths, so the restriction "stay inside $R$" is gradually **relaxed** until it disappears ($R = V$). Bellman-Ford and Floyd-Warshall are also relaxation algorithms.

> **Why is the closest node safe to finalize?** Any other route to it must leave $R$ through some frontier node $y$ that is already at least as far away, and the rest of that route can't make it shorter, because weights are $\ge 0$. This is exactly [[#Proof of Claim-5|Claim-5]].

---
## Pseudocode
```python
Dijkstra(G, s, wt):
	# Initialization
	R := ∅
	d(s) := 0
	p(s) := NULL 
	for each node v != s, do:
		d(v) := ∞

	# Looping
	while R != V, do:
		u := node not in R s.t. d(u) is minimum
		R := R U {u}
		
		for each v s.t. (u, v) ∈ E, do:
			if d(v) > d(u) + wt(u, v), then:
				d(v) := d(u) + wt(u, v)
				p(v) := u
	return d
```

---
## Example
Start at $A$. Each node shows its current $d$ value.

![image|1000](https://notes-media.kthiha.com/Dijkstra/69dd22a927a5b5930d48bf58f6b7d2d8.png)

| iter | add to $R$ | $d(A)$ | $d(B)$ | $d(C)$ | $d(D)$ | $d(E)$ |
|---|---|---|---|---|---|---|
| 0 | – | 0 | ∞ | ∞ | ∞ | ∞ |
| 1 | $A$ | 0 | 4 | **2** | ∞ | ∞ |
| 2 | $C$ | 0 | **3** | 2 | 10 | 12 |
| 3 | $B$ | 0 | 3 | 2 | **8** | 12 |
| 4 | $D$ | 0 | 3 | 2 | 8 | **10** |
| 5 | $E$ | 0 | 3 | 2 | 8 | 10 |

Things to notice:
- $d(B)$ drops $4 \to 3$: the path $A \to C \to B$ beats the direct edge.
- $d(D)$ drops $10 \to 8$ and $d(E)$ drops $12 \to 10$ as better $R$-paths appear.
- Each node's $d$ **never changes after it joins $R$**.
- The predecessors $p$ give the tree $A \to C \to B \to D \to E$.

---
## Running Time
Note that for a graph $G=(V, \ E)$, we have $n=|V|$ and $m=|E|$.

### Naive Implementation
> **Naive Implementation**
> 
> Uses array to store $d(\cdot)$
> Time Complexity: $O(n^{2})$

There are $n$ iterations, and each scans the array in $O(n)$ to find the minimum and update neighbours.

### Sophisticated Implementation
> Uses the [[Extract-Min Fibonacci Heap|min-heap]].
> We then have $n$ `Extract_Min()` operations and $m$ `Change_Key()` operations.

$$
\underbrace{O(n)}_{\text{init}} + \underbrace{O \big((m + n) \log n \big)}
_{\text{while loop}}
= O \big( (m + n) \log n \big)
$$

> If every node is reachable from $s$, then $m \ge n - 1$, so this is $O(m \log n)$.
> **Dense** graphs ($m = \Theta(n^2)$): the **array** version is faster. **Sparse** graphs ($m = O(n)$ or $O(n \log n)$): the **heap** version is much faster.

---
## Proof
### Strategy
> Show that **when $u$ joins $R$, $d(u) = \delta(u)$** (Claim-5), by complete induction on the iteration. Claims 1–4 are the tools:
> - $d$ only goes down (1), and doesn't change in the iteration a node is added (2).
> - A finite $d$ is always the weight of a real path, so $d \ge \delta$ (3).
> - $d = \infty$ at insertion really means unreachable (4).
>
> Then $d \le \delta$ comes from following a shortest path to where it first leaves $R$.

**Notation**: $X_i$ = value of $X$ at the end of iteration $i$ ($X_0$ = just before the loop).

### Claims
> **Claim-1**: If $i \leq j \implies d_{i}(v) \geq d_{j}(v)$
> **Claim-2**: $u \in R_{i} - R_{i-1} \implies d_{i}(u) = d_{i-1}(u)$
> **Claim-3**: At end of iteration $i$, if $d_{i}(v) = k \neq \infty$, $\exists$ $s\to v$ $R_{i}$-path with $wt=k$
> **Claim-4**: If $d(u) = \infty$ when $u$ is added to $R$, then $\not\exists s \to u$  path.
> **Claim-5**: $u \in R_{i} - R_{i-1} \implies d_{i}(u) = \delta(u)$. 
> At the end of the loop, $d(u) = \delta(u) \ \forall u \in R$.

---
### Proof of Claims 1–3
- **Claim-1** (Lemma 4.1): after initialization, $d(v)$ only changes in the `if`, where it is set to something **smaller**.
- **Claim-2** (Lemma 4.2): if $d(u)$ changed in the iteration that adds $u$, then $(u,u)$ would be an edge with $d(u) + wt(u,u) < d(u)$, i.e. $wt(u,u) < 0$. That's impossible, since **weights are $\ge 0$**.
- **Claim-3** (Lemma 4.3), by induction on $i$:
	- **Base**: $R_0 = \emptyset$, and $d_0(s) = 0$ is the weight of the $R_0$-path consisting of just $s$.
	- **Step**: let $u$ be added in iteration $i$. If $d(v)$ didn't change, use the IH. If it changed, then $d_i(v) = d_{i-1}(u) + wt(u,v)$. By the IH there is an $R_{i-1}$-path $p$ to $u$ of weight $d_{i-1}(u)$, and $p$ followed by $(u,v)$ is an $R_i$-path to $v$ of weight $d_i(v)$. ∎

> Consequence of Claim-3: whenever $d(v) \ne \infty$, $d(v) \ge \delta(v)$.

---
### Proof of Claim-4
> **Contradiction**
> For the sake of contradiction, suppose the claim is false.
> Which is to say $\exists u \in R_{i} - R_{i-1}$ $s.t.$ $d_{i}(u) = \infty$ but $\exists (s\to u)$ path.
> 
> **WLOG**: Let $i$ be the earliest iteration when this happens.
> Then, $i > 1$ (since in iter-$1$, $s$ is added to $R$ and $d_{1}(s) = 0 \neq \infty$)

$$
\underbrace{s}_{s \in R}
$$

![image|750](https://notes-media.kthiha.com/Dijkstra/ceb2bd13465c599fb7b9b83d8ae752ed.png)

> So $s \in R_{i-1}$ but $u \notin R_{i-1}$. The $s \to u$ path therefore has an edge $(x, y)$ with $x \in R_{i-1}$ and $y \notin R_{i-1}$.
> - Let $j < i$ be the iteration in which $x$ was added to $R$. Since $i$ is the **earliest** violation and there is an $s \to x$ path, $d_j(x) \ne \infty$.
> - So in iteration $j$ the `if` on edge $(x,y)$ gives $d_j(y) \le d_j(x) + wt(x,y) \ne \infty$.
> - By Claim-1, $d_{i-1}(y) \le d_j(y) \ne \infty$.
>
> Now $y \notin R_{i-1}$ and $d_{i-1}(y) < \infty = d_{i-1}(u)$, so in iteration $i$ the algorithm would **not** pick $u$ as the minimum. Contradiction. ∎

---
### Proof of Claim-5
> **Proof by complete induction on $i$**
> Suppose claim holds for all $j < i$.
> Let $u$ be the node added to $R$ in iter $i$.

> **Base Case**
> We have $i=1$, which implies that $u=s$, and $d_1(s) = 0 = \delta(s)$.

> **Induction Step**
> For $i > 1$ if $d_{i}(u) = \infty$, then we are done by [[#Proof of Claim-4|Claim-4]]
> Thus, assume $d_{i}(u) \neq \infty$.
> 
> By [[#Claims|Claim-3]], we get that $d_{i}(u) \geq \delta(u)$.
> We have yet to show that $d_{i}(u) \leq \delta(u)$.

![image|400](https://notes-media.kthiha.com/Dijkstra/4b4343d005e20054b798f85e378e9c1e.png)

![image|800](https://notes-media.kthiha.com/Dijkstra/53f2fd6507de70685be8f204221429c7.png)

> Let $P$ be a shortest $s \to u$ path. Since $s \in R_{i-1}$ and $u \notin R_{i-1}$, $P$ has an edge $(x, y)$ with $x \in R_{i-1}$, $y \notin R_{i-1}$ (possibly $y = u$).
> Let $j$ be the iteration no. when $x$ was added to $R$.
> This implies that $j \leq i -1$.

$$
\begin{align}
d_{i}(u)
&= d_{i-1}(u) & & \text{[by Claim-2]} \\[6pt]
&\leq d_{i-1}(y) & & \text{[by algorithm]} \\[6pt]
&\leq d_{j}(y) & & \text{[by Claim-1]} \\[6pt]
&\leq d_{j}(x) + wt(x,y) & & \text{[by Claim-1,2 \& algorithm]} \\[6pt]
&\leq \delta(x) + wt(x,y) & & \text{[by Induction Hypothesis]} \\[6pt]
&= wt(\text{prefix of } P \text{ up to x}) + wt(x,y) 
& & \text{[by optimality substructure path]} \\[6pt]
&\leq wt(P) & & [\text{because  weight(e) >= 0} ]\\[6pt]
&= \delta(u)
\end{align}
$$

> Hence, we get that at the end of the algorithm, $d(u) = \delta(u)$ $\forall u \in R$.

### Theorem 4.6 (Putting It Together)
When the algorithm terminates, $d(u) = \delta(u)$ for every $u$:
- by Claim-5, $d(u) = \delta(u)$ when $u$ joins $R$
- afterwards it can't increase (Claim-1), and it can't drop below $\delta(u)$ (Claim-3) ∎

> **Where we used $wt \ge 0$**: Claim-2, and the step "prefix + $wt(x,y)$ $\le wt(P)$" in Claim-5.

---
## Dijkstra doesn't work with negative edges
Consider the following example.

![image|300](https://notes-media.kthiha.com/Dijkstra/6732e7430c92dbb4d98c4ae0dd190d05.png)

The optimal path is `A->B->C->D`, but [[Dijkstra|Dijkstra algorithm]] would only find `A->C->D`.

Another example (textbook Fig. 4.4):

![image|750](https://notes-media.kthiha.com/Dijkstra/773af71768eb001acbf79494e9d77fb0.png)

| iter | add to $R$ | $d(A)$ | $d(B)$ | $d(C)$ | $d(D)$ |
|---|---|---|---|---|---|
| 0 | – | 0 | ∞ | ∞ | ∞ |
| 1 | $A$ | 0 | 2 | 3 | ∞ |
| 2 | $B$ | 0 | 2 | 3 | 4 |
| 3 | $C$ | 0 | **0** | 3 | 4 |
| 4 | $D$ | 0 | 0 | 3 | **4** ✗ |

$d(B)$ is corrected one iteration too late, and $D$ never finds out. With negative weights, use [[Bellman-Ford SSSP Algorithm|Bellman-Ford]] (or [[Johnson Algorithm|Johnson]] for all pairs).

---
## See Also
- [[Bellman-Ford SSSP Algorithm]]
- [[Floyd-Warshall]]
- [[Johnson Algorithm]] (runs Dijkstra from every node after reweighting)
- [[Shortest Paths as LP]]
- [[Greedy Algorithm]]
