# Bipartite Vertex Cover (König's Theorem)
A [[Bipartite Vertex Cover|vertex cover]] is a set of nodes that touches every edge. In **bipartite** graphs, the smallest cover has exactly the same size as the largest matching (König's Theorem), and max flow finds it.

![image|450](https://notes-media.kthiha.com/Bipartite-Vertex-Cover/37607170d18e2fe588026352793c5803.png)

Min vertex cover is **NP-hard** in general graphs, but easy in bipartite ones.

---
## Formal Definition
### Vertex Cover
A **vertex cover** of an undirected graph $G = (V,E)$ is a set $R \subseteq V$ such that
$$
\forall \{ u,v \} \in E, \quad u \in R \ \text{ or } \ v \in R
$$
A **minimum vertex cover** is one with the smallest $|R|$.

> **Input**: Bipartite graph $G = (\{ X,Y \}, E)$.
> **Output**: A minimum vertex cover of $G$.

---
## Main Idea
### Weak duality (Lemma 5.13): matching ≤ cover
For **any** graph, any matching $M$, and any vertex cover $R$:
$$
|M| \leq |R|
$$

![image|600](https://notes-media.kthiha.com/Bipartite-Vertex-Cover/eba9f7589d5fafd65781f6e7cd43ec75.png)

Each matched edge needs a cover node, and matched edges share no endpoints, so those cover nodes are all different (pigeonhole).

> Same shape as "flow ≤ cut". So if we ever find $|M| = |R|$, **both** are optimal.

### König's Theorem (5.14)
> In any **bipartite** graph, max matching size $=$ min vertex cover size.

### How to find R
1. Run max flow on the [[UofT/C73 Algorithms Design/9.Flow/Bipartite Matching|matching network]].
2. In the final residual graph, let $S$ = nodes reachable from $s$ and $T$ = the rest.
3. Take
$$
R = (X \cap T) \cup (Y \cap S)
$$

> **Memory trick**: take the X-nodes that **can't** be reached and the Y-nodes that **can**.

---
## Example
Same graph as in [[UofT/C73 Algorithms Design/9.Flow/Bipartite Matching]]. Max flow matches $a$–$f$, $b$–$e$, $d$–$g$.

![image|600](https://notes-media.kthiha.com/Bipartite-Vertex-Cover/f53f893705079126a4c454c490af1c1b.png)

- From $s$: only $s \to c$ is unused, so reach $c$.
- From $c$: $c \to e$ is unused, so reach $e$.
- From $e$: $e \to t$ is full; the backward edge $e \to b$ reaches $b$.
- From $b$: only the backward edge to $s$. Stop.

$S = \{ s, b, c, e \}$, so $R = \{ a,d \} \cup \{ e \} = \{ a,d,e \}$ and $|R| = 3 = |M|$ ✓

---
## Pseudocode
```python
BipartiteMinVC(G):                 # G = ({X, Y}, E)
	F := the flow network that corresponds to G
	f := FordFulkerson(F)
	F_f := residual graph of f
	S := { u : u reachable from s in F_f }    # BFS/DFS
	T := all other nodes
	return (X ∩ T) ∪ (Y ∩ S)
```

### Running Time
$O(mn)$ for FF, plus $O(m+n)$ for the search, so $O(mn)$ in total.

---
## Proof
### Strategy
> Show $R$ is a **cover** and $|R| = c(S,T)$. Then
> $|R| = c(S,T) = \mathcal{V}(f) = |M|$, and weak duality says both are optimal.

![image|600](https://notes-media.kthiha.com/Bipartite-Vertex-Cover/cd4cba6b6f7d2d79f002eb86c5ed9147.png)

---
### Key Fact (5.5)
With capacity 1 and an integral flow, residual edges tell you the flow exactly:
- forward edge $(u,v)$ in $G_{f}$ $\iff$ $f(u,v) = 0$
- backward edge in $G_{f}$ $\iff$ $f(u,v) = 1$

### Claim 5.14.1: No edge from X∩S to Y∩T
Suppose $x \in X \cap S$, $y \in Y \cap T$, and $(x,y)$ is an edge.
- If $f(x,y) = 0$: the forward edge $x \to y$ is in $G_{f}$ and $x$ is reachable, so $y$ is reachable. Contradiction.
- So $f(x,y) = 1$. Now look at how $s$ reaches $x$ in $G_{f}$:
	- **Case 1: directly, $s \to x$.** Then $s \to x$ is a forward edge, so $f(s,x) = 0$. But $x$ sends 1 to $y$: out $\geq 1 >$ in $= 0$. Conservation broken.
	- **Case 2: via $\dots, y_k, x$.** The edge $y_k \to x$ is backward, so $f(x, y_k) = 1$ with $y_k \neq y$ (because $y_k \in S$). Then $x$ sends $\geq 2$ but receives $\leq 1$. Conservation broken.

> **Lecture version**: Case-1 ($p = s,x$ forward ⇒ $f(s,x)=0$) and Case-2 ($p = s, x_1, y_1, \dots, y_k, x$ ⇒ out of $x \geq 2$, into $x \leq 1$) both violate conservation at $x$.

### R is a cover
Every edge goes $X \to Y$. The only kind that could miss $R$ goes $X \cap S \to Y \cap T$, and the Claim says none exist.

### |R| = c(S,T)
By the Claim, the only edges crossing $S \to T$ are:
- $s \to x$ with $x \in X \cap T$ (one per such $x$)
- $y \to t$ with $y \in Y \cap S$ (one per such $y$)

Each has capacity 1, so $c(S,T) = |X \cap T| + |Y \cap S| = |R|$.

### Finish
$|R| = c(S,T) = \mathcal{V}(f) = |M|$ (max-flow min-cut + Theorem 5.12). By weak duality, $R$ is a minimum cover. ∎

---
## See Also
- [[UofT/C73 Algorithms Design/9.Flow/Bipartite Matching]]
- [[Hall's Theorem]]
- [[Max-Flow Min-Cut Theorem]]
