# Bipartite Matching
[[UofT/C73 Algorithms Design/9.Flow/Bipartite Matching|Maximum bipartite matching]] pairs up as many nodes on the left with nodes on the right as possible, using each node at most once. We solve it by reducing to [[Maximum Flow Problem|max flow]].

![image|450](https://notes-media.kthiha.com/Bipartite-Matching/bb7314a87bca8b61bba58e8657f83b66.png)

Think: jobs ↔ workers, students ↔ projects. Each person gets at most one partner.

---
## Formal Definition
### Bipartite Graph
An undirected graph $G = (\{ X,Y \}, E)$ whose nodes split into $X$ and $Y$ so that **every edge goes between $X$ and $Y$**.
> $G$ is bipartite $\iff$ it has no odd cycle. This can be checked in $O(n+m)$ with BFS.

### Matching
A **matching** is a set of edges $M \subseteq E$ with **no shared endpoints**:
$$
\forall e \neq e' \in M, \quad e \cap e' = \emptyset
$$
A **maximum matching** is a matching with the largest $|M|$.

> **Input**: Bipartite graph $G = (\{ X,Y \}, E)$.
> **Output**: A maximum matching of $G$.

---
## Main Idea
### The Reduction
Build a flow network where **one unit of flow = one matched pair**.

![image|550](https://notes-media.kthiha.com/Bipartite-Matching/8a3f39e39fb856234d0414efb2c3d0cc.png)

**Definition 5.11**: The flow network $\mathcal{F} = (G', s, t, c)$ that corresponds to $G$:
- add new nodes $s$ and $t$
- edges: $s \to x$ for every $x \in X$, then $x \to y$ for every $\{ x,y \} \in E$, then $y \to t$ for every $y \in Y$
- $c(e) = 1$ for **every** edge

### Why capacity 1 works
- Only 1 unit can enter $x$ (from $s$), so $x$ can send flow along at most one edge. **$x$ is matched at most once.**
- Only 1 unit can leave $y$ (to $t$), so $y$ can receive along at most one edge. **$y$ is matched at most once.**

![image|650](https://notes-media.kthiha.com/Bipartite-Matching/fcb96a4939e43e40401c439fab224df7.png)

Ford-Fulkerson returns an **integral** max flow (all capacities are integers), so every edge carries 0 or 1. The middle edges carrying 1 are the matching.

---
## Pseudocode
```python
BipartiteMaxMatching(G):            # G = ({X, Y}, E)
	F := the flow network that corresponds to G
	f := FordFulkerson(F)              # integral max flow
	M := { {x,y} : x ∈ X, y ∈ Y, and f(x,y) = 1 }
	return M
```

### Running Time
- Build $\mathcal{F}$: $O(m+n)$
- Ford-Fulkerson: $O(mC)$ with $C = \sum_{\text{out}(s)} c = |X| \leq n$, so $O(mn)$
- Read off $M$: $O(m)$

$$
\text{Running Time} = O(mn)
$$

> **Faster**: Hopcroft-Karp does $O(m\sqrt{ n })$.
> **General (non-bipartite) graphs**: still polynomial (Edmonds' algorithm), but not via flow.

---
## Proof
### Strategy
> Show a two-way correspondence: **integral flows ↔ matchings, with the same size**.
> - Flow → matching of size $\mathcal{V}(f)$, so the algorithm's $M$ is a matching.
> - Matching → flow of value $|M|$, so no matching can beat the max flow.

### Theorem 5.12
Let $\mathcal{F}$ be the flow network for bipartite $G$.
- $(a)$ For any integral flow $f$, the set $M_{f} = \{ \{ x,y \} : x \in X, y \in Y, f(x,y) = 1 \}$ is a matching of size $\mathcal{V}(f)$.
- $(b)$ For any matching $M$, the function
$$
f_{M}(e) = \begin{cases}
1, & \text{if e is on a path } s\to x\to y \to t \text{ with } \{ x,y \} \in M \\[6pt]
0, & \text{otherwise}
\end{cases}
$$
is a flow of value $|M|$.

---
### Proof of (a)
**$M_f$ is a matching**: Suppose $\{ x,y \}, \{ x,y' \} \in M_{f}$ with $y \neq y'$.

![image|450](https://notes-media.kthiha.com/Bipartite-Matching/b0007917be4f0783777cee383161ad56.png)

Then 2 units leave $x$ but at most 1 enters it, which breaks conservation. The same argument works for $y$.

**Size**: Use the cut $S = \{ s \} \cup X$, $T = Y \cup \{ t \}$ with Theorem 5.1. The only edges crossing it are $X \to Y$ edges, and nothing goes $T \to S$:
$$
\begin{aligned}
\mathcal{V}(f) &= \sum_{e \,\in\, \text{out}(S) \,\cap\, \text{in}(T)} f(e) \;-\; \underbrace{\sum_{e \,\in\, \text{out}(T) \,\cap\, \text{in}(S)} f(e)}_{0 \text{ (no such edges)}} \\
&= |M_f|
\end{aligned}
$$

### Proof of (b)
- **Capacity**: $f_{M}(e) \in \{ 0,1 \}$ ✓
- **Conservation at $x$**: if $x$ is matched, exactly one path $s,x,y,t$ uses it, so in $= 1 =$ out. If $x$ is unmatched, in $= 0 =$ out. (Same for $y$.)
- **Value**: same cut as in (a), so $\mathcal{V}(f_{M}) = |M|$.

### Putting It Together
- By (a), the output $M$ is a matching with $|M| = \mathcal{V}(f)$.
- Suppose a bigger matching $M'$ existed. By (b), it would give a flow of value $|M'| > \mathcal{V}(f)$, contradicting that $f$ is a max flow. ∎

> **Lecture summary**: By (a), $|M| = \mathcal{V}(f)$. By (b), there is no matching $M'$ with $|M'| > \mathcal{V}(f)$.

![image|700](https://notes-media.kthiha.com/Flow-Network/9520a3782d3914dd0ed06952f84bfe8b.png)

---
## See Also
- [[Maximum Flow Problem]]
- [[Ford-Fulkerson Algorithm]]
- [[Bipartite Vertex Cover]]
- [[Hall's Theorem]]
