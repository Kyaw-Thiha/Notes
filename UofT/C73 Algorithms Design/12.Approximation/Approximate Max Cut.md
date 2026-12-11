# Approximate Max Cut
Split a graph's nodes into two sides to cut **as many edges as possible**. **Local search** (move any node that has more neighbours on its own side) always stops at a cut with **at least half** the optimum.

![image|700](https://notes-media.kthiha.com/Approximate-Max-Cut/e011ca5fc9c21e3de1331182c7d4c240.png)

Compare: **min** cut is easy (via [[Max-Flow Min-Cut Theorem|max flow]]); **max** cut is NP-hard.

---
## Formal Definition
A **cut** of undirected $G = (V,E)$ is a pair $(X, Y)$ of non-empty disjoint sets with $X \cup Y = V$.
$$
cross(X,Y) = \{ \{ x,y \} \in E : x \in X,\ y \in Y \}
$$

> **Input**: undirected graph $G = (V, E)$.
> **Output**: a cut $(X,Y)$ maximizing $|cross(X,Y)|$.

### Local search (general paradigm)
```text
start with some feasible solution S
while some feasible S′ "near" S is better: S := S′
return S
```
It may stop at a **local** optimum that isn't global. Here, "near" means **moving one node** to the other side.

---
## Main Idea
Moving $u$ to the other side turns its same-side edges into cross edges and vice versa. So the move **helps iff $u$ has more neighbours on its own side** than on the other.

![image|1000](https://notes-media.kthiha.com/Approximate-Max-Cut/14a4e7c180e7f6e846510684f0274f8f.png)

- Panel ①→②: one move reaches the global max.
- Panel ③: a **stuck** local max with $2 = \frac12 \cdot 4$, which shows the ratio $\frac12$ is **tight**.

### Notation for the proof
For node $u$: $n_u$ = number of neighbours, $n_u^s$ = neighbours on **same** side, $n_u^o$ = neighbours on **other** side, so $n_u = n_u^s + n_u^o$.

---
## Pseudocode
```python
ApproxMaxCut(G):
	(X, Y) := arbitrary cut of G
	while some node u has more neighbours on its own side than on the other:
		(X, Y) := (X, Y) with u moved to the other side
	return (X, Y)
```

Your lecture version:
```python
(X,Y) := arbitrary cut of G
while v that has more neighbours in same component of (X, Y) than neighbours in the other component, do:
	(X, Y) := result fo movign v to the other side
return (X, Y)    # Running Time: O(m(n+ m))
```

### Running Time
Each move adds $\ge 1$ cross edge, and there are $\le m$ cross edges, so there are $\le m$ iterations. Each takes $O(n + m)$:
$$
O(m(n+m))
$$

---
## Proof
### Strategy
> At a local max, every node has **at least half its edges crossing**. Add this up over all nodes (each edge is counted twice, the handshake lemma): at least half of **all** edges cross. And $OPT \le |E|$.

![image|800](https://notes-media.kthiha.com/Approximate-Max-Cut/c2def84154bec2e45fc97df56564bec9.png)

### Theorem 7.4: $|cross(X,Y)| \ge \frac12 |cross(X^*,Y^*)|$
- **Termination**: no improving move, so $n_u^o \ge n_u^s$, hence $n_u \le 2n_u^o$ for every $u$:
$$
\sum_u n_u \le 2\sum_u n_u^o \tag{7.4}
$$
- Each cross edge is counted once from each endpoint:
$$
2\,|cross(X,Y)| = \sum_u n_u^o \tag{7.5}
$$
- **Handshake lemma**:
$$
\sum_u n_u = 2|E| \tag{7.6}
$$
- A cut can't cross more edges than exist:
$$
|cross(X^*,Y^*)| \le |E| = \tfrac12 \sum_u n_u \le \tfrac12 \cdot 2\sum_u n_u^o = 2\,|cross(X,Y)|
$$
∎

---
## Notes
- The best known poly-time ratio is $\approx 0.87$ (advanced techniques). Approximating better than $\frac{16}{17} \approx 0.94$ is NP-hard.
- **Weighted** max cut: a variant of the same local search works (move a node if that increases the total crossing weight).

---
## See Also
- [[Approximation Algorithms]]
- [[Max-Flow Min-Cut Theorem]] (min cut is easy)
