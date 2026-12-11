# Menger's Theorem
[[Menger's Theorem]] (optional material): the max number of edge-disjoint $s \to t$ paths **equals** the min number of edges you must delete to disconnect $t$ from $s$.

![image|550](https://notes-media.kthiha.com/Mengers-Theorem/4f6ea9ff65ef5cc41f443e44d329f0de.png)

It is another "max = min" result, like max-flow = min-cut and matching = cover (all are cases of **LP duality**).

---
## Formal Definition
> **Theorem 5.18**: Let $G = (V,E)$ be a digraph and $s,t \in V$. Then
> $$\max \#\text{ edge-disjoint } s\to t \text{ paths} \;=\; \min \#\text{ edges whose removal disconnects } t \text{ from } s$$

---
## Main Idea
- **Easy direction (≤)**: Every path must use at least one deleted edge, and disjoint paths use different ones (pigeonhole). So for any path set $\mathcal{P}$ and any disconnecting set $D$: $|\mathcal{P}| \leq |D|$.
- **Equality**: In the capacity-1 network, the min cut **is** a disconnecting set, with size = max flow = max # paths.

---
## Algorithm: smallest set of edges to cut
```python
MinDisconnectingSet(G, s, t):
	F := G with edges into s / out of t removed, capacity 1
	f := FordFulkerson(F)
	(S, T) := min cut from f        # S = reachable from s in F_f
	return out(S) ∩ in(T)           # edges crossing S → T
```
Running time: $O(mn)$

---
## Proof
### Strategy
> Weak duality (pigeonhole) + max-flow min-cut on the capacity-1 network.

- **≤**: Map each path to a deleted edge on it. Paths are edge-disjoint, so the map is one-to-one, giving $|\mathcal{P}| \leq |D|$.
- **=**: Let $f$ be a max flow and $(S,T)$ a min cut. Let $D = $ edges $S \to T$. Deleting $D$ disconnects $t$ from $s$, and
$$
|\mathcal{P}| = \mathcal{V}(f) = c(S,T) = |D|
$$
(the last step because every capacity is 1).
- Equal sizes + weak duality ⇒ both optimal. ∎

---
## See Also
- [[Edge-Disjoint Paths]]
- [[Max-Flow Min-Cut Theorem]]
- [[Bipartite Vertex Cover]]
