# Edge-Disjoint Paths
[[Edge-Disjoint Paths|Maximum edge-disjoint paths]] finds as many $s \to t$ paths as possible such that **no two share an edge**. Max flow with capacity 1 counts them, and **flow decomposition** pulls the actual paths out.

![image|550](https://notes-media.kthiha.com/Edge-Disjoint-Paths/6d8b112f18075d047a84114a307f3604.png)

Use case: fault tolerance. Send a message on several routes so one broken link can't stop it.

---
## Formal Definition
> **Input**: A directed graph $G = (V,E)$ and nodes $s, t \in V$.
> **Output**: A set $\mathcal{P}$ of simple $s \to t$ paths such that
> - (`feasibility`) no two paths in $\mathcal{P}$ share an edge
> - (`optimality`) $|\mathcal{P}| \geq |\mathcal{P}'|$ for every other such set $\mathcal{P}'$

### Simple Path / Simple Cycle
- **Simple path**: no node repeats (except possibly first = last).
- **Simple cycle**: a simple path whose first and last nodes are the same.

> Allowing non-simple paths doesn't help: just cut out their cycles.

---
## Main Idea
### Directed Graphs
1. Make a flow network: remove edges into $s$ and out of $t$, and give **every edge capacity 1**.
2. Max flow (integral) ⇒ every edge carries 0 or 1. The value = max # disjoint paths.
3. **Flow decomposition** turns the 0/1 flow into the actual paths.

### Flow Decomposition
Any flow = a sum of **path flows** ($s \to t$ paths) + **cyclic flows** (cycles).
- Cycles add **0** to the value; they're just traffic going in circles.
- A **binary** flow (every $f(e) \in \{ 0,1 \}$) splits into edge-disjoint paths and cycles. The number of paths equals $\mathcal{V}(f)$.

![image|650](https://notes-media.kthiha.com/Edge-Disjoint-Paths/bdc21b1900c1e0dee34d40e56435fd62.png)

### Undirected Graphs
Replace each edge $\{ u,v \}$ by two directed edges $(u,v)$ and $(v,u)$.

**Problem**: two directed paths might use $u \to v$ and $v \to u$, the **same** undirected edge.

![image|650](https://notes-media.kthiha.com/Edge-Disjoint-Paths/5972cab753cf192db8bcab2f5417b3f1.png)

**Fix**: That pair of opposite flows is a cycle worth 0. Remove the traffic on both, which gives another max flow, then decompose.

---
## Pseudocode
```python
MaxDisjointPaths(G, s, t):
	F := G with edges into s and out of t removed, every capacity = 1
	f := FordFulkerson(F)                  # binary max flow
	(Paths, Cycles) := FlowDecomposition(f)
	return Paths                           # ignore cycles
```

```python
FlowDecomposition(f):                     # simplified
	if every f(e) = 0: 
		return (∅, ∅)
	
	if some f(s,u) > 0
		start u0 := s  
	else 
		any node with outgoing flow
		
	walk π from u0, always taking an edge with f > 0, until:
		(1) reach t     → π is a path:  b := min f on π; subtract b along π;
		                   recurse; add (π, b) to Paths
		(2) repeat node → the loop σ is a cycle: b := min f on σ; subtract b;
		                   recurse; add (σ, b) to Cycles
```
**Why the walk never gets stuck**: by conservation, any node with flow coming in has flow going out (except $t$).

**Undirected version**: build $G_{d}$ with both directions, compute $f$, cancel traffic on anti-parallel pairs to get $f'$, then decompose $f'$.

### Running Time
- Ford-Fulkerson: $C \leq n$ (edges out of $s$), so $O(mn)$
- Flow decomposition: at most $m$ recursive calls (each zeroes out ≥ 1 edge), $O(n)$ each, so $O(mn)$

$$
\text{Running Time} = O(mn)
$$

---
## Proof
### Strategy
> Same pattern as [[UofT/C73 Algorithms Design/9.Flow/Bipartite Matching]]: **integral flows ↔ sets of disjoint paths, same size**.
> - flow → paths (via decomposition), so the output is feasible
> - paths → flow, so no bigger set of paths can exist

### Flow ⇒ Paths
- $f$ is binary, so decomposition gives path flows and cyclic flows that are **edge-disjoint**. Every edge carries 1, so it is used once.
- Cycles add 0, so # paths $= \mathcal{V}(f)$.

### Paths ⇒ Flow
Given edge-disjoint paths $\mathcal{P}$, set $f(e) = 1$ if $e$ is on some path, else $0$.
- **Capacity**: each edge is on at most one path, so $f(e) \leq 1$ ✓
- **Conservation**: each path through $v$ enters once and leaves once ✓
- **Value**: $\mathcal{V}(f) = |\mathcal{P}|$

### Finish
A bigger set of paths would give a bigger flow, contradicting that FF's flow is maximum. ∎

---
## See Also
- [[Menger's Theorem]]
- [[Ford-Fulkerson Algorithm]]
- [[Max-Flow Min-Cut Theorem]]
