# Bellman-Ford Single-Source Shortest Path Algorithm

[[Bellman-Ford SSSP Algorithm|Bellman-Ford]] finds shortest paths from one source $s$ to every node, **even with negative edge weights**, and detects a negative-weight cycle reachable from $s$.

![image|400](https://notes-media.kthiha.com/Bellman-Ford-SSSP-Algorithm/e2e4f0f128217cb15370c87a66576ea3.png)

Compared to [[Dijkstra]]: slower, but negative edges are fine. It is a [[Dynamic Programming|DP]] algorithm.

---

## Formal Definition

> **Input**: Directed graph $G=(V,E)$, source $s \in V$, weights $wt: E \to \mathbb{Z}$ (may be negative).  
> **Output**:
> 
> - `"negative-weight cycle"` if one is reachable from $s$
> - otherwise $\delta(u) =$ weight of a shortest $s \to u$ path ($\infty$ if none), $\forall u \in V$

### k-path

A **$k$-path** is a path with **at most** $k$ edges.

### S-label

For all $u \in V$ and $k \in [0 \dots n]$: $$ S(u,k) = \begin{cases} \text{weight of a shortest } s\to u \ k\text{-path} & \text{, if such path exists} \\[6pt] \infty & \text{, otherwise} \end{cases} \qquad (*) $$ We call $S(u,k)$ the **S-label of $u$ in phase $k$**.

> **Observations** $(1)$: $S(u,k) \leq S(u,k-1)$. Larger $k$ is a looser constraint, so labels only go down. $(2)$: $S(u,k) \neq S(u,k-1) \iff$ every shortest $s\to u$ $k$-path has **exactly** $k$ edges.

---

## Main Idea

### Why add the parameter k?

Optimal substructure: a shortest $s \to u$ path = a shortest $s \to v$ path + edge $(v,u)$, for some predecessor $v$.

> **Problem**: Cycles. $u$ can be a predecessor of its own predecessor, so the recursion never gets "smaller".  
> **Fix**: Add a parameter $k$ = max no. of edges allowed. Each recursive step uses $k-1$, so the recursion now shrinks.

This is the usual DP trick of **adding a constraint**, then **relaxing** it step by step ($k = 0, 1, 2, \dots$).

---
### Recurrence

![image|400](https://notes-media.kthiha.com/Bellman-Ford-SSSP-Algorithm/3e006747d0005c9ffa0792c31dcc6e4e.png)

A shortest $s \to u$ $k$-path either

- $(a)$ uses $\leq k-1$ edges, so it costs $S(u, k-1)$, or
- $(b)$ uses exactly $k$ edges, so it ends with some edge $(v,u)$ and its prefix is a shortest $s\to v$ $(k-1)$-path (cut-and-paste). It costs $S(v,k-1) + wt(v,u)$.

We don't know which $v$, so try all and take the min: $$ S(u,k) = \begin{cases} 0 & \text{, if } k=0 \text{ and } u=s \\[6pt] \infty & \text{, if } k=0 \text{ and } u\neq s \\[6pt] \min\big(\underbrace{\{ S(u, k-1) \}}_{(a)} \cup \underbrace{\{ S(v,k-1) + wt(v,u): (v,u) \in E \}}_{(b)} \big) & \text{, otherwise} \end{cases} \qquad (\dagger) $$

---

### When to stop

> **Stop-1**: No label changed in a phase $\to$ labels never change again $\to$ done.
> Return them.  
> **Stop-2**: Labels still changing in phase $n$ → a negative cycle is reachable from $s$.

**Why $n$?** A shortest path with no cycle has at most $n-1$ edges. So by phase $n-1$, every real shortest path is found. If phase $n$ still improves something, the improvement must come from going around a cycle, and that cycle must be negative.

---

## Example

Using the graph at the top ($n = 4$):

|Phase $k$|$s$|$a$|$b$|$c$|Changed?|
|:-:|:-:|:-:|:-:|:-:|:-:|
|$0$|$0$|$\infty$|$\infty$|$\infty$|-|
|$1$|$0$|$4$|$5$|$\infty$|✓|
|$2$|$0$|$\mathbf{2}$|$5$|$6$|✓|
|$3$|$0$|$2$|$5$|$\mathbf{4}$|✓|
|$4$|$0$|$2$|$5$|$4$|✗ → stop|

- **Phase 1**: Only 1-edge paths: $s\to a = 4$, $s \to b = 5$.
- **Phase 2**: $s\to b\to a = 5 - 3 = 2$ beats $4$. Also $s\to a\to c = 6$ (uses phase-1 value of $a$).
- **Phase 3**: $s \to b\to a\to c = 2 + 2 = 4$ (uses the improved $a$ from phase 2).
- **Phase 4**: Nothing changes, so $\delta = (0, 2, 5, 4)$.

> **Key intuition**: A shortest path with $k$ edges shows up in phase $k$. Each phase extends paths by one more edge.

---

## Pseudocode

```python
BellmanFord(G, s, wt):
	S(s,0) := 0
	for each u ∈ V - {s} do: 
		S(u,0) := ∞
	
	for k := 1 to n do:
		S_changed := false
		for each u ∈ V, do:
			S(u,k) := S(u, k-1)                           # case (a)
			for each v ∈ V such that (v,u) ∈ E do:        # case (b)
				if S(u,k) > S(v, k-1) + wt(v,u), then:
					S(u,k) := S(v, k-1) + wt(v,u)
					S_changed := true
		
		if S_changed = false, then:                       # Stop-1
			break
	
	if S_changed = false, then:
		for each u ∈ V do 
			δ(u) := S(u,k)
		return δ
	else:                                                 # Stop-2
		return "negative-weight cycle"
```

---

### 1-D Version (Θ(n) space)

The second index $k$ is not needed. The usual way to code it:

```python
BellmanFord1D(G, s, wt):
	for each u ∈ V do: S[u] := ∞; pre[u] := NIL
	S[s] := 0
	
	repeat n times:
		changed := false
		for each edge (v,u) ∈ E do:           # "relax" every edge
			if S[v] + wt(v,u) < S[u], then:
				S[u] := S[v] + wt(v,u)
				pre[u] := v                   # to recover the actual path
				changed := true
		if changed = false, then: 
			return S
	return "negative-weight cycle"
```

> **Note**: After round $k$, $S[u]$ may already be **smaller** than $S(u,k)$ (it can reuse values updated earlier in the same round). It is still correct (Textbook Exercise 4.4).

---

### Running Time

- Each phase looks at every edge once: $\Theta(m+n)$.
- At most $n$ phases.

$$ \text{Running Time} = \Theta(mn) \qquad \text{Space} = \Theta(n) \text{ with the 1-D version} $$

---

## Proof

### Strategy

> **Three facts and you are done.** $(1)$ $(\dagger)$ is correct, so after phase $k$, $S(u,k)$ is exactly the shortest $k$-path weight. $(2)$ Stable once → stable forever. ([[#Lemma 4.8 & 4.9 (Stable Forever)|Lemma 4.8 & 4.9]]) $(3)$ Still changing at phase $n$ → negative cycle. ([[#Lemma 4.7 (Negative Cycle)|Lemma 4.7]])

For $(1)$, use induction on $k$. The cases $(a)$ and $(b)$ in the [[#Recurrence|recurrence]] are the induction step. Case $(b)$ uses cut-and-paste on the prefix.

---

### Lemma 4.7 (Negative Cycle)

> For every $k \geq n$, if every shortest $s\to u$ $k$-path has exactly $k$ edges, then every such path $p$ $(a)$ contains a cycle, and $(b)$ every cycle on $p$ has negative weight.

![image|400](https://notes-media.kthiha.com/Bellman-Ford-SSSP-Algorithm/72847136b1ee1eeb1626dec98abc5af7.png)

**Strategy**: Pigeonhole, then cut out the cycle.

- $(a)$: $k \geq n$ edges means $\geq n+1$ nodes. Only $n$ nodes exist, so one repeats, which gives a cycle.
- $(b)$: Suppose a cycle $C$ on $p$ had $wt(C) \geq 0$. Remove it: the new path has **fewer** edges and weight $\leq wt(p)$. It is still a shortest $k$-path, but with fewer than $k$ edges. Contradiction.

---

### Lemma 4.8 & 4.9 (Stable Forever)

> **Lemma 4.8**: If $\forall u \in V, \ S(u,k) = S(u, k-1)$, then $\forall u \in V, \ S(u,k+1) = S(u,k)$.

**Strategy**: Phase $k+1$ only reads phase-$k$ values. Those equal the phase-$(k-1)$ values. Same input, so same output. $$ \begin{align} S(u,k+1) &= \min\big( \{ S(u,k) \} \cup \{ S(v,k) + wt(v,u): (v,u) \in E \} \big) & [\text{by } (\dagger)] \\[6pt] &= \min\big( \{ S(u,k-1) \} \cup \{ S(v,k-1) + wt(v,u): (v,u) \in E \} \big) & [\text{by assumption}] \\[6pt] &= S(u,\ k) & [\text{by } (\dagger)] \end{align} $$

> **Lemma 4.9**: If $\forall u \in V, \ S(u,k) = S(u,k-1)$, then $(a)$ labels never change again: $\forall \ell \geq k, \ S(u,\ell) = S(u,k-1)$, and $(b)$ $S(u,k-1)$ is the weight of a shortest $s \to u$ path (no edge limit).

**Strategy**: $(a)$ is Lemma 4.8 plus induction. $(b)$ follows because no number of extra edges ever helps.

---

### Correctness

**Case-1: No negative cycle reachable from $s$.**

- Suppose labels changed in **every** phase $1, \dots, n$.
- Then in phase $n$, some $S(u,n) \neq S(u,n-1)$, so every shortest $s\to u$ $n$-path has exactly $n$ edges (observation $(2)$).
- By Lemma 4.7, a negative cycle is reachable. Contradiction.
- So some phase is stable, the loop breaks, and by Lemma 4.9 we return the correct $\delta$.

**Case-2: Some negative cycle reachable from $s$.**

- If any phase were stable, Lemma 4.9 says every node has a finite shortest path.
- But looping around the negative cycle makes paths arbitrarily short. Contradiction.
- So labels change in every phase, and we return `"negative-weight cycle"`.

---

## Comparison with Dijkstra

|| [[Dijkstra]] | [[Bellman-Ford SSSP Algorithm\|Bellman-Ford]] |
|---|---|---|
|Negative edges|✗|✓|
|Detects negative cycles|✗|✓|
|Approach|Greedy (lock closest node)|DP (relax every edge, $n$ rounds)|
|Time|$O((m+n) \log n)$|$\Theta(mn)$|

---

## See Also

- [[Dijkstra]]
- [[Floyd-Warshall]]
- [[Johnson Algorithm]]
- [[Dynamic Programming]]