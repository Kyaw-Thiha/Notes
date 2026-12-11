# Floyd-Warshall Algorithm

[[Floyd-Warshall]] finds the shortest path between **every pair** of nodes in $\Theta(n^{3})$. Negative edges are fine, but negative cycles are not.

![image|400](https://notes-media.kthiha.com/Floyd-Warshall/82374802a00e84d812710153d49966d1.png)

It is a [[Dynamic Programming|DP]] algorithm that "unlocks" one node at a time as an allowed stop in the middle of paths.

---

## Formal Definition

> **Input**: Directed graph $G=(V,E)$ with nodes $V = [1\dots n]$, weights $wt: E \to \mathbb{Z}$, no negative-weight cycles (for now).  
> **Output**: $\Delta(i,j) = $ weight of a shortest $i \to j$ path ($\infty$ if none), $\forall i,j \in V$.

### i → j path

A path $i = i_{1}, i_{2}, \dots, i_{m} = j$ is an **$i \overset{k}{\to} j$ path** if every **intermediate** node is in $[1\dots k]$.

- The endpoints $i, j$ don't count. They may be outside $[1\dots k]$.
- The path doesn't need to use all of $[1\dots k]$. It just may not "stray outside".

> **Don't mix up with [[Bellman-Ford SSSP Algorithm|Bellman-Ford]]** In Bellman-Ford, $k$ limits **how many edges** a path has. In Floyd-Warshall, $k$ limits **which nodes** can be in the middle.

### A(i,j,k)

For all $i,j \in [1\dots n]$ and $k \in [0\dots n]$: $$ A(i,j,k) = \begin{cases} \text{weight of a shortest } i \overset{k}{\to} j \text{ path} & \text{, if it exists} \\[6pt] \infty & \text{, otherwise} \end{cases} \qquad (*) $$ At $k = n$ there is no restriction left, so the answer is $\Delta(i,j) = A(i,j,n)$.

---

## Main Idea

Unlock nodes one at a time:

- $k=0$: no intermediates, so only direct edges.
- $k=1$: paths may pass through node $1$.
- $k=2$: paths may pass through nodes $1, 2$.
- $\dots$
- $k=n$: anything goes.

When node $k$ gets unlocked, ask for every pair $(i,j)$: **is it cheaper to detour through $k$?**

![image|400](https://notes-media.kthiha.com/Floyd-Warshall/0f00d630e534a8c24f0a0d33689b3492.png)

$$ A(i,j,k) = \begin{cases} 0 & \text{, if } k=0 \text{ and } i=j \\[6pt] wt(i,j) & \text{, if } k=0 \text{ and } i \neq j \text{ and } (i,j) \in E \\[6pt] \infty & \text{, if } k=0 \text{ and } i \neq j \text{ and } (i,j) \not\in E \\[6pt] \min\big(\underbrace{A(i,j,k-1)}_{\text{skip } k}, \ \underbrace{A(i,k,k-1) + A(k,j,k-1)}_{\text{detour via } k} \big) & \text{, otherwise} \end{cases} \qquad (\dagger) $$

> **Read the min as**: "Keep the old best path" vs "go $i \to k$, then $k \to j$, each half using only $\{ 1..k-1 \}$".

---

## Example

![image|400](https://notes-media.kthiha.com/Floyd-Warshall/be11d696c5c18db7ae9097bd8fe7e2da.png)

Bold entries are the ones that changed in that phase.

**$k=0$ (direct edges only)**

|$A$|1|2|3|
|:-:|:-:|:-:|:-:|
|**1**|$0$|$3$|$4$|
|**2**|$\infty$|$0$|$-2$|
|**3**|$2$|$\infty$|$0$|

**$k=1$ (may pass through 1)**: $3 \to 1 \to 2 = 2 + 3 = 5$

|$A$|1|2|3|
|:-:|:-:|:-:|:-:|
|**1**|$0$|$3$|$4$|
|**2**|$\infty$|$0$|$-2$|
|**3**|$2$|$\mathbf{5}$|$0$|

**$k=2$ (may pass through 1, 2)**: $1 \to 2 \to 3 = 3 - 2 = 1$

|$A$|1|2|3|
|:-:|:-:|:-:|:-:|
|**1**|$0$|$3$|$\mathbf{1}$|
|**2**|$\infty$|$0$|$-2$|
|**3**|$2$|$5$|$0$|

**$k=3$ (anything)**: $2 \to 3 \to 1 = -2 + 2 = 0$

|$A$|1|2|3|
|:-:|:-:|:-:|:-:|
|**1**|$0$|$3$|$1$|
|**2**|$\mathbf{0}$|$0$|$-2$|
|**3**|$2$|$5$|$0$|

> **Trick for doing it by hand**: In phase $k$, only look at row $k$ and column $k$. New $A(i,j)$ = $\min(\text{old } A(i,j), \ \text{column-}k \text{ entry of row } i + \text{row-}k \text{ entry of column } j)$.

---

## Pseudocode

```python
FloydWarshall(G, wt):
	# Base case: k = 0
	for i := 1 to n do:
		for j := 1 to n do:
			if i = j, then: A(i,j,0) := 0
			elif (i,j) ∈ E, then: A(i,j,0) := wt(i,j)
			else: A(i,j,0) := ∞
	
	# Unlock node k
	for k := 1 to n do:
		for i := 1 to n do:
			for j := 1 to n do:
				A(i,j,k) := min(A(i,j,k-1), A(i,k,k-1) + A(k,j,k-1))
	
	for i := 1 to n do:
		for j := 1 to n do:
			Δ(i,j) := A(i,j,n)
	return Δ
```

### 2-D Version (Θ(n²) space)

```python
for k := 1 to n do:
	for i := 1 to n do:
		for j := 1 to n do:
			A[i][j] := min(A[i][j], A[i][k] + A[k][j])
```

**Why it is safe to overwrite**: Row $k$ and column $k$ don't change in phase $k$. $A(i,k,k) = A(i,k,k-1)$ because detouring through $k$ to reach $k$ is pointless. So reading an already-updated $A[i][k]$ or $A[k][j]$ gives the same value.

---

### Running Time

Three nested loops over $n$: $$ \text{Running Time} = \Theta(n^{3}) \qquad \text{Space} = \Theta(n^{2}) \text{ with the 2-D version} $$

---

## Detecting Negative Cycles

If we drop the "no negative cycle" assumption, the diagonal tells us: $$ \text{a negative cycle goes through } i \iff A(i,i,n) < 0 $$ Intuition: $A(i,i,\cdot)$ starts at $0$ (the empty path). It only drops below $0$ if some $i \to \dots \to i$ loop has negative weight.

> **Note**: With a negative cycle, the other $A(i,j,k)$ values are no longer meaningful shortest-path weights.

---

## Transitive Closure

The **transitive closure** of $G = (V,E)$ is $G^{*} = (V, E^{*})$, where $$ (i,j) \in E^{*} \iff \exists \text{ path } i\to j \text{ in } G $$ Example use: in a call graph, "which procedures could be affected if I change procedure $B$?"

Same DP, but with booleans: replace $\min$ by $\lor$ and $+$ by $\land$. $$ B(i,j,k) = \begin{cases} 1 & \text{, if } k=0 \text{ and } (i=j \text{ or } (i,j) \in E) \\[6pt] 0 & \text{, if } k=0 \text{ and } i \neq j \text{ and } (i,j) \notin E \\[6pt] B(i,j,k-1) \lor \big( B(i,k,k-1) \land B(k,j,k-1) \big) & \text{, otherwise} \end{cases} $$

```python
TransitiveClosure(G):
	for i := 1 to n do:
		for j := 1 to n do:
			if i = j or (i,j) ∈ E, then: B(i,j,0) := 1
			else: B(i,j,0) := 0
	for k := 1 to n do:
		for i := 1 to n do:
			for j := 1 to n do:
				B(i,j,k) := B(i,j,k-1) or (B(i,k,k-1) and B(k,j,k-1))
```

At the end, $B(\cdot,\cdot,n)$ is the adjacency matrix of $G^{*}$.

---

## Proof

### Strategy

> Induction on $k$. Same shape as [[Bellman-Ford SSSP Algorithm|Bellman-Ford]]: split into the two cases of the min, then cut-and-paste.

**Base case $k=0$**: No intermediates allowed. So the path is either the single node $i$ (weight $0$) or the single edge $(i,j)$. Otherwise there is no path ($\infty$).

**Induction step**: Pick a shortest $i \overset{k}{\to} j$ path $p$ **with the fewest edges**.

- **Case (a): $p$ avoids $k$.** Then $p$ is an $i \overset{k-1}{\to} j$ path. By cut-and-paste it is a shortest one, so $wt(p) = A(i,j,k-1)$.
- **Case (b): $p$ uses $k$.**
    - $k$ appears **exactly once**. If it appeared twice, the part between is a cycle with weight $\geq 0$ (no negative cycles). Removing it gives a path just as short with fewer edges, contradicting our choice of $p$.
    - Split $p$ at $k$: $p_{1}: i \to k$ and $p_{2}: k \to j$, both with intermediates in $[1..k-1]$.
    - Cut-and-paste: each half is a shortest such path, so $wt(p) = A(i,k,k-1) + A(k,j,k-1)$.
- **No path case**: Both options are $\infty$, so $\min = \infty$.

> **Why "fewest edges"?** It is what makes "$k$ appears exactly once" work, which lets us split $p$ cleanly into two halves.

---

## All-Pairs Options

| Approach                                                      | Time                   | Negative edges? | Best for       |
| ------------------------------------------------------------- | ---------------------- | --------------- | -------------- |
| [[Bellman-Ford SSSP Algorithm\|Bellman-Ford]] from every node | $\Theta(mn^{2})$       | ✓               | (never really) |
| [[Floyd-Warshall]]                                            | $\Theta(n^{3})$        | ✓               | dense graphs   |
| [[Johnson Algorithm\|Johnson]]                                | $\Theta(n(m+n)\log n)$ | ✓               | sparse graphs  |

---

## See Also

- [[Bellman-Ford SSSP Algorithm]]
- [[Johnson Algorithm]]
- [[Dijkstra]]
- [[Dynamic Programming]]