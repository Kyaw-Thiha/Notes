# Ford-Fulkerson Algorithm

[[Ford-Fulkerson Algorithm|Ford-Fulkerson]] finds a [[Maximum Flow Problem|maximum flow]] by repeatedly finding an $s \to t$ path with spare room in the **residual graph** and pushing as much as it can along it.

![image|500](https://notes-media.kthiha.com/Ford-Fulkerson-Algorithm/4fc5560c5359ceaba354861d3c012cf4.png)

---

## Formal Definition

### Residual Graph

Given a flow $f$ in $\mathcal{F} = (G,s,t,c)$, the **residual graph** $G_{f}$ has the same nodes as $G$. For every edge $(u,v) \in G$:

- **Forward edge** $(u,v)$ with residual capacity $c(u,v) - f(u,v)$, if this is $> 0$. 
  _How much more we can push._
- **Backward edge** $(v,u)$ with residual capacity $f(u,v)$, if this is $> 0$. 
  _How much we can undo._

![image|500](https://notes-media.kthiha.com/Ford-Fulkerson-Algorithm/b6b0a678a3deffaebe4d2fec80115f5f.png)

### Augmenting Path

An **augmenting path** is a simple $s \to t$ path $p$ in $G_{f}$. Its **bottleneck** is the smallest residual capacity on it: $$ b = \min_{e \in p} \text{residual capacity}(e) $$

---

## Main Idea

> Start with $f = 0$. While there is an augmenting path, push $b$ more units along it.

### Why not just use paths in G?

"Find a path with room, fill it, repeat" can get **stuck** below the max. An early choice may block better routes.

![image|450](https://notes-media.kthiha.com/Ford-Fulkerson-Algorithm/a86339562c139e1f4eea616dd20f9072.png)

**Backward edges let us undo earlier choices.** Pushing along a backward edge $(v,u)$ means _reducing_ the flow on $(u,v)$, which reroutes it somewhere better.

### Augmenting along p

For each edge on $p$:

- **forward** $(u,v)$: increase $f(u,v)$ by $b$
- **backward** $(v,u)$: decrease $f(u,v)$ by $b$

The flow value goes up by exactly $b$.

---

## Example

Capacities: $s\to a = 3$, $s\to b = 2$, $a\to b = 2$, $a\to t = 2$, $b \to t = 3$. Each step: left = residual graph of the current flow (path in orange), right = the new flow.

**Step 1**: Plain forward path. Bottleneck $\min(3,2,3) = 2$. 

![image|500](https://notes-media.kthiha.com/Ford-Fulkerson-Algorithm/e749f444ac5399520332ca5827552a93.png)

**Step 2**: $s \to b \to t$. Only $1$ unit of room left on $b \to t$. 


![image|500](https://notes-media.kthiha.com/Ford-Fulkerson-Algorithm/6bc3291b331fe657ec98d2d2d4179637.png)

**Step 3**: No forward-only path is left, but the backward edge $b \to a$ opens $s \to b \to a \to t$. This **moves** 1 unit off $a \to b$. 

![image|500](https://notes-media.kthiha.com/Ford-Fulkerson-Algorithm/4fc5560c5359ceaba354861d3c012cf4.png)

**Step 4**: $s \to a \to t$ takes the last unit. 

![image|500](https://notes-media.kthiha.com/Ford-Fulkerson-Algorithm/f5340d8ebeee022c9132ec62b1f64398.png)

**Done**: $s$ has no outgoing residual edges, so there is no augmenting path. 

![image|500](https://notes-media.kthiha.com/Ford-Fulkerson-Algorithm/10913921859cb695824e911af24d1b5b.png)

|Step|Path|$b$|$\mathcal{V}(f)$|
|:-:|:-:|:-:|:-:|
|1|$s\to a\to b\to t$|2|2|
|2|$s\to b\to t$|1|3|
|3|$s\to b\to a\to t$ (backward!)|1|4|
|4|$s\to a\to t$|1|5|

> **Exam tips**
> 
> - Always redraw $G_{f}$ after every step. Forward = $c - f$, backward = $f$.
> - A backward edge on the path **lowers** the flow on the original edge.

---

## Pseudocode

```python
FordFulkerson(F):
	for each edge e of G do: f(e) := 0
	construct the residual graph G_f
	while G_f has an s→t path do:
		p := a simple s→t path in G_f        # BFS or DFS
		f := Augment(f, p)
		update G_f
	return f
```

```python
Augment(f, p):
	b := min residual capacity of an edge on p     # bottleneck
	for each edge (u,v) on p do:
		if (u,v) is a forward edge, then:
			f(u,v) := f(u,v) + b                   # push more
		else:                                      # backward edge
			f(v,u) := f(v,u) - b                   # undo
	return f
```

---

## Running Time

Let $C = \sum_{e \in \text{out}(s)} c(e)$ and assume **integer** capacities.

- Each augmentation raises $\mathcal{V}(f)$ by $b \geq 1$, and $\mathcal{V}(f) \leq C$, so there are **at most $C$ iterations**.
- Each iteration: find a path (BFS/DFS) + augment + update $G_{f}$ = $O(m+n) = O(m)$.

$$ \text{Running Time} = O(mC) $$

### This bound is tight

![image|500](https://notes-media.kthiha.com/Ford-Fulkerson-Algorithm/ab7255361d710442732b67962e3f0e58.png)

> **Pseudo-polynomial**: $C$ is a _value_. The input only needs about $\log C$ bits to write it down, so $O(mC)$ is exponential in the input size.

### Integrality

With integer capacities, every $b$ is an integer, so FF returns a max flow where **every $f(e)$ is an integer**. This is what makes [[UofT/C73 Algorithms Design/9.Flow/Bipartite Matching|matching]] work later.

> **Non-integer capacities**: FF may never terminate, and can even converge to a non-max value.

---

## Faster Path Choices

FF is correct **no matter which** augmenting path it picks, so we can pick smartly.

|Variant|Rule|Time|
|---|---|---|
|Plain FF|any path|$O(mC)$|
|Wide paths (FF-WidePath)|only use paths with bottleneck $\geq w$, halve $w$ when none are left|$O(m^{2} \log C)$|
|Shortest paths (FF-ShortestPath, a.k.a. Edmonds-Karp)|fewest edges, via BFS|$O(m^{2} n)$|

**Shortest-path intuition**: Each augmentation deletes at least one residual edge (the bottleneck). Distances from $s$ never decrease, and a shortest path has at most $n-1$ edges. So the number of augmentations is at most $mn$, independent of $C$.

---

## Proof

### Strategy

> $(1)$ **Augment gives a valid flow** with value $\mathcal{V}(f) + b$. $(2)$ **Termination**: integer capacities ⇒ at most $C$ steps. $(3)$ **Optimality**: when no augmenting path is left, the reachable set gives a cut with the same value. See [[Max-Flow Min-Cut Theorem]].

---

### (1) Augment Produces a Flow

**Capacity**: Look at each edge $(u,v)$ of $G$.

- Forward on $p$: $f' = f + b$ and $b \leq c - f$, so $f' \leq c$.
- Backward on $p$: $f' = f - b$ and $b \leq f$, so $f' \geq 0$.
- Not on $p$: unchanged.

**Conservation**: $p$ is simple, so an inner node $v$ has exactly one path edge in and one out. There are 4 cases:

![image|400](https://notes-media.kthiha.com/Ford-Fulkerson-Algorithm/d838690f87da359bb5ebf14c1ef4de09.png)

In each case, the change into $v$ cancels the change out of $v$.

**Value**: Exactly one edge out of $s$ is on $p$, and it is forward (nothing enters $s$). So $\mathcal{V}(f') = \mathcal{V}(f) + b$.

---

### (2) Termination

- $\mathcal{V}(f)$ starts at $0$ and never exceeds $C$.
- With integer capacities, each $b \geq 1$.
- So there are at most $C$ iterations.

---

## See Also

- [[Maximum Flow Problem]]
- [[Max-Flow Min-Cut Theorem]]
- [[Breadth-First Search (BFS)]]
- [[Depth-First Search (DFS)]]