# Maximum Flow Problem

The [[Maximum Flow Problem|maximum flow problem]] asks: how much "traffic" can we push from a source $s$ to a sink $t$ through a network of pipes, without overflowing any pipe?

![image|450](https://notes-media.kthiha.com/Maximum-Flow-Problem/c49c0e1622e293711f191686882834b5.png)

Traffic can be water, goods, data packets, … Many problems that don't look like flow at all reduce to it ([[UofT/C73 Algorithms Design/9.Flow/Bipartite Matching]], vertex cover, disjoint paths).

---

## Formal Definition

### Flow Network

A **flow network** is a tuple $\mathcal{F} = (G, s, t, c)$:

- $G = (V,E)$ is a directed graph ($n = |V|$, $m = |E|$)
- $s \in V$ is the **source**: no edges go **into** $s$
- $t \in V$ is the **sink**: no edges go **out of** $t$
- $c: E \to \mathbb{R}^{+}$ gives each edge a positive **capacity** $c(e)$

**Notation**: $\text{in}(v)$ = edges whose head is $v$. $\text{out}(v)$ = edges whose tail is $v$.

---

### Flow

A **flow** is a function $f: E \to \mathbb{R}$ that obeys two rules:

![image|400](https://notes-media.kthiha.com/Maximum-Flow-Problem/ef1ba47e53be0876e64942ada94a5e6f.png)

> **Capacity constraint**: $\forall e \in E, \quad 0 \leq f(e) \leq c(e)$  
> **Conservation constraint**: $\forall v \in V - \{ s,t \}, \quad \displaystyle\sum_{e \in \text{out}(v)} f(e) = \sum_{e \in \text{in}(v)} f(e)$

We draw a flow by labelling each edge $f(e)/c(e)$. An edge with $f(e) = c(e)$ is **saturated**.

---

### Value of a Flow

The **value** is the total traffic leaving the source: $$ \mathcal{V}(f) = \sum_{e \in \text{out}(s)} f(e) $$

---

### The Problem

> **Input**: A flow network $\mathcal{F} = (G, s, t, c)$.  
> **Output**: A **maximum flow**: a flow $f$ such that $\mathcal{V}(f) \geq \mathcal{V}(f')$ for every flow $f'$.

---

## Main Idea

- Think of each edge as a pipe with a max throughput.
- Every inner node is a junction: whatever comes in must go out (nothing is stored or created).
- $s$ only produces and $t$ only consumes.

> **Key questions**
> 
> 1. How do we **find** a max flow? → [[Ford-Fulkerson Algorithm]]
> 2. How do we **prove** a flow is max? → [[Max-Flow Min-Cut Theorem]] (find a cut with the same value)

---

## Example

In the network at the top:

|Edge|$f/c$|Saturated?|
|:-:|:-:|:-:|
|$s \to a$|$2/3$||
|$s \to b$|$1/2$||
|$a \to b$|$2/2$|✓|
|$a \to t$|$0/2$||
|$b \to t$|$3/3$|✓|

**Check conservation**

- at $a$: in $= 2$, out $= 2 + 0 = 2$ ✓
- at $b$: in $= 1 + 2 = 3$, out $= 3$ ✓

**Value**: $\mathcal{V}(f) = 2 + 1 = 3$. It is not maximum: the [[Ford-Fulkerson Algorithm#Example|Ford-Fulkerson example]] gets $5$.

---

## Checking a Flow (exam checklist)

```python
IsValidFlow(G, s, t, c, f):
	for each edge e ∈ E do:                       # capacity
		if f(e) < 0 or f(e) > c(e): return false
	for each node v ∈ V - {s, t} do:              # conservation
		if Σ_{e ∈ in(v)} f(e) ≠ Σ_{e ∈ out(v)} f(e): return false
	return true
```

---

## Applications (later)

- [[UofT/C73 Algorithms Design/9.Flow/Bipartite Matching|Maximum bipartite matching]]
- Minimum vertex cover in bipartite graphs
- Maximum set of edge-disjoint paths

---

## See Also

- [[Ford-Fulkerson Algorithm]]
- [[Max-Flow Min-Cut Theorem]]
- [[Graph]]