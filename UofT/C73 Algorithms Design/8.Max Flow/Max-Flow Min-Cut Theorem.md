# Max-Flow Min-Cut Theorem
The [[Max-Flow Min-Cut Theorem|max-flow min-cut theorem]] says the most traffic you can push from $s$ to $t$ **equals** the smallest total capacity of edges you'd have to cut to separate $s$ from $t$.

![image|500](https://notes-media.kthiha.com/Max-Flow-Min-Cut-Theorem/6f38d8f51eb3c3f0cf14815e3441f80b.png)

It also proves that [[Ford-Fulkerson Algorithm|Ford-Fulkerson]] is correct.

---

## Formal Definition

### Cut

A **cut** $(S,T)$ of $\mathcal{F}$ splits the nodes into two parts with $s \in S$ and $t \in T$.

![image|400](https://notes-media.kthiha.com/Max-Flow-Min-Cut-Theorem/72ba4227053ca84320d3e6bbcc8a1206.png)

### Capacity of a Cut

Add up the capacities of the edges going **from $S$ to $T$** only: $$ c(S,T) = \sum_{e \in \text{out}(S) \cap \text{in}(T)} c(e) $$

> Edges from $T$ back to $S$ do **not** count.

A **minimum cut** is a cut with the smallest capacity.

---

## Main Idea

### Flow across any cut (Theorem 5.1)

For **any** flow $f$ and **any** cut $(S,T)$: $$ \mathcal{V}(f) = \sum_{e \in \text{out}(S) \cap \text{in}(T)} f(e) \; - \sum_{e \in \text{out}(T) \cap \text{in}(S)} f(e) $$ Net flow across every cut is the same: all traffic leaving $s$ must cross the cut to reach $t$.

### Weak duality (Corollaries 5.2 & 5.3)

The first sum is at most $c(S,T)$ and the second is $\geq 0$, so $$ \mathcal{V}(f) \leq c(S,T) \qquad \text{for any flow } f \text{ and any cut } (S,T) $$

> **Certificate**: if $\mathcal{V}(f) = c(S,T)$, then $f$ is a max flow **and** $(S,T)$ is a min cut.

### The theorem (Corollary 5.7)

> In any flow network, $\max_{f} \mathcal{V}(f) = \min_{(S,T)} c(S,T)$.

---

## Example

Same network as the [[Ford-Fulkerson Algorithm#Example|Ford-Fulkerson example]] (max flow $= 5$). All 4 cuts:

|$S$|$T$|$S \to T$ edges|$c(S,T)$|
|:-:|:-:|:--|:-:|
|$\{ s \}$|$\{ a,b,t \}$|$s\to a$, $s \to b$|$3 + 2 = \mathbf{5}$|
|$\{ s,a \}$|$\{ b,t \}$|$s\to b$, $a\to b$, $a \to t$|$2+2+2 = 6$|
|$\{ s,b \}$|$\{ a,t \}$|$s \to a$, $b \to t$ ($a\to b$ is T→S, ignored)|$3 + 3 = 6$|
|$\{ s,a,b \}$|$\{ t \}$|$a \to t$, $b \to t$|$2+3 = \mathbf{5}$|

Min cut $= 5 =$ max flow ✓ (there can be more than one min cut).

**Theorem 5.1 check** on $(\{ s,b \}, \{ a,t \})$ with the final flow: $\underbrace{3 + 3}_{s\to a,\ b\to t} - \underbrace{1}_{a \to b} = 5$ ✓

---

## Finding a Min Cut

FF gives one for free. Take $S$ = nodes reachable from $s$ in the **final** residual graph.

![[FF-final.drawio.png|600]]

```python
MinCut(F):
	f := FordFulkerson(F)
	S := { u : u is reachable from s in G_f }    # BFS/DFS from s
	T := V - S
	return (S, T)                                 # extra O(m) after FF
```

---

## Proof

### Strategy

> Run FF until it stops. Let $S$ = what $s$ can reach in $G_{f}$. Show every edge crossing the cut is "maxed out" the right way. Then $\mathcal{V}(f) = c(S,T)$, and weak duality finishes it.

![image|500](https://notes-media.kthiha.com/Max-Flow-Min-Cut-Theorem/e4e8aac148ee92a9183447e977888bb9.png)

### Steps

- FF stopped, so $t$ is not reachable: $s \in S$, $t \in T$. So $(S,T)$ is a cut.
- **$S \to T$ edge $(u,v)$ is saturated.** If $f(u,v) < c(u,v)$, then $G_{f}$ has the forward edge $(u,v)$, so $v$ would be reachable. Contradiction.
- **$T \to S$ edge $(u,v)$ carries 0.** If $f(u,v) > 0$, then $G_{f}$ has the backward edge $(v,u)$, so $u$ would be reachable. Contradiction.
- By Theorem 5.1: $$ \mathcal{V}(f) = \sum_{S \to T} \underbrace{f(e)}_{= c(e)} - \sum_{T \to S} \underbrace{f(e)}_{= 0} = c(S,T) $$
- By weak duality, $f$ is a max flow and $(S,T)$ is a min cut. ∎

> **Note**: This relies on FF terminating (integer capacities). The theorem also holds for real capacities, with essentially the same argument.

---

### Proof of Theorem 5.1 (strategy)

Start from $\mathcal{V}(f) = \sum_{\text{out}(s)} f - \sum_{\text{in}(s)} f$. Add "out − in" for every other node in $S$, which is $0$ by conservation: $$ \mathcal{V}(f) = \sum_{v \in S} \Big( \sum_{e \in \text{out}(v)} f(e) - \sum_{e \in \text{in}(v)} f(e) \Big) $$ Edges with **both ends in $S$** appear once as $+$ and once as $-$, so they cancel. Only the edges crossing the cut remain: $S\to T$ with $+$, $T \to S$ with $-$.

---

## See Also

- [[Maximum Flow Problem]]
- [[Ford-Fulkerson Algorithm]]
- [[UofT/C73 Algorithms Design/9.Flow/Bipartite Matching]]