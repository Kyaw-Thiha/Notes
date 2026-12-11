# LP Algorithms
Three classic ways to solve a linear program: **simplex** (walk along vertices), **ellipsoid** (shrink a region around the optimum), and **interior-point** (follow a path through the inside).

![image|650](https://notes-media.kthiha.com/LP-Algorithms/818e2bb7290c4731bcf7de858ad2afb6.png)

> **Course goal**: you do *not* need to know how these work in detail. You *do* need to know **LP is solvable in polynomial time**, so you can use it as a black box in [[Reductions to LP]].

---
## Formal Definition
An **LP algorithm** takes $c \in \mathbb{Q}^n$, $b \in \mathbb{Q}^m$, $A \in \mathbb{Q}^{m \times n}$ and outputs either
- a flag: **infeasible** or **unbounded**, or
- an optimal $x \in \mathbb{Q}^n$:
	- $(a)$ $Ax \le b$ (feasible), and
	- $(b)$ for all $x'$ with $Ax' \le b$: $c^T x \ge c^T x'$ (optimal).

Inputs are **rationals** (not reals) because they must be written in finitely many bits.

---
## Main Idea
### Simplex method (Dantzig, 1947)
1. Start at some vertex.
2. Look at adjacent vertices. Move to one with a better objective value.
3. Stop when no neighbour is better: that vertex is **optimal**.

**Farmer example** ($\max 3x_1 + 2x_2$):
$$
(0,0) \xrightarrow{0 \to 30} (10,0) \xrightarrow{30 \to 70} (10,20) \xrightarrow{70 \to 76} (4,32)
$$
At $(4,32)$ the neighbours give $70$ and $\tfrac{200}{3} \approx 66.7$, so stop.

**Correctness** relies on two facts from [[Geometry of Linear Programs]]:
- some optimum is a vertex (Theorem 6.2)
- the region is convex, so a **local** optimum is **global**

**Running time**: very fast in practice, but **exponential worst case**, because there can be exponentially many vertices and simplex might visit many of them.

### Ellipsoid method (Khachiyan, 1979)
![image|700](https://notes-media.kthiha.com/LP-Algorithms/59ddc3a18a4b8e7a50b3279113cd8700.png)

- Start with a big ball containing the feasible region.
- Check the centre:
	- **feasible** → use the objective gradient to cut the ellipsoid in half; keep the half containing the optimum.
	- **infeasible** → a violated constraint cuts the ellipsoid; keep the half containing the region.
- Replace with the **smallest ellipsoid** around the kept half. Repeat until it is tiny.

First **polynomial-time** LP algorithm (a theoretical breakthrough), but too slow in practice.

### Interior-point method (Karmarkar, 1985)
![image|650](https://notes-media.kthiha.com/LP-Algorithms/b8066f9f698e6f742c43be9d8ea9cae3.png)

Replace the constrained problem with an **unconstrained** one using a **barrier**:
$$
\max\; c^T x + \mu \cdot B(x), \qquad B(x) = \sum_{i=1}^{m} \ln(b_i - a_i^T x)
$$
- $\ln(b_i - a_i^T x) \to -\infty$ as $x$ approaches the wall $a_i^T x = b_i$, so the barrier **repels** $x$ from the boundary.
- **Large $\mu$**: barrier dominates → $x^*(\mu)$ sits deep inside.
- **Small $\mu$**: objective dominates → $x^*(\mu)$ approaches the true optimum.
- Start with large $\mu$, do a few Newton steps, shrink $\mu$ by a constant factor, repeat. At the end, "jump" to the optimal vertex/face.

$\mu$ decays exponentially, so there are logarithmically many rounds, each polynomial: **polynomial overall**, and competitive with simplex in practice.

---
## Pseudocode
```python
Simplex(LP):                       # high level
	v := some vertex of the feasible region
	loop:
		if some neighbour u of v has c·u > c·v:
			v := u
		else:
			return v               # local opt = global opt (convexity)

InteriorPoint(LP):                 # high level
	μ := large;  x := a point deep inside
	while μ not tiny:
		x := approx argmax  c·x + μ·Σ ln(bi − ai·x)    # few Newton steps from x
		μ := μ / constant
	return the vertex/face that x is converging to
```

### Running Time
| Algorithm | Worst case | In practice |
|---|---|---|
| Simplex | exponential | fast |
| Ellipsoid | **polynomial** in $n, m, B$ | slow |
| Interior-point | **polynomial** in $n, m, B$ | fast |

> All known poly-time LP algorithms depend on $B$ (number of bits), not just $n, m$. Whether a **strongly polynomial** LP algorithm (polynomial in $n, m$ only) exists is an **open question**.

---
## See Also
- [[Linear Programming]]
- [[Geometry of Linear Programs]]
- [[Reductions to LP]]
