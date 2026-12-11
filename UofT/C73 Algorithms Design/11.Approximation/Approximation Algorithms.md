# Approximation Algorithms
An **approximation algorithm** runs in **polynomial time** and always returns a **feasible** solution that is **provably close to optimal**. It's our main tool for NP-hard optimization problems.

![image|700](https://notes-media.kthiha.com/Approximation-Algorithms/2b67ff707f2ad8b192ae291657de652f.png)

We give up exactness (probably impossible in poly time, since P vs NP is open) but keep two guarantees: speed and quality.

---
## Formal Definition
Let $OPT(x)$ be the optimal value on input $x$, and $ALG(x)$ the value of the feasible solution that algorithm $A$ returns. $A$ is a **$c$-approximation algorithm** if, for **every** input $x$:
- **minimization**: $ALG(x) \le c \cdot OPT(x)$, where $c \ge 1$
- **maximization**: $ALG(x) \ge c \cdot OPT(x)$, where $c \le 1$

$c$ is the **approximation ratio**, the worst-case "degradation factor". The closer to 1, the better.

### Kinds of ratios
| Type | Example |
|---|---|
| **constant** $c$ | [[Approximate Vertex Cover|vertex cover]] (2), [[Minimum Makespan|makespan]] ($2 - \frac1m$, $\frac43 - \frac1{3m}$) |
| grows with $n$, e.g. $\ln n$ | [[Approximate Set Cover|set cover]] |
| **PTAS**: $1 \pm \varepsilon$ for any $\varepsilon > 0$ | discrete knapsack (running time grows as $\varepsilon \to 0$) |

> **PTAS** (polynomial-time approximation scheme) is the "gold standard": a *family* of algorithms, one for each $\varepsilon$, each polynomial in $n$.

---
## Main Idea
### Other ways to cope with NP-hard problems
- **Special cases**: e.g. vertex cover is poly-time in **bipartite** graphs ([[Bipartite Vertex Cover|König]]).
- **Heuristics** (no poly-time guarantee): branch-and-bound, backtracking, local search.
- **Approximation**: poly time **and** a quality guarantee. This chapter.

### The proof trick: bound OPT from below
![image|750](https://notes-media.kthiha.com/Approximation-Algorithms/671c151b3e63345a30f16815747ec0d8.png)

We can't compute $OPT$, so we find something computable that is **$\le OPT$** (for minimization) and show $ALG \le c \cdot$ that.

### Two questions for every algorithm
1. **Upper bound**: prove $ALG \le c \cdot OPT$ on every input.
2. **Tightness**: find inputs where $ALG = c \cdot OPT$ (or close), so the analysis can't be improved. Every algorithm in this folder has such an example.

> **Hardness of approximation**: for some problems even approximating within some factor is NP-hard (e.g. vertex cover within 1.3606, set cover within $(1 - o(1))\ln n$).

---
## Pseudocode
The general recipes used in this chapter:
```text
LP relaxation + rounding:
	write the problem as a 0-1 LP → relax xi ∈ {0,1} to 0 ≤ xi ≤ 1
	→ solve the LP in poly time → round x* to 0/1 → argue feasibility and ratio

Greedy:
	make the locally best choice each step → compare each step to what OPT must do
```

---
## Proof
### Strategy
> 1. **Feasible**: the output is always a valid solution.
> 2. **Polynomial**: count the steps.
> 3. **Ratio**: chain $ALG \le \dots \le c \cdot LB \le c \cdot OPT$, where $LB$ is a lower bound you can reason about.

---
## See Also
- [[Approximate Vertex Cover]]
- [[Approximate Set Cover]]
- [[Minimum Makespan]]
- [[Integer Linear Programming]] (LP relaxation)
