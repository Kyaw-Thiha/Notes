# Integer Linear Programming
**Integer linear programming (ILP)** is linear programming with the extra rule that **every variable must be an integer**. Its special case **0-1 LP** allows only the values 0 and 1.

![image|700](https://notes-media.kthiha.com/Integer-Linear-Programming/741fb64cc9e541d988bcbf317b658809.png)

That one extra rule changes everything: LP is polynomial, but ILP and 0-1 LP are **NP-hard**. They are still extremely useful as a modelling language for hard problems.

---
## Formal Definition
$$
\max\; c^T x \quad \text{s.t.} \quad Ax \le b,\;\; x \ge 0,\;\; x \in \mathbb{Z}^n \qquad (\text{0-1 LP: } x \in \{ 0,1 \}^n)
$$
- "$x_i \in \mathbb{Z}$" and "$x_i \in \{ 0,1 \}$" are **not** linear constraints.
- **LP relaxation**: drop the integrality rule (for 0-1 LP, replace $x_i \in \{ 0,1 \}$ by $0 \le x_i \le 1$).

> **NP-hard**: no polynomial-time algorithm is known, and ILP, 0-1 LP and many other problems all reduce to one another in polynomial time. If one of them is in P, all of them are.

---
## Main Idea
### What breaks compared to LP
- The optimum need **not** be a vertex, or even lie on the boundary.
- **Rounding** the LP optimum can give an **infeasible** point, or one far from optimal.

**Example** (diagram above): $\max y$ s.t. $y \le x + 1$, $x + y \le 4$, $x, y \ge 0$.
- LP optimum: $(1.5, 2.5)$, value $2.5$
- Round to $(2, 3)$: $2 + 3 = 5 > 4$, **infeasible**
- ILP optimum: value $2$ at $(1,2)$ or $(2,2)$, which are **not vertices** of the region

> Rounding LP solutions is still a great tool for **approximation algorithms** (next chapter).

### Reduction 1: 0-1 Knapsack
> **Input**: values $v_i$, weights $w_i$, capacity $C$. **Output**: $S \subseteq [1..n]$ maximizing $\sum_{i \in S} v_i$ with $\sum_{i \in S} w_i \le C$.

- **Variables**: $x_i$ ($1$ = item $i$ taken)
- **Objective**: $\max \sum_i v_i x_i$
- **Constraints**: $(1)$ $\sum_i w_i x_i \le C$, and $(2)$ $x_i \in \{ 0,1 \}$

Output $S^* = \{ i : x^*_i = 1 \}$.

![image|750](https://notes-media.kthiha.com/Integer-Linear-Programming/80f9eba66a723961d305a85ed8371c34.png)

Relaxing (2) to $0 \le x_i \le 1$ gives the **fractional knapsack** LP. Its value (240) is an upper bound on the 0-1 optimum (220), and rounding its solution down (160) can be far from optimal. Fractional knapsack is solved faster by [[Fractional Knapsack|greedy]].

### Reduction 2: Facility Location
- Sites $i \in [1..n]$; opening site $i$ costs $f_i$.
- Clients $j \in [1..m]$; serving client $j$ from site $i$ costs $c_{ji}$.
- Choose sites to open and assign **each client to exactly one open site**, minimizing facility cost + service cost.

![image|750](https://notes-media.kthiha.com/Integer-Linear-Programming/9959f0d8175c9d752465604aca32b119.png)

- **Variables**: $x_i$ (site $i$ open), $y_{ji}$ (client $j$ assigned to site $i$)
- **Objective**: $\displaystyle \min \underbrace{\sum_i f_i x_i}_{\text{facility cost}} + \underbrace{\sum_{j,i} c_{ji}\, y_{ji}}_{\text{service cost}}$
- **Constraints**:
	- $(1)$ $\sum_i y_{ji} = 1$ for each $j$ (exactly one site per client)
	- $(2)$ $y_{ji} \le x_i$ for all $j, i$ (only assign to open sites)
	- $(3)$ $x_i, y_{ji} \in \{ 0,1 \}$

> **Rookie (fatal) error**: writing (2) as $y_{ji} \to x_i$ or $\lnot y_{ji} \lor x_i$. Logic formulas are **not** linear inequalities. With 0/1 variables, the inequality $y \le x$ says exactly the same thing.

| $y$ | $x$ | $y \le x$? | "$y \Rightarrow x$"? |
|---|---|---|---|
| 0 | 0 | ✓ | ✓ |
| 0 | 1 | ✓ | ✓ |
| 1 | 0 | ✗ | ✗ |
| 1 | 1 | ✓ | ✓ |

Easy variations, each just one more linear constraint:
- budget: $\sum_i f_i x_i \le b$
- capacity of site $i$: $\sum_j y_{ji} \le r_i$
- balance between sites $i, i'$: $\big|\sum_j y_{ji} - \sum_j y_{ji'}\big| \le k$, written as two inequalities

---
## Pseudocode
```python
KnapsackVia01LP(v, w, C):
	ILP := variables x_1..x_n
	       maximize Σ v_i x_i
	       subject to Σ w_i x_i ≤ C
	                  x_i ∈ {0, 1}
	x* := ILPSolve(ILP)          # exponential worst case (NP-hard); good heuristics in practice
	return { i : x*_i = 1 }
```
Specialized ILP solvers use heuristics to skip large parts of the search space, and work well on many real instances despite the exponential worst case.

---
## Proof
### Strategy
> Same two-way correspondence as in [[Reductions to LP]], but between **0/1 vectors** and **sets**: feasible 0/1 vectors ↔ valid answers, with equal objective values.

### Knapsack
- **Feasible ⇒ valid**: (1) says the chosen items fit, so $S^*$ is feasible with value $= \sum v_i x^*_i$.
- **Valid ⇒ feasible**: any feasible set $S$ gives $x_i = [i \in S]$, which satisfies (1)(2) with the same value.
- So if a better $S$ existed, its vector would beat $x^*$, contradicting optimality. ∎

### Facility location
- (1) + (3): each client has exactly one $y_{ji} = 1$, so it is assigned to exactly one site.
- (2): if $y_{ji} = 1$ then $x_i = 1$, so the site is open.
- The objective equals the facility cost + service cost of that solution, and every valid solution arises this way. ∎

---
## See Also
- [[Linear Programming]]
- [[Reductions to LP]]
- [[Fractional Knapsack]]
