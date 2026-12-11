# Linear Programming
A **linear program (LP)** picks real values for some variables to maximize or minimize a **linear** objective, subject to **linear** equality/inequality constraints.

![image|650](https://notes-media.kthiha.com/Linear-Programming/945f9c803816bdab5dda5592f2076e1a.png)

"Programming" here means *planning* (as in dynamic programming), not code. LP is a very expressive "language": many optimization problems can be written as LPs and handed to an off-the-shelf solver.

---
## Formal Definition
An LP has three ingredients:
- **Variables** $x_1, \dots, x_n \in \mathbb{R}$
- **Objective function** $\sum_{j=1}^{n} c_j x_j$, to be maximized or minimized
- **Constraints**, $m$ of them, each of the form
$$
\sum_{j=1}^{n} a_{ij} x_j \;\; \{ =, \le, \ge \} \;\; b_i
$$

### Standard Max Form (Definition 6.1)
- objective is **maximized**
- every variable is **non-negative**
- every other constraint is a **$\le$**-inequality

$$
\max\; c^T x \quad \text{subject to} \quad Ax \le b,\;\; x \ge 0
$$
where $c \in \mathbb{R}^n$, $b \in \mathbb{R}^m$, $A$ is $m \times n$, and $\le$ between vectors is component-wise.

> **Standard min form**: $\min\; c^T x$ subject to $Ax \ge b,\; x \ge 0$.

> **Input**: $c \in \mathbb{R}^n$, $b \in \mathbb{R}^m$, $A \in \mathbb{R}^{m \times n}$.
> **Output**: $x \in \mathbb{R}^n$ maximizing $c^T x$ with $Ax \le b,\ x \ge 0$ (or a flag saying *infeasible* / *unbounded*).
> **Input size**: $n$ variables, $m$ constraints, and $B$ = bits needed to write $c, b, A$.

---
## Main Idea
### Reading an LP
![image|600](https://notes-media.kthiha.com/Linear-Programming/89f4c6b9d37d83e7e18e89f929c209f2.png)

Each piece must be **linear**: no $x_1 x_2$, no $|x|$, no $\max(\cdot)$, no "$x$ is an integer". (These sometimes *can* be rewritten as linear constraints with tricks; see [[Reductions to LP]].)

### Example 1: Diet problem (cost minimization)
Foods $F_1..F_n$ with cost $c_j$ per unit; food $F_j$ gives $a_{ij}$ units of nutrient $N_i$; a person needs $\ge b_i$ of $N_i$.
- Variables: $x_j$ = amount of food $F_j$
- Objective: $\min \sum_j c_j x_j$
- Constraints: $\sum_j a_{ij} x_j \ge b_i$ for each nutrient, and $x_j \ge 0$

This is already in **standard min form**.

### Example 2: Product selection (profit maximization)
Products $P_1..P_n$ with profit $c_j$; making one unit uses $a_{ij}$ of resource $R_i$; only $b_i$ of $R_i$ is available.
- Variables: $x_j$ = amount of product $P_j$
- Objective: $\max \sum_j c_j x_j$
- Constraints: $\sum_j a_{ij} x_j \le b_i$, and $x_j \ge 0$

This is already in **standard max form**. The farmer in [[Geometry of Linear Programs]] is a 2-variable instance.

### Converting to standard form
![image|650](https://notes-media.kthiha.com/Linear-Programming/b732373f60e2f5590aab595c00e8428d.png)

At most **doubles** the number of variables and constraints, so the size stays polynomial.

### Outcomes
![image|750](https://notes-media.kthiha.com/Linear-Programming/1d6f60c98219db0e033798b596c52576.png)

| Outcome | Meaning |
|---|---|
| **feasible & bounded** | there is an optimal solution |
| **infeasible** | feasible region is empty ("over-constrained") |
| **unbounded** | feasible, but the objective can be made arbitrarily good ("under-constrained") |

---
## Terminology
- **Solution**: any assignment of reals to the variables
- **Feasible solution**: satisfies all constraints
- **Feasible region**: set of feasible solutions (a convex polytope)
- **Basic feasible solution**: a **vertex** of the feasible region
- **Optimal solution**: a feasible solution with the best objective value
- **Value / cost**: objective value of a solution (cost if minimizing)
- **Optimal value**: value of an optimal solution

---
## Pseudocode
An LP solver is a black box. What you write is the **LP itself**:
```text
Variables:   x1, ..., xn            (what each one means is a comment, not a constraint)
Objective:   maximize / minimize  Σ cj xj
Constraints: Σ aij xj (≤ | = | ≥) bi     for i = 1..m
```
Solved in **polynomial time** in $n, m, B$ by the ellipsoid or interior-point method; see [[LP Algorithms]].

> Real values only. Requiring integers gives [[Integer Linear Programming]], which is NP-hard.

---
## See Also
- [[Geometry of Linear Programs]]
- [[LP Algorithms]]
- [[Reductions to LP]]
- [[Shortest Paths as LP]]
- [[Integer Linear Programming]]
