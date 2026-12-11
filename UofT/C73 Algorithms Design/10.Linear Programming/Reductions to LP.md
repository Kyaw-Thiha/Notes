# Reductions to LP
To solve problem A, **translate** each instance into an LP, solve it with a poly-time LP solver, and **translate** the optimal solution back.

![image|800](https://notes-media.kthiha.com/Reductions-to-LP/770017a98061a484de47b11258719c78.png)

We don't get one LP for *all* instances. We get an **algorithm that builds** an LP for each instance.

---
## Formal Definition
A reduction from A to LP consists of:
1. **Input transform**: instance of A → LP (variables, objective, constraints)
2. **LP solver**: e.g. interior-point (polynomial in $n, m, B$)
3. **Output transform**: optimal $x^*$ → answer to A

> For a **poly-time** algorithm for A, all three boxes must run in polynomial time. In particular, the LP built must have **polynomial size**.

### Designing the LP
- The comment "$x_e$ = traffic on edge $e$" is **not** a constraint. Only the constraints make the variables behave.
- Constraints must say **everything needed** (so any feasible $x$ is a valid answer) and **nothing more** (so they don't cut off the true optimum).

---
## Main Idea
### 1. Maximum Flow
![image|750](https://notes-media.kthiha.com/Reductions-to-LP/88f1a981cab01a3c90a0095f0123e5f0.png)

Given $\mathcal{F} = (G, s, t, c)$ with $G = (V,E)$:
- **Variables**: $x_e$ for each $e \in E$ (traffic on $e$)
- **Objective**: $\max \sum_{e \in \text{out}(s)} x_e$
- **Constraints**:
	- $(1)$ $x_e \ge 0$ for all $e$
	- $(2)$ $x_e \le c(e)$ for all $e$ (capacity)
	- $(3)$ $\sum_{e \in \text{in}(v)} x_e - \sum_{e \in \text{out}(v)} x_e = 0$ for all $v \in V - \{ s,t \}$ (conservation)

Size: $m$ variables, $2m + (n-2)$ constraints. Output: $f(e) = x^*_e$.

> Ford-Fulkerson-style algorithms are much faster. This reduction just shows the method on a familiar problem.

### 2. Minimum-Cost Flow
Each edge also has a cost $\kappa(e) \ge 0$ per unit; we must ship exactly $d$ units from $s$ to $t$ as cheaply as possible.
- **Variables**: $x_e$ for each $e$
- **Objective**: $\min \sum_{e} \kappa(e)\, x_e$
- **Constraints**: $(1)$–$(3)$ as in max flow, plus
	- $(4)$ $\sum_{e \in \text{out}(s)} x_e = d$

Only **one new constraint** and a new objective. The specialized algorithms for these two problems look nothing alike, which shows how flexible LP is.

### 3. Transportation Problem
![image|750](https://notes-media.kthiha.com/Reductions-to-LP/d68e1d6e3491e8e8f53b77cc686f1ffe.png)

$m$ suppliers (supplier $i$ makes $s_i$), $n$ consumers (consumer $j$ needs $d_j$), cost $c_{ij}$ per unit shipped $i \to j$.
- **Variables**: $x_{ij}$ = amount shipped from $i$ to $j$
- **Objective**: $\min \sum_{i,j} c_{ij} x_{ij}$
- **Constraints**: $x_{ij} \ge 0$; $\sum_j x_{ij} \le s_i$ (supply); $\sum_i x_{ij} \ge d_j$ (demand)

Feasible $\iff \sum_i s_i \ge \sum_j d_j$. Always bounded, since cost $\ge 0$.

### 4. Shortest Paths
Two different LPs (SPLP1, SPLP2): see [[Shortest Paths as LP]].

### 5. Linear Regression (least absolute error)
![image|700](https://notes-media.kthiha.com/Reductions-to-LP/68ef9a9b9d12bbdb4db83ca9ce858446.png)

Observations $(a_i, y_i)$ with $a_i \in \mathbb{R}^d$, $i \in [1..m]$. Find $\beta_0, \dots, \beta_d$ for $f(x) = \beta_0 + \sum_j \beta_j x_j$ minimizing
$$
\sum_{i=1}^{m} E_i, \qquad E_i = \Big| \big(\beta_0 + \textstyle\sum_j \beta_j a_{ij}\big) - y_i \Big|
$$
The objective has $|\cdot|$, which is **not linear**.

**Trick**: $|F| = \max(F, -F)$, so minimizing $|F|$ = minimizing a new variable $Z$ with $Z \ge F$ and $Z \ge -F$.

![image|650](https://notes-media.kthiha.com/Reductions-to-LP/48209aa276a63982b45a3378f527dc01.png)

- **Variables**: $\beta_0, \dots, \beta_d$ and $Z_1, \dots, Z_m$
- **Objective**: $\min \sum_i Z_i$
- **Constraints**, for each $i$:
$$
Z_i \ge \Big(\beta_0 + \sum_j \beta_j a_{ij}\Big) - y_i, \qquad Z_i \ge -\Big(\Big(\beta_0 + \sum_j \beta_j a_{ij}\Big) - y_i\Big)
$$

Size: $m + d + 1$ variables, $2m$ constraints (polynomial). Read off the $\beta$'s and ignore the $Z$'s.

> This only works for **absolute** error. Least squares ($\sum E_i^2$) is not linear.

---
## Pseudocode
```python
MaxFlowViaLP(G, s, t, c):
	LP := variables x_e for e in E
	      maximize Σ_{e in out(s)} x_e
	      subject to 0 ≤ x_e ≤ c(e)                 for all e
	                 Σ_{in(v)} x_e − Σ_{out(v)} x_e = 0   for all v ≠ s, t
	x* := LPSolve(LP)                  # interior-point: polynomial
	return f where f(e) = x*_e
```

---
## Proof
### Strategy (same template for every reduction)
> 1. **Feasible ⇒ valid**: every feasible solution of the LP translates to a valid answer for A (constraints say *everything needed*).
> 2. **Valid ⇒ feasible**: every valid answer for A translates to a feasible LP solution with the **same objective value** (constraints say *nothing more*).
> 3. So the optimum of the LP = the optimum of A.

### Max flow
- $x^*$ is feasible, so $f(e) = x^*_e$ satisfies capacity (1)(2) and conservation (3): **$f$ is a flow**, with $\mathcal{V}(f) = $ objective.
- Every flow $f'$ gives a feasible $x' = f'$ with objective $\mathcal{V}(f')$. Since $x^*$ is optimal, $\mathcal{V}(f) \ge \mathcal{V}(f')$: **$f$ is a max flow**. ∎

### Regression trick
- At any feasible point, $Z_i \ge \max(F_i, -F_i) = E_i$, so $\sum Z_i \ge \sum E_i$.
- At an optimum each $Z_i$ is pushed down to exactly $E_i$ (otherwise lowering $Z_i$ improves the objective).
- So the optimal LP value = the minimum absolute error, at the same $\beta$'s. ∎

---
## See Also
- [[Linear Programming]]
- [[Shortest Paths as LP]]
- [[Integer Linear Programming]]
- [[Maximum Flow Problem]]
- [[Edge-Disjoint Paths]] (flow decomposition)
