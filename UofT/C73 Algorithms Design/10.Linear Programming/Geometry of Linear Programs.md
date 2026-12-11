# Geometry of Linear Programs
With 2 variables, an LP is a picture: constraints cut out a **convex polygon**, and the objective is a family of **parallel lines** we slide until they last touch it.

![image|650](https://notes-media.kthiha.com/Geometry-of-Linear-Programs/7c602b1ebd45cde491eb8c0307662351.png)

The same picture holds in any dimension (polygon → polytope, line → hyperplane). This is the intuition behind every LP algorithm.

---
## Formal Definition
### Running example: the farmer
Corn C1 earns 3, corn C2 earns 2 (per hectare). Resources: 40 h labour, 100 bags seed, 10 bags fertilizer.
- C1 needs 2 h, 1 seed, 1 fertilizer. C2 needs 1 h, 3 seed, 0 fertilizer.

$$
\begin{aligned}
\max\quad & 3x_1 + 2x_2 \\
\text{s.t.}\quad & 2x_1 + x_2 \le 40 && \text{(labour)}\\
& x_1 + 3x_2 \le 100 && \text{(seed)}\\
& x_1 \le 10 && \text{(fertilizer)}\\
& x_1, x_2 \ge 0
\end{aligned}
$$

### Key facts
- **Decision space**: $\mathbb{R}^n$ (here the plane $\mathbb{R}^2$).
- Each constraint $a^T x \le b$ is a **half-space** (half-plane in 2D).
- **Feasible region** = intersection of the half-spaces = a **convex polytope**.
- **Theorem 6.2**: if an LP has an optimal solution, then **at least one optimal solution is a vertex** (basic feasible solution).

---
## Main Idea
### Step 1: Constraints → half-planes → polygon
![image|900](https://notes-media.kthiha.com/Geometry-of-Linear-Programs/10b0173221bc9499df6d170b42d3dc22.png)

$2x_1 + x_2 \le 40$ is everything on or below the line $2x_1 + x_2 = 40$ (slope $-2$, $x_2$-intercept 40). Intersecting all five half-planes gives the pentagon with vertices
$$
(0,0),\ (10,0),\ (10,20),\ (4,32),\ (0, \tfrac{100}{3})
$$

### Step 2: Why the region is convex
![image|650](https://notes-media.kthiha.com/Geometry-of-Linear-Programs/3ad49c0b8abd9a965542aa9d231fdb3b.png)

If $a^T p \le b$ and $a^T q \le b$, then for any $\lambda \in [0,1]$,
$$
a^T(\lambda p + (1-\lambda) q) = \lambda\, a^T p + (1-\lambda)\, a^T q \le \lambda b + (1-\lambda) b = b
$$
So each half-plane is convex, and an intersection of convex sets is convex.

### Step 3: The objective as sliding lines
The points with profit $p$ form the line $3x_1 + 2x_2 = p$ (slope $-\tfrac32$, intercept $\tfrac p2$). Every $p$ gives a **parallel** line.
- $p < 0$: line misses the region.
- small $p$: line crosses the region (profit achievable).
- increase $p$ until the line is about to **lose contact**: $p = 76$, touching at $(4, 32)$.

$$
3(4) + 2(32) = 76 \quad \Rightarrow \quad \text{optimum } (4, 32)
$$

> **Linear-algebra view**: $c^T x = |c| \cdot (\text{length of the projection of } x \text{ onto } c)$. So we want the feasible point that "casts the longest shadow" in direction $c = (3,2)$.

### Step 4: Optima live at vertices
![image|800](https://notes-media.kthiha.com/Geometry-of-Linear-Programs/3eda27389d4148d793c492419a8c5ace.png)

- **Unique optimum**: $\max 3x_1 + 2x_2$ is best only at vertex $(4,32)$.
- **Infinitely many optima**: $\max 2x_1 + x_2$ is parallel to the labour line, so every point on the edge from $(4,32)$ to $(10,20)$ scores 40. That set still **includes two vertices**, as Theorem 6.2 says.

So we only ever need to search the finitely many **corners**.

### Higher dimensions
With 3 variables, constraints are half-**spaces**, the region is a convex **polyhedron**, and objective levels are parallel **planes**. In $n$ dimensions: hyperplanes, a convex **polytope**. Same story, no pictures.

---
## Pseudocode
Brute force from Theorem 6.2 (2D, for intuition only):
```python
BruteForceLP2D(constraints, c):
	best := None
	for each pair of constraint lines (Li, Lj):
		v := intersection of Li and Lj          # candidate vertex
		if v exists and v satisfies all constraints:
			if best is None or c·v > c·best:
				best := v
	return best      # unbounded / infeasible cases need extra checks
```
There can be exponentially many vertices in $n$ dimensions (a cube has $2^n$), so real algorithms are smarter; see [[LP Algorithms]].

---
## Proof
### Strategy (why "vertex optimum" is believable)
> Slide the objective hyperplane in direction $c$. The **last** contact with a convex polytope is a face of it (a vertex, edge, …). Every face contains a vertex, so some vertex is optimal.

### Why convexity matters
> In a **non-convex** region, a vertex can beat all its neighbours yet not be the best overall (a local optimum is not global). Convexity rules this out: if all neighbours of a vertex lie on the bad side of the objective hyperplane through it, the **whole** region does. The simplex method relies on exactly this.

---
## See Also
- [[Linear Programming]]
- [[LP Algorithms]]
- [[Integer Linear Programming]]
