# Minimum Makespan
Assign $n$ jobs to $m$ identical machines so the **last machine finishes as early as possible**. It's NP-hard, but **greedy** (give each job to the least-loaded machine) is a $(2 - \frac1m)$-approximation, and **longest-first** greedy improves this to $(\frac43 - \frac1{3m})$.

![image|650](https://notes-media.kthiha.com/Minimum-Makespan/75c016fb9f1c30d59573ed02c8fe737e.png)

---
## Formal Definition
- $m$ machines, $n$ jobs; job $j$ takes time $t_j$ on any machine.
- An **assignment** $A$ gives each job to exactly one machine: $A(i)$ = set of jobs on machine $i$.
- **Load** of machine $i$: $L_i = \sum_{j \in A(i)} t_j$.
- **Makespan**: $L = \max_i L_i$.

> **Input**: $m, n \in \mathbb{Z}^+$, $t_1, \dots, t_n \in \mathbb{Z}^+$.
> **Output**: an assignment with minimum makespan $L^*$.

---
## Main Idea
### Greedy (any order)
Go through the jobs in **any** order and give each to the **currently least-loaded** machine.

![image|750](https://notes-media.kthiha.com/Minimum-Makespan/010ad1f55cd124967a4485da5c7d8fb4.png)

The danger: a **long job arriving last** lands on top of a machine that is already full of short jobs.

### Two lower bounds on $L^*$
- **(1)** $t_j \le L^*$ for every $j$: every job runs somewhere.
- **(2)** $\sum_j t_j \le m L^*$: the average load can't exceed the maximum load.

### Longest-first (LPT)
Fix the danger: **sort jobs by decreasing length**, then run greedy. Long jobs get spread out first, and short jobs fill the gaps.

![image|800](https://notes-media.kthiha.com/Minimum-Makespan/db03b49f3d3baa9c0b649e61aa9c93dc.png)

Still not optimal (it's NP-hard, after all), but the worst case improves from $\approx 2$ to $\approx \frac43$.

### Online vs offline
Plain greedy is **online**: it assigns each job as it arrives, without seeing the future (like an OS scheduling tasks). Its ratio against the best offline schedule, the **competitive ratio**, is $2 - \frac1m$. LPT must see all jobs first to sort them.

---
## Pseudocode
```python
GreedyAssignment(m, n, t):
	for i := 1 to m: A(i) := ∅
	for each job j in any order:
		i := a least loaded machine        # min-heap keyed on load
		A(i) := A(i) ∪ {j}
	return A

LongestFirst(m, n, t):
	sort jobs so that t1 ≥ t2 ≥ ... ≥ tn
	return GreedyAssignment(m, n, t)   # in this order
```

### Running Time
- Greedy: $O(n \log m)$ with a heap of loads
- LPT: $O(n \log n + n \log m)$

---
## Proof (Greedy: Theorem 7.1)
### Strategy
> Look at the **critical job** $\ell$: the last job placed on the machine that ends up with the maximum load. **Before** $\ell$, that machine was the least loaded, so its load was at most the average (at most $L^*$ by (2)). **Adding** $\ell$ adds $t_\ell$, which is at most $L^*$ by (1).

![image|800](https://notes-media.kthiha.com/Minimum-Makespan/56fd0cc1c3cfa2dc2fcc21ee12b48e48.png)

### Observation (3)
Just before greedy assigns job $j$, the least-loaded machine has load $\le L^* - \frac{t_j}{m}$.

**Proof.** The minimum is at most the average:
$$
\min \text{load} \le \frac{\sum_{k<j} t_k}{m} \le \frac{\left(\sum_k t_k\right) - t_j}{m} \le \frac{mL^* - t_j}{m} = L^* - \frac{t_j}{m}
$$
using (2). ∎

### Theorem 7.1: $L_g \le (2 - \frac1m)L^*$
Let $\ell$ be the critical job.
$$
\begin{aligned}
L_g &\le \left(L^* - \tfrac{t_\ell}{m}\right) + t_\ell && \text{by (3)}\\
&= L^* + t_\ell\left(1 - \tfrac1m\right) \\
&\le L^* + L^*\left(1 - \tfrac1m\right) && \text{by (1)}\\
&= \left(2 - \tfrac1m\right) L^*
\end{aligned}
$$
∎

### Tightness
![image|800](https://notes-media.kthiha.com/Minimum-Makespan/6c376f4a95e337cf6772d90beed84859.png)

$m(m-1)$ unit jobs followed by one job of length $m$: greedy gets $(m-1) + m = 2m - 1$, while the optimum is $m$. Ratio $\frac{2m-1}{m} = 2 - \frac1m$.

---
## Proof (LPT: Theorem 7.2)
### Statement
$$
L_{lf} \le \left(\tfrac43 - \tfrac1{3m}\right) L^*
$$

### Strategy
> WLOG the critical job is the **last (shortest)** job $n$: dropping later jobs doesn't change LPT's makespan and can only lower $L^*$. Then split on how long that job is.
> - **Short** ($t_n \le L^*/3$): same calculation as greedy, with $t_n \le L^*/3$ instead of $t_n \le L^*$.
> - **Long** ($t_n > L^*/3$): every job is $> L^*/3$, so at most 2 jobs fit per machine, and LPT turns out to be **optimal**.

### Case 1: $t_n \le L^*/3$
$$
\begin{aligned}
L_{lf} &\le \left(L^* - \tfrac{t_n}{m}\right) + t_n = L^* + t_n\left(1 - \tfrac1m\right) \\
&\le L^* + \tfrac{L^*}{3}\left(1 - \tfrac1m\right) = \left(\tfrac43 - \tfrac1{3m}\right) L^*
\end{aligned}
$$

### Case 2: $t_n > L^*/3$ (LPT is optimal)
![image|800](https://notes-media.kthiha.com/Minimum-Makespan/6342fc9e2b42801040cf21e3f9deefbf.png)

- 3 jobs would exceed $L^*$, so an optimal $A^*$ has **at most 2 jobs per machine** ($n \le 2m$). If $n \le m$, LPT is clearly optimal, so assume $n > m$.
- WLOG $A^*$ has: **singletons** (1 job) before **doubles** (2 jobs); longer jobs **non-increasing** by machine index; and the shorter jobs of doubles **non-decreasing**. An **exchange argument** fixes any inversion: swapping the short jobs of two adjacent doubles keeps both loads $\le L^*$.
- LPT places the first $m$ jobs one per machine, then keeps adding to the least-loaded machine, which builds this same shape.
- **Can LPT put 3 jobs $p, q, r$ on one machine?** If so, by counting singletons, some machine $s$ is a singleton in LPT but a double in $A^*$. Its job $j$ satisfied $t_j \ge t_p + t_q > \frac{2L^*}{3}$ (otherwise LPT would have put $r$ on $s$). But in $A^*$, $j$ shares machine $s$ with another job of length $> \frac{L^*}{3}$, so that load is $> L^*$. Contradiction.
- So LPT produces $A^*$ (up to renaming machines), and is optimal. ∎

### Tightness
The example $5,5,4,4,3,3,3$ on $m = 3$ gives LPT $= 11$ vs $OPT = 9$, and $11 = (\frac43 - \frac19) \cdot 9$. This generalizes to any odd $m$ (2 jobs each of length $2m-1, \dots, m+1$, then 3 jobs of length $m$): $\frac{4m-1}{3m}$.

---
## See Also
- [[Approximation Algorithms]]
- [[Greedy Algorithm]]
- [[Minimum Lateness Scheduling]]
