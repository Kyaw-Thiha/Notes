# Approximate Set Cover
Minimum set cover asks for the fewest sets whose union is everything. **Greedy** (always take the set covering the most still-uncovered elements) is a **$\ln n$-approximation**, and that is essentially the best possible in polynomial time.

![image|650](https://notes-media.kthiha.com/Approximate-Set-Cover/7afe337a06d65bffcd7e486bed43514e.png)

---
## Formal Definition
> **Input**: a finite set $U = \{ a_1, \dots, a_n \}$ and a collection $S = \{ A_1, \dots, A_m \}$ of subsets of $U$ with $\bigcup_j A_j = U$.
> **Output**: a minimum-size $C \subseteq S$ that is a **cover**: $\bigcup_{A \in C} A = U$.

- NP-hard, because it **generalizes vertex cover**: take $U = E$ and, for each node $u$, the set of edges incident to $u$.
- **Weighted version**: sets have weights, and we minimize total weight.

---
## Main Idea
### Greedy
Repeat until everything is covered: pick the set that covers the **most uncovered** elements.

### Example (also the tight example)
$n = 14$ elements in a $2 \times 7$ grid. **Side sets** $S_1, S_2$ are the two rows (7 each). **Middle sets** $B_8, B_4, B_2$ are blocks of 4, 2 and 1 columns.

![image|900](https://notes-media.kthiha.com/Approximate-Set-Cover/85f18c9f6343b689cb269042bf7e1d08.png)

| Step | Uncovered | Best middle set | Each side set | Pick |
|---|---|---|---|---|
| 1 | 14 | $B_8$: **8** | 7 | $B_8$ |
| 2 | 6 | $B_4$: **4** | 3 | $B_4$ |
| 3 | 2 | $B_2$: **2** | 1 | $B_2$ |

Greedy returns 3 sets, but $\{ S_1, S_2 \}$ has 2. Generalizing to $n = 2^k - 2$: greedy uses $k - 1 = \log_2 n - 1$ sets vs $OPT = 2$, a ratio of $\Theta(\log n)$. So the $\ln n$ bound is **tight up to a constant**.

### Why uncovered elements shrink fast
![image|800](https://notes-media.kthiha.com/Approximate-Set-Cover/6e5c06eae53c8d4272c1088b72c5f20b.png)

Let $\ell = |C^*|$. OPT covers whatever is left with $\ell$ sets, so one of them covers at least a $\tfrac1\ell$ fraction of it, and greedy does at least as well. So each step removes at least a $\tfrac1\ell$ fraction of what remains: **exponential decay**.

---
## Pseudocode
```python
GreedySetCover(U, S):
	C := ∅                    # partial cover
	R := U                    # uncovered elements
	while R ≠ ∅:
		let A ∈ S maximize |A ∩ R|
		C := C ∪ {A}
		R := R − A
	return C
```

### Running Time
At most $n$ iterations (each covers $\ge 1$ new element), and each scans all $m$ sets in $O(mn)$:
$$
O(mn^2)
$$

> **Weighted greedy**: pick $A$ maximizing $|A \cap R| / wt(A)$ (most new elements per unit cost). It gets a similar ratio, but the analysis is beyond the course.

---
## Proof
### Strategy
> Compare each greedy step to OPT: since OPT's $\ell$ sets cover the remaining $R_{i-1}$, greedy's choice covers $\ge |R_{i-1}|/\ell$ of it. So $|R_i| \le n(1 - \tfrac1\ell)^i < n e^{-i/\ell}$, which drops below 1 once $i = \ell \ln n$.

### Theorem
$|C| \le \ln n \cdot |C^*|$.

**Notation**: $R_i$ = uncovered elements after iteration $i$ ($R_0 = U$), and $A_i$ = set picked in iteration $i$.

**Claim**: $|R_i| \le |R_{i-1}|\,(1 - \tfrac1\ell)$.
- The $\ell$ sets of $C^*$ together cover $R_{i-1}$, so some $A \in C^*$ covers $\ge |R_{i-1}|/\ell$ of its elements (otherwise all $\ell$ sets together would miss some).
- Greedy picks $A_i$ maximizing $|A_i \cap R_{i-1}|$, so $|A_i \cap R_{i-1}| \ge |R_{i-1}|/\ell$.
- So $|R_i| = |R_{i-1}| - |A_i \cap R_{i-1}| \le |R_{i-1}|(1 - \tfrac1\ell)$. ∎

**Unroll** (induction, with $|R_0| = n$):
$$
|R_i| \le n \left(1 - \tfrac1\ell\right)^i
$$

**Use** $1 - x \le e^{-x}$, strict for $x \ne 0$. If no single set is all of $U$, then $\ell \ge 2$, so
$$
|R_i| < n\, e^{-i/\ell}
$$

At $i = \ell \ln n$: $|R_i| < n e^{-\ln n} = 1$, so $R_i = \emptyset$. The loop runs at most $\ell \ln n$ times, and each iteration adds one set:
$$
|C| \le \ell \ln n = \ln n \cdot |C^*|
$$
∎

---
## Notes
- Approximating set cover within $(1 - o(1))\ln n$ is NP-hard, so greedy is essentially optimal.
- Applying the same greedy to vertex cover only gives $\ln n$, worse than the factor 2 from [[Approximate Vertex Cover]].

---
## See Also
- [[Approximation Algorithms]]
- [[Approximate Vertex Cover]]
- [[Greedy Algorithm]]
