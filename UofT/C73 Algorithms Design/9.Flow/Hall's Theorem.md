# Hall's Theorem
[[Hall's Theorem]] says exactly when a bipartite graph has a **perfect matching**: when no group of left nodes has fewer neighbours than members.

![image|500](https://notes-media.kthiha.com/Halls-Theorem/2466362859dde7598cae78609b4198b1.png)

---
## Formal Definition
### Perfect Matching
A matching $M$ is **perfect** if every node is matched.
- Needs $|X| = |Y|$, but that is **not enough** (see the picture above).

### Neighbourhood
- $N(u) = \{ v : \{ u,v \} \in E \}$
- For a set: $N(U) = \bigcup_{u \in U} N(u)$

### Theorem 5.15 (Hall)
> A bipartite graph $G = (\{ X,Y \}, E)$ with $|X| = |Y|$ has a perfect matching
> $$\iff \text{there is no } X' \subseteq X \text{ with } |X'| > |N(X')|$$

---
## Main Idea
- **Obvious direction (⇒)**: If $k$ left nodes only know $< k$ right nodes, someone gets left out.
- **Surprising direction (⇐)**: That is the **only** obstacle. If every group has enough neighbours, a perfect matching exists.

> **Exam use**: To show there's **no** perfect matching, exhibit one bad set $X'$ with $|X'| > |N(X')|$. That's a short certificate.

---
## Example
In the graph above:
- $X' = \{ b,c \}$, $N(X') = \{ e \}$
- $|X'| = 2 > 1 = |N(X')|$, so no perfect matching ✓
- Indeed, the max matching has size $3 < 4$ (see [[UofT/C73 Algorithms Design/9.Flow/Bipartite Matching]]).

---
## Finding the Bad Set (algorithm from the proof)
```python
HallViolator(G):                    # G = ({X,Y}, E), |X| = |Y|
	R := BipartiteMinVC(G)
	if |R| = |X|: return "perfect matching exists"
	return X - R                       # |N(X - R)| < |X - R|
```
On the example: $R = \{ a,d,e \}$, so $X - R = \{ b,c \}$ ✓

Running time: $O(mn)$, same as [[Bipartite Vertex Cover|min vertex cover]].

---
## Proof
### Strategy
> **(⇒)** Pigeonhole.
> **(⇐)** Contrapositive via [[Bipartite Vertex Cover|König]]: no perfect matching ⇒ small cover $R$ ⇒ $X - R$ is the bad set.

### (⇒) Only if
- Suppose $M$ is perfect but some $X'$ has $|X'| > |N(X')|$.
- Map each $x \in X'$ to its partner in $M$; every partner is in $N(X')$.
- More pigeons than holes, so two $x$'s share a partner. That contradicts $M$ being a matching.

### (⇐) If (contrapositive)
![image|600](https://notes-media.kthiha.com/Halls-Theorem/6244b910741b56538a67428cdfaf4ddc.png)

- No perfect matching, so max matching $|M| < |X|$.
- By König, a min cover $R$ has $|R| = |M| < |X|$.
- Split both sides:
$$
|X \cap R| + |Y \cap R| = |R| < |X| = |X \cap R| + |X - R| \implies |Y \cap R| < |X - R|
$$
- $R$ is a cover, so no edge joins $X - R$ to $Y - R$. Therefore $N(X - R) \subseteq Y \cap R$.
- Hence $|N(X - R)| \leq |Y \cap R| < |X - R|$. So $X' = X - R$ violates Hall. ∎

---
## See Also
- [[UofT/C73 Algorithms Design/9.Flow/Bipartite Matching]]
- [[Bipartite Vertex Cover]]
