# 
```python
BIPARTITE_MATCHING(G):
	𝒇 := flow net corresponding to G              O(n + m) where m ∈ Ω(n) => O(m)
	f := FF(𝒇)                                    O(mn)
	M := { {x,y}: x ∈ X, y ∈ Y, and f(x,y) = 1}   O(m)
	return M                                   => O(mn)
```

---
## Proof 
### Claims
Let $G = (\{ X,Y \}, \ E)$ be a bipartite graph, and $\mathcal{f}$ be corresponding flow network.
- $(a)$ For any integral flow of $\mathcal{f}$, the set $M_{f} = \{  { {x,y}: x \in X, y \in Y, and f(x,y) = 1} \}$  is a matching of G, of size $\mathcal{V}(f)$
- $(b)$ For any matching $M$ of $G$, the function 

$$
f(e)_{M} = \begin{cases}
1, & \text{if e is on  a } s\to x\to y \to t \text{ path } s.t. \ \{ x,y \} \in M
\\[6pt]
0, & o.w.
\end{cases}
$$
is an integer flow of $\mathcal{f}$ of value $|M|$.

---
### Proof of (a)
$(a)$ Suppose $M_{f}$ is not a matching. Then, we have
$$
\begin{align}
\text{either} \qquad \{ x,y \}, \{ x,y' \} \in M_{f} \text{ where } y \neq y'
\\[6pt]
\text{or} \qquad \{ x,y \}, \{ x',y \} \in M_{f} \text{ where } x \neq x'
\end{align}
$$

Next, we have
$$
\begin{aligned}
v(f) &= \sum_{e \,\in\, \text{out}(X) \,\cap\, \text{in}(Y)} f(e) \;-\; \underbrace{\underset{\vphantom{a}}{\boxed{\displaystyle\sum_{e \,\in\, \text{out}(Y) \,\cap\, \text{in}(X)} f(e)}}}_{0} \\
&= |M_f|
\end{aligned}
$$

---
### Proof of (b)
Violation of Conservation

---
By $(a),$ $|M| = \mathcal{V}(f)$.
By $(b),$ there is no matching $M'$ $s.t.$ $|M'| > \mathcal{V}(f)$

![image|700](https://notes-media.kthiha.com/Flow-Network/9520a3782d3914dd0ed06952f84bfe8b.png)

---

