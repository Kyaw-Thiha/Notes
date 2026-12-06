# Properties of Robot Motion Planners
### Properties
Distinguishing properties of a motion planner:
- **Online vs. offline:** whether the plan is computed while the robot is moving or beforehand
- **"Anytime" planning:** the planner can return a valid solution at any point and keep improving it while time remains
- **Optimal vs. satisfactory**
  - **Optimal:** reaches the goal and minimizes a cost function, e.g. time-optimal motion, minimum effort, maximum distance to obstacles
  - **Satisfactory:** reaches the goal with any feasible solution, without minimizing a cost
- **Computational complexity:** how the planner's computation scales with problem size, e.g. the number of dof ($k^n$ grid cells)

---
### Planner Property
> **Complete**
> If a solution exists, it finds one; otherwise, it reports failure.

> **Semi-Complete**
> If a solution exists, it finds one; otherwise, it may run forever.

> **Resolution complete**
> If a solution exists, it finds one; otherwise, it terminates and reports that no solution within a specified resolution exists.

> **Probabilistically complete**
> If a solution exists, the probability that it will be found tends to one as the number of iterations tends to infinity.

Note that the above properties are ordered in decreasing computational complexity. 

---
## Complete Motion Planning
Has exact representation of the free [[Config Space(C-Space)|C-Space]] $\mathcal{C}_{free}$ which is mathematically and algorithmically sophisticated. For most robots impractical, but for simple robots achievable.

### Roadmap Graph
A [[#Roadmap Graph|roadmap]] $\mathcal{R}$ satisfies 
- **Reachability**: from every point $q \in \mathcal{C}_{free}$,  free path to a point $q' \in \mathcal{R}$ can be found. 
- **Connectivity**: for each connected component of $\mathcal{C}_{free}$, there is one connected component of $\mathcal{R}$.

---