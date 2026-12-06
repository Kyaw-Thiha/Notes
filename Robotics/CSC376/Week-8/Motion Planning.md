# Motion Planning


---
## Definitions
Given an initial state $x(0) = x_{start}$ and a desired final state $x_{goal},$ find a time $T$ and a set of controls $u:[0,T] \to \mathcal{U}$ such that the motion satisfies $x(T) = x_{goal}$ and $q(t) \in \mathcal{C}_{free}$ for all $t \in [0,T]$.

---

### Preliminary
We can formally define as follows
$$
\begin{align*}
  \text{configuration} &: & q &\in \mathcal{C} \subseteq \mathbb{R}^n \\[6pt]
  \text{C-space}       &: & \mathcal{C} &= \mathcal{C}_{free} \cup \mathcal{C}_{obs} \\[6pt]
  \text{state}         &: & x &= q \in \mathcal{X} \\[6pt]
  \text{control input} &: & u &\in \mathcal{U}
\end{align*}
$$

---
## Path Planning vs Motion Planning
### Path Planning
This can be considered as subproblem of general [[Motion Planning|motion planning]].

> We are finding collision-free path $q(s), \ s \in [0,1]$ from a start configuration $q(0) = q_{start}$ to goal configuration $q(1) = q_{end}$. We do this without considering differential constraints arising from dynamics and control input $u$.

It assumes the path can be time-scaled into a feasible [[Robotics Trajectory Generation|trajectory]].

---
### Motion Planning
This is the general problem, and [[Motion Planning|path planning]] is a subproblem of it.

> We are given an initial state $x(0) = x_{start}$ and a desired final state $x_{goal}$. We find a time $T$ and a set of controls $u: [0, T] \to \mathcal{U}$ such that the motion satisfies $x(T) = x_{goal}$ and $q(t) \in \mathcal{C}_{free}$ for all $t \in [0, T]$. Unlike path planning, this includes time, states and control inputs, not just geometry.

Here $q \in \mathcal{C} \subseteq \mathbb{R}^n$ is the configuration, $\mathcal{C} = \mathcal{C}_{free} \cup \mathcal{C}_{obs}$ is the [[Config Space(C-Space)|C-space]], $x = q \in \mathcal{X}$ is the state, and $u \in \mathcal{U}$ is the control input.

---
## C-Space Representation
### Graph Representation
We can represent the [[Config Space(C-Space)|C-Space]] in [[Graph|graph]]. We can use it to denote discrete representations of possible robot motions specifically:
- **Node**: robot configuration.
- **Edge**: feasible motion between configurations.
- **Edge Weight**: cost associated with that motion.

Hence, [[Motion Planning|motion planning]] becomes a [[Graph|graph search]] of finding a minimum-cost sequence of configurations. Eg: Breath-first search, $A^{*}$.

---
### Config Space Obstacles
Its impractical to explicitly construct C-space obstacles due to geometric complexity and higher dimensional C-spaces. [[Motion Planning|Motion planner]] relies on existance of collision-detection algorithms.

---
#### Distance to Obstacles and Collision Detection
Given a C-obstacle $\mathcal{B}$ and a configuration $q$, let $d(q, \mathcal{B})$ be the distance between the robot and the obstacle, where
- $d(q, \mathcal{B}) > 0$: no contact with the obstacle
- $d(q, \mathcal{B}) = 0$: contact
- $d(q, \mathcal{B}) < 0$: penetration

**Distance-measurement algorithm**: returns $d(q, \mathcal{B})$
**Collision-detection algorithm**: returns a binary result

---
#### Distance Measurement
> Conservative approximation of robot and obstacles by bounding volumes. Then, we can grow robot/obstacles for safety distance. 

This acts as an implicit representation of [[Config Space(C-Space)|C-space obstacles]].

---
## Motion Planning Environment
### Static environment
- Obstacles remain stationary during robot motion.
- Collision-free $\mathcal{C}$-space is time-invariant.
- A path can be planned without considering changes in the environment.

---
### Dynamic environment
- Obstacles may move during robot motion.
- Collision-free $\mathcal{C}$-space changes with time.
- Planning must account for the temporal evolution of obstacles.

---
## Motion Planner Query Type

### Multi-query
Planner constructs a representation that can be reused for multiple start-goal queries.
Example: `Probabilistic Roadmap (PRM)`

### Single-query
Planner constructs a solution for one particular start-goal query.
Example: `Rapidly Exploring Random Tree (RRT)`

---
## Properties of Robot Motion Planners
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