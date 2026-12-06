# Null Space Motion (Self-Motion)
A [[Null Space Motion|Null Space Motion]] is [[Config Space(C-Space)|robot configurations]] in [[Joint|joint space]] that does not change or affect the end-effector in the task space. 

![image|500](https://notes-media.kthiha.com/Differential-Inverse-Kinematics/f9b5b1725aa58f277a6c0a0b04047a49.png)

---
## Generating Self-Motion
![image|400](https://notes-media.kthiha.com/Null-Space-Motion/548f9b20a4c810e29aeec3a0561af126.png)

---
### General Solution for Redundant Robots
Given a robot configuration 𝜃, compute $J(\theta)$ and determine $\mathcal{N}(J)$.

![image|350](https://notes-media.kthiha.com/Null-Space-Motion/1953dfc25d21a2436f59c92198087a41.png)

Any $\dot{\theta}_{zero} \in \mathcal{N}(J)$ will result in a nullspace motion of the robot in its current configuration, $i.e$ $J(\theta) \ \dot{\theta}_{zero} = 0$.

$$
\mathcal{V} = J(\theta) \ \dot{\theta} + J(\theta) \ \dot{\theta}_{zero}
$$

---
### Generate Null Space Motions Systematically
Consider a matrix $\mathcal{P}$ as a projection matrix such that
$$
\mathcal{R}(\mathcal{P}) = \mathcal{N}(J)
$$
and let $\dot{\theta}^{*}$ be a solution of 
$$
\mathcal{V}_{d} = J(\theta) \dot{\theta}
$$
Then, we have
$$
\dot{\theta} = \dot{\theta}^{*} + \mathcal{P} \dot{\theta}_{pref}
$$
where $\dot{\theta}_{pref}$ is an arbitrary vector, is also a solution.

---
## The Three Questions
Given the equation $\dot{\theta} = \dot{\theta}^{*} + \mathcal{P} \ \dot{\theta}_{pref}$, we have three questions to consider.

![image|400](https://notes-media.kthiha.com/Null-Space-Motion/1bcbb5b8fd89acc7a4ca6411dec4be24.png)

---
### 1. Selecting Particular Solution
Consider it as optimization of a cost function in the joint velocities, subject to the constraint given by differential kinematics equations.

$$
\theta^{*} = \arg\min_{\theta}\; h(\theta)
\quad \text{s.t.} \quad
\mathcal{V}_d = J(\theta) \dot{\theta}
$$

---
#### Pseudoinverse
We can use [[Moore-Penrose Pseudoinverse]] as follows for solving the optimization.

![image|500](https://notes-media.kthiha.com/Null-Space-Motion/fc134dae84fc07a6f1c7b4c1559797f9.png)

---
#### Weighted Pseudoinverse
We could weigh the [[Moore-Penrose Pseudoinverse|pseudoinverse]] to have some joints be used less than others.

![image|350](https://notes-media.kthiha.com/Null-Space-Motion/4262e26f313e384c09a0adbd9a63243c.png)

---
#### Example
![image|400](https://notes-media.kthiha.com/Null-Space-Motion/9adb5aae8f9dfbcde6d0e6624523dcac.png)

---
### 2.  How to assign an expression to the projection matrix 𝒫 ?
![image|400](https://notes-media.kthiha.com/Null-Space-Motion/6f5bc8ebd69e0c19826a68cfa80b2fc7.png)

---
#### Example
![image|500](https://notes-media.kthiha.com/Null-Space-Motion/746df723543d784159ff6d48bf7a342e.png)

---
### 3. Using the Preferred Motion
#### Projected Gradient Method
![image|500](https://notes-media.kthiha.com/Null-Space-Motion/2b48d4511221fe3bda2879aa1df691db.png)

---
#### Typical Objective Functions
![image|500](https://notes-media.kthiha.com/Null-Space-Motion/d627f6a48a59a2625602a7aec07a2364.png)

---
#### Example
![image|500](https://notes-media.kthiha.com/Null-Space-Motion/d3241361de7e020f0b018452aa4e2188.png)

---