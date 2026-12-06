# Kinematic Redundancy
[[Kinematic Redundancy|Kinematic redundancy]] occurs when a robotic manipulator has more degrees of freedom than those strictly required to execute a task.

![image|350](https://notes-media.kthiha.com/Kinematic-Redundancy/56b6395cd7e7c4dccd8ede735e72dd93.png)

---
## Checking for Redundancy
We can check for [[Kinematic Redundancy|kinematic redundancy]] by comparing the [[Degrees of Freedom(DOF)|dof]] of a robot against the [[Degrees of Freedom(DOF)|dof]] required to complete the task.

![image|350](https://notes-media.kthiha.com/Kinematic-Redundancy/2b565bdf24d0f448c7c504c8b4cf56dc.png)

---
## Types of redundancy
### Inherently Redundant Robot
For general spatial task $m \in \mathbb{R}^{6}$.

![image|200](https://notes-media.kthiha.com/Kinematic-Redundancy/e15aac6f9c32c2f652a3450ccb827030.png)

Any robot with $n > 6$.

---
### Task Redundant Robot
A robot with $n > m$ degrees of freedom for a specific task.

![image|250](https://notes-media.kthiha.com/Kinematic-Redundancy/7a0142cd2bd435153d7ebec781a2cd5a.png)

---
## Benefits & Drawbacks
Kinematic redundancy has both benefits & drawbacks to consider.

![image|700](https://notes-media.kthiha.com/Kinematic-Redundancy/bafd6cbc28e3d3c264d0d977986dd16a.png)

---
## Inverse Kinematics

![image|600](https://notes-media.kthiha.com/Kinematic-Redundancy/3893b8ef0f6db765862759652471f76f.png)

---
### Analytical Inverse Kinematics
[[Analytical Inverse Kinematics|Analytical inverse kinematics]] is finding the closed-form solution for specific robot. 

![image|300](https://notes-media.kthiha.com/Differential-Inverse-Kinematics/747d6d487ce90375a4a89b7dbd88b9b2.png)

---
### Numerical Inverse Kinematics
[[Numerical Inverse Kinematics|Numerical Inverse Kinematics]] is using an iterative algorithm to optimize towards a solution.

![image|300](https://notes-media.kthiha.com/Kinematic-Redundancy/1651a8fe5e014a0591cb16af086c9c5b.png)

---
### Differential Inverse Kinematics
[[Differential Inverse Kinematics|Differential Inverse Kinematics]] is used when there is [[Kinematic Redundancy|kinematic redundancy]], leading to infinitely many solutions.

![image|500](https://notes-media.kthiha.com/Differential-Inverse-Kinematics/2fa4cb492b9c06ba20802e035c1d7eb8.png)

---
## Null Space Motion
A [[Null Space Motion|Null Space Motion]] is [[Config Space(C-Space)|robot configurations]] in [[Joint|joint space]] that does not change or affect the end-effector in the task space. 

![image|500](https://notes-media.kthiha.com/Differential-Inverse-Kinematics/f9b5b1725aa58f277a6c0a0b04047a49.png)

---
