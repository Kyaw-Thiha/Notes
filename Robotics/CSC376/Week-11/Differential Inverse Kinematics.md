# Differential Inverse Kinematics
[[Differential Inverse Kinematics|Differential Inverse Kinematics]] is used when there is [[Kinematic Redundancy|kinematic redundancy]], leading to infinitely many solutions.

![image|500](https://notes-media.kthiha.com/Differential-Inverse-Kinematics/2fa4cb492b9c06ba20802e035c1d7eb8.png)

---
## How Differential IK works

![image|500](https://notes-media.kthiha.com/Differential-Inverse-Kinematics/fa3111600e383e9494ca46eac12ce5f3.png)

---
## Null Space Motion (Self-Motion)
A [[Config Space(C-Space)|robot configuration]] in [[Joint|joint space]] that does not change or affect the end-effector in the task space. 

![image|500](https://notes-media.kthiha.com/Differential-Inverse-Kinematics/f9b5b1725aa58f277a6c0a0b04047a49.png)

---
### Jacobian Range Space
![image|500](https://notes-media.kthiha.com/Differential-Inverse-Kinematics/2baf3aeefbc88dea66d2e0aecd37aa56.png)

---
### Feasible Velocities
At each configuration $\theta$ the range space $\mathcal{R}(J(\theta))$ is the set of task-space velocities that can be obtained as a result of all possible joint-space velocities $\dot{\theta}$.

---
### Null Space Velocities
At each configuration $\theta$, the null space $\mathcal{N}(J(\theta))$ is the set of joint-space velocities that yield zero task space velocity.

---
### What can we do with null space motion?
![image|700](https://notes-media.kthiha.com/Differential-Inverse-Kinematics/67c555763eb06d77771b12d6216b3e22.png)

---
