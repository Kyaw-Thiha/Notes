# Velocity Kinematics
## Forward vs Velocity Kinematics
### Forward Kinematics
> We are finding the position and orientation of the end-effector frame $\{ b \}$ for a given set of joint positions $\theta$.

![image|200](https://notes-media.kthiha.com/Velocity-Kinematics/76d6987ff3e8e19edab68d41b9073ab0.png)

It can be represented as
$$
x(t) = f\big( \theta(t) \big)
$$

---
### Velocity Kinematics
> Spatial velocity of end-effector from a given set of joint positions $\theta$ and joint velocities $\dot{\theta}$.

![image|200](https://notes-media.kthiha.com/Velocity-Kinematics/665c724e285dcf2c082a26b0d67e43bf.png)

It can be represented as
$$
\dot{x} = \frac{\partial f(\theta)}{\partial \theta} \frac{d\theta(t)}{dt}
= \frac{\partial f(\theta)}{\partial \theta} \dot{\theta}
= J(\theta) \ \dot{\theta}
$$
where $J(\theta)$ is the [[Robot Jacobian|Robot Jacobian]].

---
## How to find Velocity Kinematics
- First find [[Product of Exponentials]] table (for $\theta=0$).
- Then, see if its body or space frame.
	- If space frame, go forwards $\theta_{1} \to \dots \to \theta_{d}$.
	  Earlier joints affect current joints.
	- If body frame, go backwards $\theta_{d} \to \theta_{1}$. 
		- Later joints affect current joints.
		- And negate the translation applied from previous joints, and inverse(transpose) the rotations.
- For each joint, go through each previous joints one-by-one. Start with nearest joint.
	- If current joint is rotation joint, 
		- If the previous joint is rotation, multiply $\omega$ by rotation and multiply $v$ by rotation.
		- If previous joint is translation, add translation to $v$.
	- If current joint is translation(prismatic) joint, only previous rotation joints need to be applied to it. 
- Convert to Jacobian by putting each joint as a column, starting with joint-1 first.

---