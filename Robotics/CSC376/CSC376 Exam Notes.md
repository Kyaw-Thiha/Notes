# CSC376 Exam Notes
## Homogeneous Matrix
For homogeneous matrix, we have
$$
T_{cd}=\begin{bmatrix} R_{cd} & p_{cd}\\ 0\;0\;0 & 1\end{bmatrix}
$$
and 
$$  
R_{cd}=\begin{bmatrix}0&1&0\\1&0&0\\0&0&-1\end{bmatrix},\qquad  
p_{cd}=\begin{bmatrix}0\\0\\2\end{bmatrix}  
$$
means that
- $x_{d}$ points along $y_{c}$
- $y_{d}$ points along $x_{c}$
- $z_{d}$ points along $-z_{c}$

---
### Inverse Matrix
To inverse the transformation matrix, we can 
$$  
T=\begin{bmatrix}R & p\\0&1\end{bmatrix}\;\Rightarrow\;  
T^{-1}=\begin{bmatrix}R^{T} & -R^{T}p\\0&1\end{bmatrix}  
$$

where $R^{-1} = R^{T}$. 
Recall that transpose is replacing all rows & columns.

Note that 
- Only 1 column of the rotation matrix can be chosen independently.
- A frame is right-handed if $\det(R) = 1$.
- Homogeneous transformation matrix is element of $SE(3)$.
- Rotation matrix is $SO(3)$.

---
## DH Parameter
![image|400](https://notes-media.kthiha.com/CSC376-Exam-Notes/8883fcedfeb0cb31f5acf54512ccbddb.png)

We can then substitute it into
$$
T_{i-1,i}=\begin{bmatrix}\cos\phi_i&-\sin\phi_i&0&a_{i-1}\\[2pt] \sin\phi_i\cos\alpha_{i-1}&\cos\phi_i\cos\alpha_{i-1}&-\sin\alpha_{i-1}&-\sin\alpha_{i-1}\,d_i\\[2pt] \sin\phi_i\sin\alpha_{i-1}&\cos\phi_i\sin\alpha_{i-1}&\cos\alpha_{i-1}&\cos\alpha_{i-1}\,d_i\\[2pt]0&0&0&1\end{bmatrix}
$$

---
### DH Params vs PoE
Disadvantage of DH Parameters is that 
- require special frame assignmentss for each link
- not unique

---
## Screw Axis
For a screw axis with
- Zero Pitch $(p_{i})$: Pure Rotation
- Infinite Pitch: $\omega = 0 \land ||v|| = 1$ which is pure translation

---
## Product of Exponents
### Space Form vs Body Form
If space form, find $M$ at base $\{ b \}$ towards $\{ s \}$, and start from there.
If base form, find $M$ at end-effector $\{ s \}$ towards $\{ b \}$, and start from there. 

---
### Prismatic vs Revolute
For prismatic joint, 
- $\omega_{i} = (0, 0, 0)$
- $q_{i}$ does not exist.
- $v_{i}$ is a unit-vector in direction of prismatic

For revolute joint, 
- $\omega_{i} =$ axis of rotation in unit vector
- $q_{i} =$ distance from previous joint
- $v_{i} = \omega_{i} \times q_{i}$

> For $\omega_{i}$, always double check sign with right-hand rule.
> For $q_{i}$, its intersection from screw axis of joint to one of the axis of $\{ s \}$/$\{ b \}$.

---
### Cross Product
Cross Product is
$$
\mathbf{a} \times \mathbf{b} =
\begin{vmatrix}
\mathbf{i} & \mathbf{j} & \mathbf{k} \\
a_1 & a_2 & a_3 \\
b_1 & b_2 & b_3
\end{vmatrix}
$$
which can be computed as
$$
\mathbf{a} \times \mathbf{b} = [\mathbf{a}] \mathbf{b}
=
\begin{bmatrix}
0 & -a_3 & a_2 \\
a_3 & 0 & -a_1 \\
-a_2 & a_1 & 0
\end{bmatrix}
\begin{bmatrix} b_1 \\ b_2 \\ b_3 \end{bmatrix}
=
\begin{bmatrix}
-a_3 b_2 + a_2 b_3 \\
a_3 b_1 - a_1 b_3 \\
-a_2 b_1 + a_1 b_2
\end{bmatrix}
$$

---
## Velocity Kinematics
### Rotation Matrics
$$
R_x(\theta)=\begin{pmatrix}1&0&0\\0&c&-s\\0&s&c\end{pmatrix}\quad(y\to z),
$$
$$
R_y(\theta)=\begin{pmatrix}c&0&s\\0&1&0\\-s&0&c\end{pmatrix}\quad(z\to x),
$$

 $$R_z(\theta)=\begin{pmatrix}c&-s&0\\s&c&0\\0&0&1\end{pmatrix}\quad(x\to y).
$$

Then for the opposite way, just negate the rotation matrix by transposing it
$$
R_z(-\theta)=\begin{pmatrix}c&s&0\\-s&c&0\\0&0&1\end{pmatrix}=R_z(\theta)^T
$$

---
### Notes
Note that
- The space Jacobian is independent of the choice of the end-effector $\{ b \}$ frame.
- The body Jacobian transforms joint velocities to the body twist.
- If the manipulability ellipsoid of a robot is nearly spherical, its far from singularity.
- Each column of the space Jacobian is the **spatial** twist.

---
## Trajectory Generation
### Notes
Advantages of fifth-order polynomial time-scaling compared to third-order are
- smoother motion
- no jumps in acceleration

Challenges of defining trajectory in Cartesian space are
- inverse kinematics could not find solution for desired pose
- robot could pass through singularity
- desired pose may not be reachable

---
