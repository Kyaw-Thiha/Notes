# Visual Servoing
[[Visual Servoing|Visual Servoing]] (vision-based [[Robotics Control|control]]) is using vision feedback to control the [[Robotics Motion Control|robotics motion]].

![image|600](https://notes-media.kthiha.com/Visual-Servoing/7f6427a7347c29d665fa1eff68278e55.png)

---
## Visual Servoing Configurations
![image|600](https://notes-media.kthiha.com/Visual-Servoing/929459333aecb7db1d0de6290c0fb725.png)

---
### Hand-Eye Calibration
We need to solve a set of equations that describe the relationship between the movement of the robot's hand (the end-effector) and its eye (the camera).

$$
AX = XB
$$
where
- $A \in SE(3)$: motion of the robot's hand (end-effector)
- $B \in SE(3)$: motion of the camera (mounted on the robot)
- $X \in SE(3)$: unknown transformation from $\{ b \}$ to the camera coordinate frame $\{ c \}$

We need to estimate $X$ from multiple observations (i.e., different poses of hand).

---
### Hand-Eye Calibration Steps
![image|700](https://notes-media.kthiha.com/Visual-Servoing/61e5c4ecf47663d0636cfa57ad81e135.png)

---
## Visual Servoing Strategies
![image|600](https://notes-media.kthiha.com/Visual-Servoing/1f0438a69472dc398c945d7b40b633ef.png)

---
### IBVS vs PBVS
#### Differences
![image|500](https://notes-media.kthiha.com/Visual-Servoing/97927c8c6f86efed42fc127b8e290249.png)

---
#### Trade-Offs
![image|500](https://notes-media.kthiha.com/Visual-Servoing/4837556994cb84407b69970d1ef25b0a.png)

---
### Image-Based Visual Servoing (IBVS)
This would result in the following system:
![image|500](https://notes-media.kthiha.com/Visual-Servoing/7e83ca4f5c879d6a5feea495f82e6718.png)

The main idea to do that is the following:

![image|500](https://notes-media.kthiha.com/Visual-Servoing/93c9d50379d9f1b406d34567e08f8428.png)

---
#### Control Law Derivation
Here is the mathematical derivation behind the controller.

![image|600](https://notes-media.kthiha.com/Visual-Servoing/98d6f904af1c55953b1a557bc9fe438e.png)

---
#### Interaction Matrix Intuition
![image|500](https://notes-media.kthiha.com/Visual-Servoing/464b192a47dabbf746176d3acef48ea4.png)

---
#### Interaction Matrix
![image](https://notes-media.kthiha.com/Visual-Servoing/2232c19d3811b4eb09e5dfa48d849dc1.png)

---
### Position-Based Visual Servoing (PBVS)
![image|500](https://notes-media.kthiha.com/Visual-Servoing/959b26b52d2b05851de38e168d1b3c4c.png)

---
#### Estimating Pose
![image|500](https://notes-media.kthiha.com/Visual-Servoing/aca48379285c077c21a550df404638bb.png)

---
