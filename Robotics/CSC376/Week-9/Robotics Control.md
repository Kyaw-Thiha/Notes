# Robotics Control
[[Robotics Control|Robotics control]] is how we control the robot to execute our planned trajectory.

![image|500](https://notes-media.kthiha.com/Robotics-Control/0d7db03b8b09688934987fb99bb1ace6.png)

The controller gives input commands, which are used to affect the system and return outputs.

---
## Control Objectives
The [[#Control Objectives|control objectives]] could be 
- Regulation: drive the output to a fixed value.
- Tracking: follow a time-varying trajectory.

Also, there are different objectives to consider for control.

![image|500](https://notes-media.kthiha.com/Robotics-Control/daa0648c488b3b550b85383f3174d844.png)

---
## Control Strategies
![image|500](https://notes-media.kthiha.com/Robotics-Control/fb5cdea34ca99dd003742b832e7befd4.png)

---
### Feedforward Control (Open-Loop Control)
Execute a pre-computed control command.

![image|500](https://notes-media.kthiha.com/Robotics-Control/f3188a10fd685ee4adc935fddd557adc.png)


---
### Feedback Control (Closed-Loop Control)
Control based on the current error.

![image|500](https://notes-media.kthiha.com/Robotics-Control/cd7155daf9aa4a1d61e3df5dec649ecd.png)

---
### Feedforward + Feedback (Closed-Loop Control)

![image|500](https://notes-media.kthiha.com/Robotics-Control/8d4f89cb7d3d98c890eba3a3dc64bfbe.png)


---
## Closed-Loop Control
### System Diagram

![image|500](https://notes-media.kthiha.com/Robotics-Control/be2d5f69095205af10052dc7c8d39822.png)

### Robotics Implementation Diagram
![image|700](https://notes-media.kthiha.com/Robotics-Control/9d4a24b39166a808fba4aae9104cc046.png)

---
