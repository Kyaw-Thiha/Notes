# CSC376  Exam Contents
2022 Past Paper: [Paper Link](https://utoronto.scholaris.ca/server/api/core/bitstreams/cd2e2528-a309-4c5b-9949-e2e889e49473/content?authentication-token=eyJhbGciOiJIUzI1NiJ9.eyJlaWQiOiI1MjFhNzQ1ZS05OTRmLTRiNzMtOGNlNi02ZDI1YzU0M2YyMTUiLCJzZyI6WyJjNzMyZDNkNS01Mjk1LTQ0N2YtYjlkOC03MGMxM2EyNjAxYjIiLCI0OTBhZmU3MC00ZDFhLTQ1ZjUtOWRjYS1lZTBmYzU0ZDE4MDgiXSwiZXhwIjoxNzk2Nzc5ODQ2LCJhdXRoZW50aWNhdGlvbk1ldGhvZCI6InNoaWJib2xldGgifQ.P6k3SYqYXGb-fjGdpC7O5cfR7YuczVDYEXXPwtDMfTs)

---
## Week-1
### Industrial Robot
Automatically controlled, reprogrammable and multipurpose manipulator that is
- programmable in three or more axes, 
- which can be either fixed in place or mobile 
- for use in industrial automation applications.

---
### Vocabulary
Links, [[Joint|Joints]], Manipulator, End-effector, Gripper, Controller, Teach Pendant Unit

---
### Robot = System (Functional Units)
- Mechanical structure
- Actuation units
- Sensing units
- Supervision units

---
### Structured Environments
Typical car assembly line

---
## Week-2
### Joint Types
- [[Joint#Revolute(R) Joint|Revolute (R)]]
- [[Joint#Prismatic(P) Joint|Prismatic (P)]]

---
### Configuration Space
- [[Config Space(C-Space)]]
- [[Degrees of Freedom(DOF)]]

---
### Workspace
Example: RPP cylindrical manipulator

---
## Week-3
### Forward Kinematics
- [[Forward Kinematics]]

---
### Denavit-Hartenberg
- [[DH Parameter (Denavit-Hartenberg)]]
- [[DH Parameter (Denavit-Hartenberg)#Transformation between Adjacent Link Frames|Transformation between adjacent link frames]]
- [[DH Examples]]

---
## Week-4
### Product of Exponentials
- [[Product of Exponentials]]
- [[Product of Exponentials#Space Coordinate System|Space form]]
- [[Product of Exponentials#Body Coordinate System|Body form]]

---
### Screw Axes for Common Joint Types
- [[Screw Axis#Screw Axes for Common Robot Joint Types]]

---
## Week-5
### Space / Body / Analytical Jacobian
- [[Robot Jacobian#Space Jacobian]]
- [[Robot Jacobian#Body Jacobian]]
- [[Robot Jacobian#Analytic Jacobian]]

---
### Singularity
- [[Kinematic Singularity]]
- [[Kinematic Singularity#Common Kinematic Singularities]]

---
### Manipulability
- [[Manipulability Ellipsoid]]
- [[Manipulability Ellipsoid#Angular and Linear Velocity Manipulability Ellipsoids]]

---
### Feasible End-Effector Velocity
- [[Differential Inverse Kinematics#Feasible Velocities]]

---
## Week-6
### Inverse Kinematics
- [[Inverse Kinematics]]

---
### Analytical Inverse Kinematics
- [[Analytical Inverse Kinematics]]
- [[Analytical Inverse Kinematics#Example-1 Planar 2R Robot|Planar 2R]]
- [[Analytical Inverse Kinematics#Example-2 6R PUMA Robot|PUMA]]

---
### Newton-Raphson Numerical Inverse Kinematics
- [[Numerical Inverse Kinematics#Newton-Raphson|Newton-Raphson]]
- [[Numerical Inverse Kinematics#Algorithm]]

---
## Week-7
### Task vs Joint Trajectory Generation
- [[Robotics Trajectory Generation]]

---
### Time Scaling
- [[Time Scaling Trajectory]]

---
### Inverse Velocity Kinematics
- [[Inverse Velocity Kinematics]]

---
## Week-8
### Configuration Space / C-Space Obstacles
- [[Config Space(C-Space)]]
- [[Motion Planning#Config Space Obstacles]]

---
### Properties of Robot Motion Planners
- [[Motion Planner Properties]]

---
### Grid-based Planner
- [[Resolution Complete Planner]]
- [[A* Graph Search]]

---
### Probabilistic Roadmap (PRM)
- [[Probabilistically Complete Planner]]

---
## Week-9
### Robot Motion Control
- [[Robotics Motion Control]]
- [[Robotics Motion Control#Joint Space Control vs Task Space Control]]

---
### Feedback Control Loop / Feedforward
- [[Robotics Control]]
- [[Hierarchical Robot Control Systems]]

---
### PID Controller
- [[PID Controller]]

---
## Week-10
### Visual Servoing
- [[Visual Servoing]]
- [[Visual Servoing#Visual Servoing Configurations|Eye-in-hand / Eye-to-hand]]

---
### Image Plane to Pixels
- [[Camera Model#Image to Pixels]]

---
### IBVS vs PBVS
- [[Visual Servoing#IBVS vs PBVS]]

---
## Week-11
### Kinematic Redundancy
- [[Kinematic Redundancy]]
- [[Kinematic Redundancy#Types of redundancy|Inherently vs task redundant]]

---
### Self-Motion / Null Space Motion
- [[Null Space Motion]]
- [[Differential Inverse Kinematics#Null Space Velocities]]

---
### Redundancy and Kinematics
- [[Kinematic Redundancy#Inverse Kinematics]]
