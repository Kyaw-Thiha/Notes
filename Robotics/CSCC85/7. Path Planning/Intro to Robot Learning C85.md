# Intro to Robot Learning
## Problems with Classical Solution
In classical robotics, we could use expert knowledge to build a FSM. 
But it has the following problems:
- generalization
- noise, incomplete approximation of state variables and models
- complexity

---
## Policy
We can build a policy $\pi(s \to a)$ that converts states to actions. 
For each states, it could provide optimal actions.

---
### Learning Process
Allow the robots to explore the space, such as by taking random actions.
When an action that takes place that yields actual reward, we can use that to adjust weights for actions.

Note that we need millions to trial, and thus we need a simulator. 

---
### Learning from Expert
We can record sequences of human actions when solving the task.
Then, we can use that as a supervised learning problem for the robot. 

---
