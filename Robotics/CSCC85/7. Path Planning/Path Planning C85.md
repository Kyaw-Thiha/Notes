# Path Planning
## Graph Representation
### Naive Graph (Pixel)
We could define a graph of where nodes are different points on the map that the robot can travel, and choose the optimal path on it. But has a few issues:
- Obstacle that take only a small segment of the pixel cannot be represented accurately.
- Needs a lot of nodes so not computationally efficient. 

---
### Visibility Graph
Draw the points on the visible obstacles. Thus, we get accurate representation of obstacles.

![image|300](https://notes-media.kthiha.com/Path-Planning-C85/e1c4e03bd1793cdfd35aa5301da450e5.png)

Then, we do the graph search with a threshold from the obstacles, thus getting us optimal path.

---
### Voronoi Diagram
Given the obstacles and boundary, we can find the halfway points to get a path that is comfortable far from all obstacles.

![image|300](https://notes-media.kthiha.com/Path-Planning-C85/001eda3d67f8be71194ae9a6a497347c.png)

---
### Cell Decomposition
Use the vertices of the obstacles to divide the map into different cells.

![image|500](https://notes-media.kthiha.com/Path-Planning-C85/01fa8a8f4daa8387c865f9356f75604d.png)

---
## Vector Field
At any given point, we have a vector pointing at where the goal is. 
And for obstacles, its boundary has vector that pushes the robot away from it. 
Then, we can sum up the vectors at any given point to get the direction to move to.

![image|500](https://notes-media.kthiha.com/Path-Planning-C85/8058d66202586252436d93aa132521e2.png)

Note that
- the magnitude of vectors matter
- could ends up in a loop if stuck near obstacles
- the derived path is not necessarily optimal

---
