# PID Controller
[[PID Controller|PID Controller]] applies a correction to the system based on proportional, integral and/or derivative terms of the measured error.

![image|500](https://notes-media.kthiha.com/PID-Controller/48b784291899fca7eeade9a175e6faf5.png)

---
## Parts of PID Controller
### Proportional Term
System input is proportional to the measured error. 
Offers quick response to reduce steady state error.

![image|350](https://notes-media.kthiha.com/PID-Controller/1d17caf7f100ade2ca67074e5f6e4ea2.png)

Note that large $K_{p}$ can cause overshoots, oscillations, and instability.

---
### Integral Term
System input is proportional to integral of measured error. 
Gives persistent correction to steady-state error (but slower then P-term).

![image|350](https://notes-media.kthiha.com/PID-Controller/0007896d84a159b2db264795dcd6f8b6.png)

Note that large $K_{i}$ can cause overshoots, oscillations, and instability

---
### Derivative Term
System input is proportional to derivative of measured error.
Applies damping to reduce overshoots & oscillations (but no effect to steady-state error).

![image|400](https://notes-media.kthiha.com/PID-Controller/8971b3e12114c3f98adfe304b925cc83.png)

Can be sensitive to noise.

---
## Performance Metrics

![image|400](https://notes-media.kthiha.com/PID-Controller/e844d2872786d82cac4a922ba47786b2.png)

---
## Tuning PID Controller
![image|700](https://notes-media.kthiha.com/PID-Controller/470f3272522dfedf419fb34742f991c3.png)

![image|700](https://notes-media.kthiha.com/PID-Controller/81f9a745790f8b38ce89336282cf19bc.png)

---
