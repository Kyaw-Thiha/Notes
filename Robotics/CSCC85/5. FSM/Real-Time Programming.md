## Event-Driven Programming
It is done in real time. 
We attach deadlines to events. System must ensure events are tracked in time. 

---
## Different Real Time Systems
- **Hard RT**: Miss deadline $\implies$ Fail.
- **Firm RT**: Occasional deadline miss is okie.
- **Soft RT**: Missed deadlines degrades performance.

---
## Key Challenges of RTOS
We need `scheduling` that 
- take into account of deadlines
- has latency guarantee

We also need `context switch` that guarantee latency. It is hard since we need to reallocate resources between different processes.

---
## RTOS Implementations
- Partitioning: to ensure easy context switch, hand partitions to resources.
- Preemptive Multi-Tasking
	- Tasks have priority
	- Higher priority tasks run first

---
An OS Kernel handles 
- I/O between hardware (driver)
- resources
- messages between processes

The kernel has to have the highest priority.
This is a monolithic kernel.

---