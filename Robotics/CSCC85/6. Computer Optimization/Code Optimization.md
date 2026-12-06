# Optimization
- $(1)$ [[#CPU Optimization]]
- $(2)$ [[#Pipelining]]
- $(3)$ [[#Cache]]

---
## CPU Optimization
### CPU Architecture
- `MMU`: Virtual Memory Access Problem
- `ALU`: Arithmetic Logic Unit
- `CLK`: Clock
- `Reg File`: Register File
- `Control Unit`

---
### Modern CPU
Modern CPUs have crunchy ALU $\leftarrow$ A large no. of computation units
- int units
- float units
- vector units
- address
- logical operation units

---
### Instruction Level Parallelism
This gives use instruction level parallelism.
We should leave this optimization to the compiler, since they are hardware specific.

---
## Pipelining
### Idea
Clock Cycle: Heat and power limits its performance. So, our optimization can't be faster than slowest step of pipeline.

Idea: Break each step into sub-steps:
- each step is faster
- push the clock speed

---
### Pipeline Bubble
[[#Pipeline Bubble|Pipeline bubble]] is the problem of data dependency in code. 

```python
a = x + 5
b = a + 3
c = b * 2
```

Here, `b = a + 3` needs to wait until result of `a = x + 5` is done.

We can solve this by 
- removing dependency
- keep those dependent variables far from each other

---
### Conditional Branches
When executing the condition, we cannot prefetch instructions since we need to figure out which branch to fill pipeline with. So, the pipeline goes empty. 

---
### Branch Prediction Unit
CPUs have [[#Branch Prediction Unit]] whose job is to estimate which branch will be chosen, based on prior choices. 

But this prediction unit can still make mistake, and thus choose the wrong branch. This leads to worse performance than default, since the pipeline needs to be flushed.

---
### Optimization
- Reduce or eliminate conditionals (such as through linear algebra)
- Put common case first
- Organize computation to make conditionals predictable.

---
## Cache
### Why is RAM slow? 
RAM is usually made of either capacitors-based, or transistor-based (flip-flops). And these capacitors take time to charge up $\frac{1}{T}$, and this is the source of most slowness.

So, we implement the Cache as transistor flip-flops memory right inside the CPUs.

- SRAM: Flip-Flop
- DRAM: Capacitor

---
### Cache Organization
We have three levels of cache: L1, L2, and L3.

L1 is the fastest, but smallest, whlie L3 is the slowest but largest. The reason for this difference is the search space, since larger memory needs longer search.

The L1 can be divided to data and instructions. The reason for this is that instructions are executed sequentially in a program, so fetching/replacement strategy is predictable. 

Note that conditional statements, and function calls break this pattern.

---
### Optimization
- Minimize if statements
- Don't put function calls inside loops.
- Avoid type casting.
- Reduce no. of function parameters. (we need to allocate and deallocate memory each time we call the functions)

---
## Profiler
```bash
valgrind --tool=callgrind -g --branch-sim=yes --cache-sim=yes a.out [a.out arguments if any]
```

The `--tool=callgrind` keeps track of instruction execution, then report.

Then, we can read the report using
```bash
kcachegrind callgrind.out.NNNN
```

---
