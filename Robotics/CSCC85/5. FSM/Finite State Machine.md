# Finite State Machine

## General Loop
```
loop

sensor acquisition
	state estimation
		event detection
			FSM take action
```

For state acquisition, it could be input from webcams and other robot sensors.

---
## FSM
$$
\text{FSM} = \text{states} + \text{transitions}
$$
where 
- states are `actions`
- transitions are `events`, and events are meaningful change in state variables

---
## How FSM works
- Evaluate all events
- Given the FSM representation $G(V,E)$ 
- From current state, check for transitions given current events

---
## FSM Representation
To represent different state transitions, we could use a table of $\text{states} \times \text{events}$, where each cell represent the next $\text{state}$ to move onto.

- Level of detail matter. 
- Ensure there is not missing events and transitions, else we could be stuck in loop.
- Events could be composite events (like eventA `AND` eventB).
- Must have fallbacks. 
