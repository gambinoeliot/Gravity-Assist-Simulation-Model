# Satellites Beyond Jupiter

**Author:** Eliot Gambino   
**Course:** Scientific Computing 2   
**Institution:** University of Birmingham School of Physics and Astronomy   
**Date:** November 2025   

**Keywords:** Gravity assist, orbital mechanics, transfer orbits, satellites

---

## Overview

This project simulates gravity assist manoeuvres in a simplified solar system using Python. It investigates how Jupiter's gravity can be used to dramatically increase a satellite's velocity — and whether the same is possible with Mars. The simulation models Hohmann and perturbed transfer orbits, tracks total satellite energy, and compares analytical and numerical results.

---

## Background

A gravity assist works by "stealing" kinetic energy from a much larger body. In the planet's frame, the interaction is approximately elastic — the spacecraft exits with the same speed it entered, but in the Sun's frame, the planet's orbital velocity is added vectorially, producing a significant net speed gain. The Mariner-10 probe first demonstrated this in 1973 with flybys of Mercury and Venus.

---

## Theory

### Gravity Assist as an Elastic Collision

In the Sun's reference frame, the spacecraft and planet velocities are:

$$
\begin{aligned}
\vec{v}_s &= v_s\cos\theta_s\,\hat{e}_x + v_s\sin\theta_s\,\hat{e}_y \\
\vec{v}_p &= v_p\cos\theta_p\,\hat{e}_x + v_p\sin\theta_p\,\hat{e}_y
\end{aligned}
\tag{1}
$$

In the planet's frame, the asymptotic approach velocity is:

$$
\vec{v}_{\infty} = \vec{v}_s - \vec{v}_p
\tag{2}
$$

with approach angle:

$$
\theta_i = \arctan\left(\frac{v_{\infty,y}}{v_{\infty,x}}\right)
\tag{3}
$$

The spacecraft is deflected by angle $\Psi$:

$$
\Psi = 2\arcsin\left(\frac{1}{e}\right), \quad e = 1 + \frac{v_\infty^2 R_c}{GM_p}
\tag{4}
$$

Since the collision is elastic in the planet's frame, the exit velocity in the Sun's frame is:

$$
\vec{v}_s' = \vec{v}_{\infty}' + \vec{v}_p
\tag{5}
$$

### Hohmann Transfer Orbit

The required launch velocity from Earth's orbit:

$$
v_{\text{Hohmann}} = \sqrt{\frac{2GM R_p}{2R_E a}}
\tag{6}
$$

Transfer time (half the elliptical period):

$$
T_{\text{ellipse}} = \sqrt{\left(\frac{4\pi^2}{GM}\right)a^3}
\tag{7}
$$

Lead angle at launch:

$$
\phi = \pi\left(1 - \frac{2T_{\text{ellipse}}}{\tau_p}\right)
\tag{8}
$$

### Equations of Motion

The three-body system (Sun, planet, satellite) is integrated in Cartesian coordinates:

$$
\begin{aligned}
\dot{x} &= v_x \\
\dot{y} &= v_y \\
\dot{v}_x &= -G\left(\frac{Mx}{(x^2+y^2)^{3/2}} + \frac{M_p(x-x_p)}{((x-x_p)^2+(y-y_p)^2)^{3/2}}\right) \\
\dot{v}_y &= -G\left(\frac{My}{(x^2+y^2)^{3/2}} + \frac{M_p(y-y_p)}{((x-x_p)^2+(y-y_p)^2)^{3/2}}\right)
\end{aligned}
\tag{9}
$$

The planet's motion considers only the Sun's gravitational potential.

---

## Implementation

The simulation is written in Python using **NumPy**, **SciPy**, **Matplotlib**, and **Pandas**.

Two transfer orbit types are modelled:
- **Hohmann transfer** — only the lead angle $\phi$ is varied.
- **Perturbed transfer** — initial velocity components $(v_{x,0}, v_{y,0})$ are also varied.

The equations of motion (9) are integrated using SciPy's **LSODA** solver (Livermore Solver for ODEs with Automatic method switching), which adaptively switches between Adams and BDF methods. Two physical constraints are enforced throughout:
- The satellite must not breach Mercury's orbit.
- The satellite must not impact the planet's surface.

Parameters are scanned to maximise satellite energy after a fixed time $T_{\text{ellipse}}$.

---

## Results

### Gravity Assist Around Jupiter

| Method    | $v_{x,0}$ (m/s) | $v_{y,0}$ (m/s) | $\phi$ (rad) | Final Energy (J/kg)  |
|-----------|-----------------|-----------------|--------------|----------------------|
| Hohmann   | 0               | 38546           | 1.7388       | $5.20 \times 10^6$   |
| Perturbed | 36210           | 13373           | 4.8440       | $1.55 \times 10^8$   |

Both trajectories yield positive total energy — the satellite escapes the simplified solar system in both cases. The perturbed transfer achieves a final energy roughly **20× greater** than the Hohmann transfer.

### Gravity Assist Around Mars

| Method    | $v_{x,0}$ (m/s) | $v_{y,0}$ (m/s) | $\phi$ (rad) | Final Energy (J/kg)   |
|-----------|-----------------|-----------------|--------------|-----------------------|
| Hohmann   | 0               | 32709           | 0.7759       | $-2.48 \times 10^8$   |
| Perturbed | 330             | 32709           | 0.7371       | $-2.67 \times 10^8$   |

Neither manoeuvre achieves escape from the solar system. Mars's comparatively small mass is insufficient to provide the required energy boost under the tested conditions.

### Analytical vs. Numerical Comparison

For a Hohmann transfer around Jupiter, the analytical exit velocity yields an energy of $3.17 \times 10^6$ J/kg, while the numerical solution gives $1.33 \times 10^7$ J/kg. Both imply escape, but the factor-of-four discrepancy likely reflects limited solver resolution at astronomical scales — a single integration step may span a large traversed distance, reducing local accuracy.

### ODE Solver Sensitivity

Varying the LSODA maximum step size produced erratic energy estimates on the first solver call, attributed to a random seed artefact on initialisation. Subsequent calls stabilised consistently.

---

## Discussion

**Jupiter vs. Mars:** Jupiter's large mass makes escape achievable; Mars's does not. The perturbed transfer around Jupiter yields a dramatically higher final energy, though the practical feasibility of a radially dominant approach trajectory was not assessed.

**Mars anomaly:** The Hohmann transfer slightly outperforms the perturbed transfer for Mars, likely due to the planet's low mass amplifying sensitivity in the parameter optimisation.

**Solver stability:** The LSODA solver's sensitivity to step size highlights the difficulty of maintaining numerical precision across interplanetary distances.

---

## Conclusions

- A gravity assist from Jupiter can propel a satellite into an escape trajectory from the simplified solar system.
- A perturbed transfer orbit can increase final energy by a factor of ~20 compared to a standard Hohmann transfer.
- Mars lacks sufficient mass to enable escape under the tested conditions.
- Careful tuning of ODE solver parameters is essential for reliable results at astronomical scales.

### Future Work

- Model a historical mission (e.g. Voyager 1) to validate against real-world data.
- Include dynamic satellite mass to account for fuel consumption during thruster burns.
- Expand to a full multi-planet solar system simulation.

---

## References

1. Space Insider. *New Glenn Vs Starship – A Detailed Comparison In 2025*. 2025.
2. NASA. *Mariner 10*. https://science.nasa.gov/mission/mariner-10
3. Santos, I. *Simulation and Study of Gravity Assist Maneuvers*. 2020. https://urn.kb.se/resolve?urn=urn:nbn:se:kth:diva-276462
4. Matplotlib. *Animations using Matplotlib*. https://matplotlib.org/stable/users/explain/animations/animations.html
5. SciPy. *LSODA*. https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.LSODA.html
