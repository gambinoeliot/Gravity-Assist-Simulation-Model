"""
ODE Solver Step Count Diagnostics
-----------------------------------
Runs the Hohmann transfer ODE solver with a range of maximum step counts
and prints a dictionary mapping each max step setting to the number of
steps actually taken (nst) across the first 20 time intervals.

This is used to diagnose how aggressively the LSODA solver is stepping
under different mxstep constraints, providing insight into solver behaviour
before the full gravity assist simulations are run.
"""

import numpy as np
import scipy as sp
import pprint

# -----------------------------------------------------------------------
# CONSTANTS
# -----------------------------------------------------------------------

G = 6.674e-11
M = 1.984e30
M_J = 1.903e27
R_E = 1.495e11  #orbital radius from sun
R_J = 7.778e11
AU = 1.496e11   # metres per AU to reduce axis scale

jup_radius = 6.985e7
earth_radius = 6.368e6

# -----------------------------------------------------------------------
# ORBITAL PARAMETERS
# -----------------------------------------------------------------------

#finding the orbital times of the Earth and Jupiter around the Sun
t_jup_orbit = 2 * np.pi * np.sqrt(R_J**3 / (G * M))
t_earth_orbit = 2 * np.pi * np.sqrt(R_E**3 / (G * M))

#finding the orbital velocities of earth and jupiter in their orbit
v_earth_circ = np.sqrt( (G*M)/R_E )
v_jup_circ = np.sqrt( (G*M)/R_J )

#time period for Hohmann transfer possibility
t_synodic = ((t_jup_orbit * t_earth_orbit) / abs(t_jup_orbit - t_earth_orbit)) / (86400) # the time for the same relative orbital conditions...
#...to be met by jupiter and earth

# defining the semi-major axis
a = (R_E + R_J)/2

#define the e: eccentricity rooted
def e(v_0):
    return (v_0**2 * R_E)/(G*M) -1

def transfer_time(G, M): #defining the time to complete half an elliptical orbit. IN SECONDS
    return 0.5 * np.sqrt( (4*np.pi**2) / (G*M) * ( a )**3 )

t_transfer = transfer_time(G, M)

phi = np.pi*( 1 - (2*t_transfer) / t_jup_orbit ) # this finds the angle between jupiter relative to the positive x-axis needed for the Hohmann transfer orbit

# velocity needed at earth to get to jupiter orbit:
v_earth_ellip = np.sqrt( (2*G*M*R_J) / (R_E * ( 2*a )) )

# -----------------------------------------------------------------------
# EQUATIONS OF MOTION
# -----------------------------------------------------------------------

def derivatives(states, t): # this function can be reused for both the satellite and jupiter
    # assign coordinates their values
    x, y, vx, vy = states[0], states[1], states[2], states[3]
    dvxdt = -(G*M*x)/(x**2 + y**2)**1.5
    dvydt = -(G*M*y)/(x**2 + y**2)**1.5
    return [vx, vy, dvxdt, dvydt] #return the odes

# -----------------------------------------------------------------------
# INITIAL CONDITIONS
# -----------------------------------------------------------------------

# define the timescale needed for transfer orbit
t = np.linspace(0, 2*t_transfer, 1000)

# define initial conditions for satellite
sx0 = R_E
sy0 = 0
svx0 = 0
svy0 = v_earth_ellip
# combine the initial conditions
s_states0 = [sx0, sy0, svx0, svy0]

# -----------------------------------------------------------------------
# STEP COUNT SCAN
# -----------------------------------------------------------------------

mx_steps = [10, 30, 40, 70, 100, 1000]
rtol = 1e-8
values = []
keys = []

for i, max_step in enumerate(mx_steps):
    s_sol = sp.integrate.odeint(derivatives, s_states0, t, mxstep = int(max_step), full_output=True, rtol = rtol) #changed the tolerance which has imporved the smoothness of the plot
    #assign solution, using s_ to denote the satllite's coordinates
    keys.append("Max Steps: {}".format(int(max_step)))
    values.append(s_sol[1]['nst'][:20].tolist())

nst_dict = {}
for i, key in enumerate(keys):
    nst_dict.update(
        {keys[i] : values[i]}
    )

for x in nst_dict:
    print(x, ':', nst_dict[x])
