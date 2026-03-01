"""
Error Analysis — Flight Path Deviation
----------------------------------------
Tests the error between the analytical flight path solution for the satellite
(derived from Lagrange's equation for the simple orbital problem, Sun's gravity
only) and the ODE solver result, using the setup from hohmann_transfer_animation.py.

The analytical solution is an ellipse with semi-major axis a and eccentricity ecc.
The radial error (difference between the ideal and numerically computed orbital
radius at each angle theta) is computed and plotted over 4 x Hohmann transfer time.
"""

import numpy as np
import matplotlib.animation as animation
import scipy as sp
import matplotlib.pyplot as plt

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
# SATELLITE ODE SOLUTION
# -----------------------------------------------------------------------

# define the timescale needed for transfer orbit
t = np.linspace(0, 4*t_transfer, 1000)

# define initial conditions for satellite
sx0 = R_E
sy0 = 0
svx0 = 0
svy0 = v_earth_ellip
# combine the initial conditions
s_states0 = [sx0, sy0, svx0, svy0]
# retrieve the ode solutions for the satellite
s_sol = sp.integrate.odeint(derivatives, s_states0, t, rtol = 1e-12) #changed the tolerance which has imporved the smoothness of the plot
#assign solution, using s_ to denote the satllite's coordinates
s_x, s_y, s_vx, s_vy = s_sol.T

# -----------------------------------------------------------------------
# JUPITER ODE SOLUTION
# -----------------------------------------------------------------------

# designing the orbit of jupiter to be shown during the transfer timescale
# define initial conditions for jupiter
jx0 = R_J*np.cos(phi)
jy0 = R_J*np.sin(phi)
jvx0 = v_jup_circ * np.sin(-phi) #we measure the angle needed for resolving components of velocity from below the x-axis, so negative phi
jvy0 = v_jup_circ * np.cos(-phi)
# combine the initial conditions
j_states0 = [jx0, jy0, jvx0, jvy0]
# retrieve the solution for jupiter
j_sol = sp.integrate.odeint(derivatives, j_states0, t, rtol = 1e-12) #changed the tolerance which has imporved the smoothness of the plot and convergence...
#... of paths
#assign solutions using j_ to denote jupiter coordinates
j_x, j_y, j_vx, j_vy = j_sol.T

# -----------------------------------------------------------------------
# ANALYTICAL VS NUMERICAL RADIAL ERROR
# -----------------------------------------------------------------------

"""
Below I'll plot the real x,y data from the ode solver for the satellite's transfer orbit against the analytical solution which comes from solving Lagrange's equation for the simple orbital problem.

I'll then also find the distance difference between the two and plot this as a function of r
"""

#now ill plot the ode solved trajectory against the analytical trajectory
x = s_x
y = s_y

# Generate a grid for plotting the fitted ellipse
xx, yy = np.meshgrid(
    np.linspace(min(x), max(x), 500),
    np.linspace(min(y), max(y), 500)
)

#now the ideal case based on analytical solution
X = np.linspace(-6*AU, 2*AU, 1000)
Y = np.linspace(0, 6*AU, 1000)
X, Y = np.meshgrid(X, Y)
X_shifted = X + (a-R_E) #recenter the ellipse
ecc = e(svy0)
b = a*np.sqrt(1-ecc**2)
#ill define the elliptical solution as a functio so i can call it for the ode coords as well
def Z(x, y):
    return (x/a)**2 + (y/b)**2 - 1
grid_Z = Z(X_shifted, Y)

# the angle (theta) for each ODE point
theta = np.arctan2(y, x)  # angle from the x-axis
# ill Calculate the ideal radius at each angle
# the Polar equation of ellipse with one focus at origin:
r_ideal = a * (1 - ecc**2) / (1 + ecc * np.cos(theta))
# Actual radius from ODE solution
r_actual = np.sqrt(x**2 + y**2)
# Radial error in meters
radial_error = np.abs(r_actual - r_ideal)

# -----------------------------------------------------------------------
# PLOT
# -----------------------------------------------------------------------

# Plotting data points and fitted ellipse. Ill also plot the error
fig, ax2 = plt.subplots(figsize=(6,6))

ax2.plot(t, radial_error, label='Error in position')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Deviation (m)')
ax2.set_title('Absolute deviation of ode solver path from analytical path\nacross 4 x Hohmann transfer window')
plt.show()
