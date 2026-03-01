"""
Error Analysis — Angular Momentum Conservation
------------------------------------------------
Tests the error between the analytical solution for angular momentum of the
satellite and the ODE solver result, using the simplest orbital Lagrangian
(Sun's gravity only, as set up in hohmann_transfer_animation.py).

For a range of maximum step counts (mxstep), the numerical angular momentum
per unit mass (L = x*vy - y*vx) is computed at every time step and compared
against the analytical constant (L = R_E * v_y0).

The deviation from the analytical solution is plotted as a function of time
for each mxstep value, and the mean deviation per configuration is printed.

NOTE: The ODE solver is called once before the main loop to initialise it,
as a first-call anomaly has been observed at low mxstep values.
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
# ANGULAR MOMENTUM DEVIATION SCAN
# -----------------------------------------------------------------------

mx_steps = np.logspace(start=2, stop=5, num=5, endpoint=True)
rtol = 1e-11

#now ill cycle through the mxsteps to find the cumulative deviation of the angular momentum for each mxstep, and then ill plot this result as a function of mxsteps
ang_mom_err = []

# Ill need the analytical angular momentum / kg to compare with the numerical. This is a constant value
l_analytic = R_E * svy0  #this comes from r ^ p = l
l_numericals = []

fig, ax = plt.subplots(figsize = (7,7))

for k, mx_step in enumerate(mx_steps):

    #!!!!!!!!!!!!!!!! first I'll call the ode solver to intialise it, since i have previously detected an anomaly with the solver on its first instance at low mx_step

    s_sol = sp.integrate.odeint(derivatives, s_states0, t, rtol = 1e-12, mxstep = int(mx_step)) #changed the tolerance which has imporved the smoothness of the plot
    #assign solution, using s_ to denote the satllite's coordinates
    s_x, s_y, s_vx, s_vy = s_sol.T

    #----------------------------
    """
    Below I'll find the [angular momentum]/kg at every position from the ode solver for the satellite's transfer orbit against the analytical solution which comes from solving Lagrange's equation for the simple orbital problem.

    I'll then plot the two against one another, and in another subplot plot the deviation of analytical and numerical solutions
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
    ecc = e(v_0=svy0)
    b = a*np.sqrt(1-ecc**2)
    #ill define the elliptical solution as a functio so i can call it for the ode coords as well
    def Z(x, y):
        return (x/a)**2 + (y/b)**2 - 1
    grid_Z = Z(X_shifted, Y)

    # the angle (theta) for each ODE point
    theta = np.arctan2(y, x)  # angle from the x-axis
    # ill Calculate the ideal radius at each angle
    # the Polar equation of ellipse with one focus at origin:
    r_analyt = a * (1 - ecc**2) / (1 + ecc * np.cos(theta))
    # Actual radius from ODE solution
    r_actual = np.sqrt(x**2 + y**2)

    #now ill find the numerical solution
    d_theta_dt = ( x * s_vy  - y*s_vx ) #time deriv of theta
    l_numeric = d_theta_dt
    l_numericals.append(l_numeric)
    l_numeric = 0

# -----------------------------------------------------------------------
# PLOT DEVIATIONS
# -----------------------------------------------------------------------

linstyles = ['-','--', '-.', 'dotted', ':']
colors = ['red', 'blue', 'green', 'purple', 'pink']

l_deviations = []
for i in range(len(l_numericals)):
    ax.plot(t, l_numericals[i]-l_analytic, label='Deviation with Max step = {:.0f}'.format(mx_steps[i]), linestyle = linstyles[i], color=colors[i])
    l_deviations.append( np.mean(l_numericals[i]) - l_analytic  )
ax.axhline(0, label='Analytical zero-point')
ax.relim()
ax.legend()
ax.set_xlabel('Max steps in ode solver')
ax.set_ylabel('Deviation from analytical solution (m^2 / s / kg)')
ax.set_title('Deviation across 2 x Hohmann transfer time of the numerical solution from the true analytical solution.')
plt.show()

print('The deviation of the average angular momentum per iteration of max_steps is:\n'
      '{} for {} steps\n'.format(l_deviations[0], int(mx_steps[0])),
      '{} for {} steps\n'.format(l_deviations[1], int(mx_steps[1])),
      '{} for {} steps\n'.format(l_deviations[2], int(mx_steps[2])),
      '{} for {} steps\n'.format(l_deviations[3], int(mx_steps[3])),
      '{} for {} steps'.format(l_deviations[4], int(mx_steps[4])),
      )
