"""
Error Analysis — Final Energy vs. Tolerance and Max Steps
-----------------------------------------------------------
Reads the maximum energy configuration (phi, svx0, svy0) from a pre-saved
CSV file (produced by gravity_assist_class.py, experiment 2), then tests
the stability of the satellite's final energy under two separate sweeps:

  1. rTol sweep  — energy vs. relative tolerance (rtol from 1e-12 to 1e-6),
                   with max steps fixed at 1000. Plotted on a log-x axis.

  2. Max steps sweep — energy vs. max steps per iteration (1e1 to 1e5),
                       with rtol fixed at 1e-11. Repeated 4 times in a 2x2
                       subplot grid due to volatile early-stage fluctuation.

Produces two figures illustrating how solver precision parameters affect
the final computed energy.
"""

import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import pandas as pd

# -----------------------------------------------------------------------
# CONSTANTS
# -----------------------------------------------------------------------

G = 6.674e-11
M = 1.984e30    # suns mass
M_J = 1.903e27  # jupiter mass
R_E = 1.495e11  #orbital radius from sun
R_J = 7.778e11
mercury_orbital_r = 5.79e10  #radius or mercury's orbit for closeness condition of satellite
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
# jupiter's sphere of influence
jup_SOI = a*(M_J / M)**(2/5)

# initial starting speed of satellite at earth determined for Hohmann transfer. This will be disected into components later
v_hohmann = np.sqrt( (2*G*M*R_J) / (R_E * ( 2*a )) )

def hoh_transfer_time(G, M): #defining the time to complete half an elliptical orbit. IN SECONDS
    return 0.5 * np.sqrt( (4*np.pi**2) / (G*M) * ( a )**3 )
#time for hohmann transfer. this defines the time interval for checking the final energy of configurations
t_transfer = hoh_transfer_time(G, M) #seconds

# -----------------------------------------------------------------------
# LOAD MAX ENERGY DATA
# -----------------------------------------------------------------------

#importing the dataframe containing the maximum energy data: phi, svx0, svy0, energy
path_name = '/Users/eliotgambino/Library/CloudStorage/OneDrive-UniversityofBirmingham/Uni-Documents/Year3/modules/scientific-computing-2/project/max_energy_data/max_energy_data_1.csv'
energy_df = pd.read_csv(path_name)
print(energy_df.head())

#extracting the maximum energy row data
max_energy = max(energy_df['Final Total Energy'])
index = energy_df.index[energy_df['Final Total Energy'] == max_energy].tolist()[0]
max_energy_data = energy_df.iloc[index]
print(max_energy_data)
phi, svx0, svy0 = energy_df.iat[index, 0], energy_df.iat[index, 1], energy_df.iat[index, 2] #using df.iat[x, y] allows me to find the value occupying the xth row and yth column

# -----------------------------------------------------------------------
# INITIAL CONDITIONS
# -----------------------------------------------------------------------

# defining the intitial satellite conditions outside of loops
sx0 = R_E
sy0 = 0
jx0 = R_J*np.cos(phi)
jy0 = R_J*np.sin(phi)
jvx0 = v_jup_circ * np.sin(-phi) #we measure the angle needed for resolving components of velocity from below the x-axis, so negative phi
jvy0 = v_jup_circ * np.cos(phi)
# combine the initial conditions
states = [sx0, sy0, svx0, svy0, jx0, jy0, jvx0, jvy0]
steps = 2000
t = np.linspace(0, 2*t_transfer, steps)

# -----------------------------------------------------------------------
# EQUATIONS OF MOTION (3-body: Sun, Jupiter, satellite)
# -----------------------------------------------------------------------

#defining my derivates function to use in the loops below:
def derivatives(states, t):
    sx, sy, svx, svy = states[0], states[1], states[2], states[3]
    #now ill define the coords of jupiter
    jx, jy, jvx, jvy = states[4], states[5], states[6], states[7]
    #coord of satellite from jupiter
    x2 = sx - jx
    y2 = sy - jy
    #jupiter second derivatives
    djvxdt = -(G*M*jx)/(jx**2 + jy**2)**1.5
    djvydt = -(G*M*jy)/(jx**2 + jy**2)**1.5
    #satellite second derivatives
    dsvxdt = - G *( (M*sx)/((sx**2 + sy**2)**1.5) + (M_J*x2)/((x2**2 + y2**2)**1.5) )
    dsvydt = - G *( (M*sy)/((sx**2 + sy**2)**1.5) + (M_J*y2)/((x2**2 + y2**2)**1.5) )
    return [svx, svy, dsvxdt, dsvydt, jvx, jvy, djvxdt, djvydt]

# -----------------------------------------------------------------------
# ENERGY VS RTOL SWEEP
# -----------------------------------------------------------------------

# now loop through the tolerances and time steps used in the ode solver and save the energy value

energy_vs_tol = []

rtols = np.logspace(start=-12, stop=-6, num=85, endpoint=True) #using a log space to cover 1e-12 to 1e-7 rtol

for k, rtol in enumerate(rtols):
    sols = sp.integrate.odeint(derivatives, states, t, rtol=rtol, mxstep=int(1e3))
    #assign solutions
    s_x, s_y, s_vx, s_vy = sols.T[:4]
    j_x, j_y, j_vx, j_vy = sols.T[4:]
    #find the final energy of this configuration by looking at the last frame's velocities and positions
    final_KE = 0.5 * (s_vx[-1]**2 + s_vy[-1]**2)
    final_PE = -G * ( M/( s_x[-1]**2 + s_y[-1]**2 )**0.5 + M_J/( (s_x[-1] - j_x[-1])**2 + (s_y[-1] - j_y[-1])**2 )**0.5 )
    energy_vs_tol.append(final_KE + final_PE)

fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(9,9))
ax.plot(rtols, energy_vs_tol, label='Energy/m')
ax.axhline(energy_vs_tol[0], c='black', label='Final energy of {:e}'.format(energy_vs_tol[0]), linestyle='--')
ax.set_xscale('log')
ax.set_ylabel('Final energy/m (J/kg)')
ax.set_xlabel('rTol')
ax.set_title('Fluctuation of energy per unit mass with decreasing r_tolerance, at max steps = 1000')
ax.legend()

# -----------------------------------------------------------------------
# ENERGY VS MAX STEPS SWEEP (4 TRIALS)
# -----------------------------------------------------------------------

num = 85
#now trying the max number of steps per integration. Since the final plots are volotile in variance below a threshold I'll produce 5 of them
mx_steps = np.logspace(start=1, stop=5, num=85, endpoint=True)
rtol = 1e-11
figure, axes = plt.subplots(nrows=2, ncols=2, figsize=(6,6))
axes = axes.flatten()

i = 0
colors = ['red', 'blue', 'orange', 'yellow', 'green']
for i in range(4):
    energy_vs_step = [] #this will store the energy vs max steps. I place it here because i want to repeat the process 4 times for better understanding, and this clears the array each time, reducing the need for indexing.
    for j, mxstep in enumerate(mx_steps):
        #find the final energy given the maxsteps
        sols = sp.integrate.odeint(derivatives, states, t, rtol=rtol, mxstep=int(mxstep))
        #assign solutions
        s_x, s_y, s_vx, s_vy = sols.T[:4]
        j_x, j_y, j_vx, j_vy = sols.T[4:]

        #find the final energy of this configuration by looking at the last frame's velocities and positions
        final_KE = 0.5 * (s_vx[-1]**2 + s_vy[-1]**2)
        final_PE = -G * ( M/( s_x[-1]**2 + s_y[-1]**2 )**0.5 + M_J/( (s_x[-1] - j_x[-1])**2 + (s_y[-1] - j_y[-1])**2 )**0.5 )
        energy_vs_step.append(final_PE + final_KE)

    #having collected the final energy for all max steps, now plot them as a function of max steps
    axes[i].plot(mx_steps, energy_vs_step, c=colors[i], label='plot {}'.format(i))
    axes[i].set_xscale('log')
    axes[i].axhline(energy_vs_step[-1], c='black', label='Final energy of {:e}'.format(energy_vs_step[-1]), linestyle='--')
    axes[i].set_ylabel('Final energy/m (J/kg)')
    axes[i].set_xlabel('max steps per iteration')
    axes[i].legend()
    energy_vs_step.clear()
    #now repeat this 4 times due to the volotility of the early stages

figure.suptitle('Result of final energy per unit mass with increasing integration steps across 4 trials due to volotile flucatuation\nin early stages, with rtol={}.'.format(rtol))
plt.show()
