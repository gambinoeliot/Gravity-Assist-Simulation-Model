"""
Gravity Assist — Hohmann Fixed Phi Plot (phi = 1.7388 rad)
------------------------------------------------------------
Please use a suitable IDE for animations.

Plots the animated trajectory and live energy of the satellite performing
a Hohmann-style gravity assist around Jupiter, with Jupiter's initial
angular position fixed at phi = 1.7388 rad (the refined optimal value
found from gravity_assist_hohmann_energy_scan.py).

Outputs a two-panel animated figure:
  - Left:  satellite and Jupiter trajectory with SOI circles
  - Right: satellite total energy per unit mass over time
"""

import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# -----------------------------------------------------------------------
# CONSTANTS
# -----------------------------------------------------------------------

G = 6.674e-11
M = 1.984e30    # suns mass
M_J = 1.903e27  # jupiter mass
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
# jupiter's sphere of influence
jup_SOI = a*(M_J / M)**(2/5)

def hoh_transfer_time(G, M): #defining the time to complete half an elliptical orbit. IN SECONDS
    return 0.5 * np.sqrt( (4*np.pi**2) / (G*M) * ( a )**3 )

hoh_t_transfer = hoh_transfer_time(G, M) #seconds

# initial starting speed of satellite at earth determined for Hohmann transfer. This will be disected into components later
v_hohmann = np.sqrt( (2*G*M*R_J) / (R_E * ( 2*a )) )

# -----------------------------------------------------------------------
# EQUATIONS OF MOTION (3-body: Sun, Jupiter, satellite)
# -----------------------------------------------------------------------

#derivatives function which will be called regularly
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
# INITIAL CONDITIONS
# -----------------------------------------------------------------------

# now using the phi corresponding to the maximum energy, ill plot the trajectory
phi = 1.7388

# mercury

# venus

# earth

# satellite
sx0 = R_E
sy0 = 0
svx0 = 0
svy0 = v_hohmann

# mars

# jupiter
jx0 = R_J*np.cos(phi)
jy0 = R_J*np.sin(phi)
jvx0 = v_jup_circ * np.sin(-phi) #we measure the angle needed for resolving components of velocity from below the x-axis, so negative phi
jvy0 = v_jup_circ * np.cos(-phi)

# -----------------------------------------------------------------------
# ODE SOLUTION
# -----------------------------------------------------------------------

# define the timescale needed for transfer orbit
steps = 2000
t = np.linspace(0, 2*hoh_t_transfer, steps)

# combine the initial conditions
states = [sx0, sy0, svx0, svy0, jx0, jy0, jvx0, jvy0]
# retrieve the solution for jupiter and the satellite
sols = sp.integrate.odeint(derivatives, states, t, rtol = 1e-10) #changed the tolerance to imporve smoothness. Sols has shape (steps, 8)

"""
The shape of the solutions

sols = [
| sx | sy | svx | svy | jx | jy | jvx | jvy |
1
2
3
...
500
]

sols.T = [
sx | 1, 2, 3, ..., 500
sy |
svx |
svy |
jx |
jy |
jvx |
jvy |
]
"""

#assign solutions
s_x, s_y, s_vx, s_vy = sols.T[:4]
j_x, j_y, j_vx, j_vy = sols.T[4:]

# -----------------------------------------------------------------------
# ANIMATION
# -----------------------------------------------------------------------

#two subplots. One to plot the trajectory, one to plot the energy as a function of time
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 9))

# ----
# plot 1
# ----
# Initialise with empty data for satellite and jupiter paths
sat_path, = ax1.plot([], [], label='Satellite path')  # Satellite path. Comma after name unpacks the list!
jup_path, = ax1.plot([], [], label = 'Jupiter path')
ax1.scatter(0, 0, c='orange', linewidths=5, label='Sun')
#adding jupiter's SOI
circle1 = plt.Circle((jx0/AU, jy0/AU), radius=float(jup_SOI/AU), fill=False, color='green', linewidth=1, label="jupiter SOI") #have to set it with an actual initial value
ax1.add_patch(circle1)
#adding satellite's SOI
circle2 = plt.Circle((sx0/AU, sy0/AU), radius=float(jup_SOI/AU), fill=False, color='black', linewidth=1, label="satellite") #have to set it with an actual initial value
ax1.add_patch(circle2)
# Add time text in upper left corner
time_text = ax1.text(0.02, 0.98, '', transform=ax1.transAxes, verticalalignment='top', fontsize=12, bbox=dict(boxstyle='round',facecolor='wheat', alpha=0.8))

# Set fixed axis limits so the view doesn't jump around. No need to go far beyond R_J
ax1.set_xlim(-R_J/AU - 5, R_J/AU + 5)
ax1.set_ylim(-R_J/AU - 5, R_J/AU + 5)
ax1.set_aspect('equal')
ax1.set_xlabel('x (Au)')
ax1.set_ylabel('y (AU)')
ax1.grid()
ax1.set_title('Trajectory for Hohmann transfer and refined phi angle {:.4f} rad'.format(phi))
ax1.legend()

# ----
# plot 2
# ----
energy_text = ax2.text(0.02, 0.98, '', transform=ax2.transAxes, verticalalignment='top', fontsize=12, bbox=dict(boxstyle='round',facecolor='wheat', alpha=0.8))
energy, = ax2.plot([], [], label='Total Energy per kg')
ax2.set_xlabel('Time (days)')
ax2.set_ylabel('Total Energy / kg')
ax2.set_xlim(left=0, right=t[-1]/86400)
ax2.set_title('Energy per unit mass of the satellite during transfer and\ngravity assist manouever with refined phi value {:.4f} rad'.format(phi))
ax2.legend(loc='upper right')

#the following function is used to update the animated plot with the position of the satellite, forming a trajectory
def update(frame):
    #current coords
    c_sx = s_x[frame]
    c_sy = s_y[frame]
    c_svx = s_vx[frame]
    c_svy = s_vy[frame]
    c_jx = j_x[frame]
    c_jy = j_y[frame]
    #cumulative coords
    sx = s_x[:frame]
    sy = s_y[:frame]
    svx = s_vx[:frame]
    svy = s_vy[:frame]
    jx = j_x[:frame]
    jy = j_y[:frame]

    sat_path.set_data(sx/AU, sy/AU)  # setting coords at particular frame
    jup_path.set_data(jx/AU, jy/AU)
    circle1.set_center([c_jx/AU, c_jy/AU])
    circle2.set_center([c_sx/AU, c_sy/AU])

    # Update time display (convert to days)
    current_time_days = t[frame] / 86400
    time_text.set_text(f'Day: {current_time_days:.0f}')

    # Update live velocity
    current_KE = 0.5 * (c_svx**2 + c_svy**2)
    current_PE = -G * ( M/( c_sx**2 + c_sy**2 )**0.5 + M_J/( (c_sx - c_jx)**2 + (c_sy - c_jy)**2 )**0.5 )
    current_energy = current_KE + current_PE
    energy_text.set_text(f'Energy/kg = {current_energy:.2e} J/kg')

    #update Energy/m plot
    KE = 0.5 * (svx**2 + svy**2)
    PE = -G * ( M/( sx**2 + sy**2 )**0.5 + M_J/( (sx - jx)**2 + (sy - jy)**2 )**0.5 )
    energy.set_data(t[:frame]/86400, KE + PE)      # Recalculate limits based on current frame data
    ax2.relim()
    ax2.autoscale_view()  # Adjust the view to fit the new data

    return sat_path, jup_path, circle1, circle2, time_text, energy_text, energy,

# Use len(s_x) for frames to animate the whole transfer orbit
ani = animation.FuncAnimation(fig=fig, func=update, frames=len(s_x), interval=30, repeat=False)
plt.show()
