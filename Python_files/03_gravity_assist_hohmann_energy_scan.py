"""
Gravity Assist — Hohmann Energy Scan
--------------------------------------
Please use a suitable IDE for animations.

In this file:
  - The gravitational potential of Jupiter is included in the satellite's equations of motion.
  - The gravity assist is performed using initial satellite conditions from the Hohmann transfer.
  - A range of Jupiter lead angles (phi) are iterated through to find the one that maximises
    the satellite's total energy after a fixed time period (2 x Hohmann transfer time).
  - Using the optimal phi, the trajectory of Jupiter and the satellite is animated alongside
    a live plot of the satellite's total energy over time.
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

hoh_t_transfer = 0.5 * np.sqrt( (4*np.pi**2) / (G*M) * ( a )**3 ) #seconds

phi_hohmann = np.pi*( 1 - (2*hoh_t_transfer) / t_jup_orbit ) # this finds the angle between jupiter relative to +x-axis needed for gravity assist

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
# PHI SCAN — FIND PHI THAT MAXIMISES FINAL ENERGY (HOHMANN LAUNCH VELOCITY)
# -----------------------------------------------------------------------

#-------------------------------------
# Below I'll find the phi which maximises the engergy after the gravity assist with the hohmann initial velocity

phis = np.linspace(phi_hohmann - 1, phi_hohmann + 1, 1000)

#initiall satellite conditions which do not change when changing phi
sx0 = R_E
sy0 = 0
svx0 = 0
svy0 = v_hohmann

#this empty list will store the final energy values for each velocity
energy_list = []

for i, phi in enumerate(phis):

    # define the timescale needed for transfer orbit
    steps = 1000
    t = np.linspace(0, 2*hoh_t_transfer, steps)

    # define initial conditions for jupiter and the satellite
    jx0 = R_J*np.cos(phi)
    jy0 = R_J*np.sin(phi)
    jvx0 = v_jup_circ * np.sin(-phi) #we measure the angle needed for resolving components of velocity from below the x-axis, so negative phi
    jvy0 = v_jup_circ * np.cos(-phi)

    # combine the initial conditions
    states = [sx0, sy0, svx0, svy0, jx0, jy0, jvx0, jvy0]
    # retrieve the solution for jupiter and the satellite
    sols = sp.integrate.odeint(derivatives, states, t, rtol = 1e-11) #changed the tolerance to imporve smoothness. Sols has shape (steps, 8)
    # assigning solutions to jupiter and satellite
    s_x, s_y, s_vx, s_vy = sols.T[:4]
    j_x, j_y, j_vx, j_vy = sols.T[4:]

    #position & velocity vector for satellite
    r_sat = np.column_stack((s_x, s_y))
    v_sat = np.column_stack((s_vx, s_vy))
    #position & velocity vector for Jupiter
    r_jup = np.column_stack((j_x, j_y))
    v_jup = np.column_stack((j_vx, j_vy))
    # distance between satellite & jupiter
    dist = [ np.linalg.norm(r_sat[i] - r_jup[i]) for i in range(len(r_sat)) ]

    #find the final energy of this configuration by looking at the last frame's velocities and positions
    final_KE = 0.5 * (s_vx[-1]**2 + s_vy[-1]**2)
    final_PE = -G * ( M/( s_x[-1]**2 + s_y[-1]**2 )**0.5 + M_J/( (s_x[-1] - j_x[-1])**2 + (s_y[-1] - j_y[-1])**2 )**0.5 )
    if any(d < jup_radius for d in dist):
        energy_list.append(0)
    else:
        energy_list.append(final_KE/ 1e6 + final_PE / 1e6)

#finding the information for maximum energy
max_energy = max(energy_list) #maximum energy achieved
index_maxE = energy_list.index(max_energy)
maxE_phi = phis[index_maxE]
#finding the energy for the original Hohmann phi angle (with no jupiter potential considered) by finding the closest value in the linspace of phis
for k, phi in enumerate(phis):
    if phi > phi_hohmann:
        predicted_phi = phi
        index_hohmann_phi = k
        break
hohmann_energy = energy_list[index_hohmann_phi]

plt.plot(phis, energy_list, label='Energy per kg')
plt.scatter(maxE_phi, max_energy, label='Maximum energy/kg achieved: {:.2f} MJ/kg\nat phi angle: {:.4f} radians'.format(max_energy, maxE_phi), c = 'r')
plt.scatter(predicted_phi, hohmann_energy, c='black', label='Hohmann predicted phi = {:.4f} radians yields {:.4f} MJ/kg'.format(predicted_phi, hohmann_energy))
plt.xlabel('Jupiter-x-axis angle phi (radians)')
plt.ylabel('Energy per unit mass (MJ/kg)')
plt.title('Final energy per unit mass after {:.0f} days from launch using a\nHohmann style transfer orbit as a function of Jupiters angular position upon launch.'.format(2*hoh_t_transfer / 86400))
plt.legend()

# -----------------------------------------------------------------------
# TRAJECTORY ANIMATION — OPTIMAL PHI
# -----------------------------------------------------------------------

# now using the phi corresponding to the maximum energy, ill plot the trajectory
phi = maxE_phi

# define the timescale needed for transfer orbit
steps = 2000
t = np.linspace(0, 2*hoh_t_transfer, steps)

# define initial conditions for jupiter and the satellite
jx0 = R_J*np.cos(phi)
jy0 = R_J*np.sin(phi)
jvx0 = v_jup_circ * np.sin(-phi) #we measure the angle needed for resolving components of velocity from below the x-axis, so negative phi
jvy0 = v_jup_circ * np.cos(-phi)
# combine the initial conditions
states = [sx0, sy0, svx0, svy0, jx0, jy0, jvx0, jvy0]
# retrieve the solution for jupiter and the satellite
sols = sp.integrate.odeint(derivatives, states, t, rtol = 1e-11) #changed the tolerance to imporve smoothness. Sols has shape (steps, 8)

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

print(maxE_phi)
