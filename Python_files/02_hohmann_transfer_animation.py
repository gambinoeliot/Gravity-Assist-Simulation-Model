"""
Hohmann Transfer Animation
---------------------------
Simulates and animates the Hohmann transfer orbit of a satellite from Earth
to Jupiter, considering only the Sun's gravitational potential (no Jupiter
gravity on the satellite).

Outputs an animated plot showing the satellite and Jupiter's paths over the
transfer window, with a live day counter. Also prints final position
coordinates to confirm the satellite and Jupiter meet at Jupiter's orbit.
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
R_E = 1.495e11   #orbital radius from sun
R_J = 7.778e11
AU = 1.496e11    # metres per AU to reduce axis scale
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

def transfer_time(G, M): #defining the time to complete half an elliptical orbit. IN SECONDS
    return 0.5 * np.sqrt( (4*np.pi**2) / (G*M) * ( a )**3 )

t_transfer = transfer_time(G, M)

print('Time for correct alignment for optimal transit: {:.2f} days'.format(t_synodic))
print('The time for a transfer orbit, assuming delta-v of relatively negligable time, is: {:.2f} days'.format(t_transfer/86400))

phi = np.pi*( 1 - (2*t_transfer) / t_jup_orbit ) # this finds the angle between jupiter relative to the positive x-axis needed for the Hohmann transfer orbit

print('The necessary angle for the Hohmann transfer is: {:.6f} radians'.format(phi))

# velocity needed at earth to get to jupiter orbit:
v_earth_ellip = np.sqrt( (2*G*M*R_J) / (R_E * ( 2*a )) )
print('The required velocity at Earth to transfer the satellite from Earth\'s orbit to Jupiter\'s using a Hohmann transfer orbit is: {:.2f} m/s\nFor reference the orbital velocity for earth orbital is: {:.2f} m/s '.format(v_earth_ellip, v_earth_circ) )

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
t = np.linspace(0, t_transfer, 1000)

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
# ORBIT INTERSECTION VERIFICATION
# -----------------------------------------------------------------------

#confirm intersection of orbits using final coords
x_pos_diff = abs(j_x[-1] - s_x[-1])
y_pos_diff = abs(j_y[-1] - s_y[-1])
x_error_percent = x_pos_diff*100/jup_radius
y_error_percent = y_pos_diff*100/jup_radius
print(
    'The final coordinates of Jupiter and the satellite:\n',
    'j_x: {}, j_y: {}\n'.format(j_x[-1], j_y[-1]),
    's_x: {}, s_y: {}\n'.format(s_x[-1], s_y[-1]),
    'This makes up an x-error of {:.5f}%~and y-error of {:.5f}% when compared to the radius of Jupiter.'.format(x_error_percent, y_error_percent)
)

# -----------------------------------------------------------------------
# ANIMATION
# -----------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 7))

# Initialise with empty data
sat_path, = ax.plot([], [], label='Satellite path')  # Satellite path. Comma after name unpacks the list!
jup_path, = ax.plot([], [], label = 'Jupiter path')
ax.scatter(0, 0, c='orange', linewidths=5, label='Sun')

# Add time text in upper left corner
time_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, verticalalignment='top', fontsize=12, bbox=dict(boxstyle='round',facecolor='wheat', alpha=0.8))

# Set fixed axis limits so the view doesn't jump around. No need to go far beyond R_J
ax.set_xlim(-R_J/AU - 1, R_J/AU + 1)
ax.set_ylim(-R_J/AU - 1, R_J/AU + 1)
ax.set_aspect('equal')
ax.set_xlabel('x (Au)')
ax.set_ylabel('y (AU)')
ax.grid()
ax.legend()

#the following function is used to update the plot with the position of the satellite, forming a trajectory
def update(frame):
    sat_path.set_data(s_x[:frame]/AU, s_y[:frame]/AU)  # setting coords at particular frame
    jup_path.set_data(j_x[:frame]/AU, j_y[:frame]/AU)

    # Update time display (convert to days)
    current_time_days = t[frame] / 86400
    time_text.set_text(f'Day: {current_time_days:.0f}')
    return sat_path, jup_path, time_text

# Use len(s_x) for frames to animate the whole transfer orbit
ani = animation.FuncAnimation(fig=fig, func=update, frames=len(s_x), interval=30, repeat=False)
plt.show()
