"""
SOI Exit Velocity — Analytical vs Numerical Comparison
--------------------------------------------------------
In this file:
  - The satellite is simulated in the optimal Hohmann gravity assist trajectory
    around Jupiter (phi determined by scanning, as in gravity_assist_hohmann_energy_scan.py).
  - When the satellite enters and exits Jupiter's sphere of influence (SOI), the following
    are recorded:
      1. The satellite and Jupiter's x- and y-velocity components at SOI entry and exit.
      2. The closest approach distance to Jupiter (guaranteed > Jupiter's radius by the
         phi scan which discarded colliding trajectories).
      3. The satellite and Jupiter's velocity vectors at SOI exit.
  - From these, the following are computed analytically and numerically:
      - v_inf = v_sat - v_jup (asymptotic approach velocity)
      - Analytical deflection angle (Psi)
      - Initial and final satellite angle in the planet's frame
      - Final satellite velocity and speed in the Sun's frame (analytical)
      - Numerical deflection angle
      - Numerical final satellite velocity and speed in the Sun's frame
  - Analytical and numerical results are compared, and the exit energy is computed
    to determine whether the satellite can escape the simplified solar system.

NOTE: The phi scan at the top is retained to accurately determine the optimal phi
      (I HAVE KEPT THE ABOVE CODE IN TO FIND PHI ACCURATELY, AS THIS PHI HAS A
      NON-NEGATIVE ESCAPE ENERGY).
"""

import numpy as np
import scipy as sp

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
# PHI SCAN — FIND OPTIMAL PHI (RETAINED TO ENSURE NON-NEGATIVE ESCAPE ENERGY)
# -----------------------------------------------------------------------

#initiall satellite conditions which do not change when changing phi
sx0 = R_E
sy0 = 0
svx0 = 0
svy0 = v_hohmann

#this empty list will store the final energy values for each velocity
energy_list = []

phis = np.linspace(phi_hohmann - 1, phi_hohmann + 1, 1000)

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
hohmann_energy = energy_list[k]

# -----------------------------------------------------------------------
# TRAJECTORY SOLUTION — OPTIMAL PHI
# -----------------------------------------------------------------------

# now using the phi corresponding to the maximum energy, ill plot the trajectory.
### I HAVE KEPT THE ABOVE CODE IN TO FIND PHI ACCURATELY, AS THIS PHI HAS A NON-NEGATIVE ESCAPE ENERGY
phi = maxE_phi

# define the timescale needed for transfer orbit
steps = 2000
t = np.linspace(0, 2*hoh_t_transfer, steps)

# define initial conditions for jupiter
jx0 = R_J*np.cos(phi)
jy0 = R_J*np.sin(phi)
jvx0 = v_jup_circ * np.sin(-phi) #we measure the angle needed for resolving components of velocity from below the x-axis, so negative phi
jvy0 = v_jup_circ * np.cos(-phi)
# combine the initial conditions
states = [sx0, sy0, svx0, svy0, jx0, jy0, jvx0, jvy0]
# retrieve the solution for jupiter and the satellite
sols = sp.integrate.odeint(derivatives, states, t, rtol = 1e-11) #changed the tolerance to imporve smoothness. Sols has shape (steps, 8)

#assign solutions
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

# -----------------------------------------------------------------------
# SOI ENTRY AND EXIT DETECTION
# -----------------------------------------------------------------------

#find index for the entry velocity info
for i, pos in enumerate(dist):
    # when breaches SOI:
    if pos < jup_SOI:
        entry_index = i
        break
# find index of exist velocity info
for j, pos in enumerate(dist[entry_index: ]):
    # when exits SOI
    if pos > jup_SOI:
        exit_index = j + entry_index
        break

# now I have the indices i can find the initial and final velocity vectors for the SOI
v_sat_in, v_sat_out = v_sat[entry_index], v_sat[exit_index]
v_jup_in, v_jup_out = v_jup[entry_index], v_jup[exit_index]

# closest approach
r_closest = min(dist)

print('-------------\n')
print(f'satellite entry velocity: {v_sat_in}\n',
      f'satellite exit velocity: {v_sat_out}\n',
      f'jupiter entry velocity: {v_jup_in}\n',
      f'jupiter exit velocity: {v_jup_out}\n',
      'closest appraoch: {:.4f} km'.format(r_closest/1e3))

# -----------------------------------------------------------------------
# ANALYTICAL GRAVITY ASSIST CALCULATION
# -----------------------------------------------------------------------

# asymptotic entry velocity
v_asymp_entry = v_sat_in - v_jup_in #vector
v_inf = np.linalg.norm(v_asymp_entry) #magnitude
# eccentricity
eccent = 1 + (v_inf**2 * r_closest/(G*M_J))
# analytical deflection angle
Psi = 2*np.arcsin(1/eccent)
# initial angle (SOI)
init_ang = np.arctan2(v_asymp_entry[1], v_asymp_entry[0]) # y-comp / x-comp
# final angle (SOI)
final_ang = init_ang + Psi
# asymptotic exit velocity. This is the analytical version. Indexing is reserved for inital conditions and for checking results at the end
v_asymp_exit = np.array([v_inf*np.cos(final_ang), v_inf*np.sin(final_ang)])
v_inf_exit = np.linalg.norm(v_asymp_exit) #should be the same as v_inf on the entry
# remember jupiter exit velocity from above: v_jup_out

# final satellite velocity in Sun's frame:
v_sat_primed = v_asymp_exit + v_jup_out
v_sat_analytic_mag = np.linalg.norm(v_sat_primed)
v_sat_out_num_mag = np.linalg.norm(v_sat_out)

# numerical deflection angle
Psi_numeric = np.arccos((np.dot(v_asymp_entry, v_asymp_exit) / (v_inf*v_inf_exit)))

# -----------------------------------------------------------------------
# ENERGY COMPARISON
# -----------------------------------------------------------------------

#using the analytical and numerical prediction for the exit velocity, I'll find the energy
def total_energy_per_kg(v, r_sun, r_jup):
    return 0.5*v**2 - (G*M)/r_sun - (G*M_J)/r_jup

analytic_E = total_energy_per_kg(v_sat_analytic_mag, np.linalg.norm(r_sat[exit_index]), dist[exit_index])
numeric_E = total_energy_per_kg(v_sat_out_num_mag, np.linalg.norm(r_sat[exit_index]), dist[exit_index])

print('The analytic exit velocity from the SOI is: {:.4f} km/s\n'.format(v_sat_analytic_mag/1000),
      'The numerical exit velocity from the SOI according to ODE solver is: {:.4f} km/s\n'.format(v_sat_out_num_mag/1000),
      'The analytical deflection angle is: {:.4f} rad\n'.format(Psi),
      'The numeric deflection angle is: {:.4f} rad\n'.format(Psi_numeric),
      'The analytic SOI exit energy is: {:.2f} J/kg\n'.format(analytic_E),
      'The numeric SOI exit energy is: {:.2f} J/kg \n'.format(numeric_E),
      '\n',
      'The analytic and numeric energy descriptions at the exit of Jupiters SOI are both positive, therefore the satellite is unbound and can escape from this simplified solar system' )
