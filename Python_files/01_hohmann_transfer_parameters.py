"""
Hohmann Transfer Parameters
----------------------------
Calculates and prints the key orbital parameters for a Hohmann transfer
from Earth to Jupiter:
  - Synodic period (time between optimal launch windows)
  - Transfer time (half the elliptical period)
  - Required lead angle phi between Jupiter and the satellite at launch
  - Required launch velocity at Earth's orbit

Also sets up the ODEs for the satellite's position and velocity and calls
the odeint solver, though plotting is handled in hohmann_transfer_animation.py.
"""

import numpy as np
import scipy as sp

# -----------------------------------------------------------------------
# CONSTANTS
# -----------------------------------------------------------------------

#defining needed constants
G = 6.674e-11
M = 1.984e30
R_E = 1.495e11
R_J = 7.778e11

# -----------------------------------------------------------------------
# ORBITAL PARAMETERS
# -----------------------------------------------------------------------

def transfer_time(G, M, R_E, R_J): #defining the time to complete half an elliptical orbit
    return 0.5 * np.sqrt( (4*np.pi**2) / (G*M) * ( (R_E + R_J)/2 )**3 ) / 86400 , 'days'

#finding the orbital times of the Earth and Jupiter around the Sun
t_j = 2 * np.pi * np.sqrt(R_J**3 / (G * M))
t_e = 2 * np.pi * np.sqrt(R_E**3 / (G * M))

t_synodic = ((t_j * t_e) / abs(t_j - t_e)) / (86400) # the time for the same relative orbital conditions to be met by jupiter and earth
t_transfer = transfer_time(G, M, R_E, R_J)[0]

print('Time for correct alignment for optimal transit: {:.2f} days'.format(t_synodic))
print('The time for a transfer orbit, assuming delta-v of relatively negligable time, is: {:.2f} days'.format(t_transfer))

phi = np.pi*( 1 - (2*t_transfer) / t_j ) # this finds the angle between jupiter relative to earth needed for the Hohmann transfer orbit

print('The necessary angle for the Hohmann transfer is: {:.6f} radians'.format(phi))

# velocity needed at earth to get to jupiter orbit:
v_earth_ellip = np.sqrt( (2*G*M*R_J) / (R_E * ( R_E + R_J )) )
print('The required velocity at Earth to transfer the satellite from Earth\'s orbit to Jupiter\'s using a Hohmann transfer orbit is: {:.2f} m/s'.format(v_earth_ellip) )

# -----------------------------------------------------------------------
# EQUATIONS OF MOTION (separated, single-variable form)
# -----------------------------------------------------------------------

def dxdt(vx):
    return vx

def dydt(vy):
    return vy

def dvxdt(x, y):
    return -(G*M)/(x**2 + y**2) * x

def dvydt(x, y):
    return -(G*M)/(x**2 + y**2) * y

# -----------------------------------------------------------------------
# ODE SOLUTION
# -----------------------------------------------------------------------

time = np.linspace(0, t_transfer*2, 100) #creating a space for time to exist on

# find positions and velocities for time specified
vx = sp.integrate.odeint(dvxdt, 0, time)
vy = sp.integrate.odeint(dvydt, v_earth_ellip, time)
x = sp.integrate.odeint(dxdt, R_E, time)
y = sp.integrate.odeint(dydt, 0, time)
