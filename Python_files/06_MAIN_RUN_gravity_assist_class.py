"""
Gravity Assist Class — Generalised Planet Interface
-----------------------------------------------------
Please use a suitable IDE for animations.

Defines the GravityAssist class, which takes a planet name ('Mars' or 'Jupiter')
at initialisation and exposes three methods corresponding to the three experiments:

  1. max_energy_hohmann_traj  — finds and plots the maximum satellite energy using
                                 a Hohmann-style transfer orbit (phi scan only).
  2. max_energy_perturbed     — finds and plots the maximum satellite energy using
                                 a perturbed-style transfer orbit (phi + velocity scan).
  3. soi_exit_velocity        — compares the analytical and numerical exit velocity
                                 from the planet's sphere of influence (SOI) using the
                                 Hohmann method.

Run from the command line: the user is prompted to select a planet and an experiment number.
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
M_J = 1.903e27  # Jupiter's mass
M_M = 6.4171e23 # mars' mass
R_E = 1.495e11  # orbital radius from sun
R_J = 7.778e11  # Jupiter's orbital radius
R_M = 2.28e11   # Mars' orbital radius
mercury_orbital_r = 5.79e10  #radius or mercury's orbit for closeness condition of satellite
AU = 1.496e11   # metres per AU to reduce axis scale

jup_radius = 6.985e7
mars_radius = 3.39e6
earth_radius = 6.368e6

# -----------------------------------------------------------------------
# CLASS DEFINITION
# -----------------------------------------------------------------------

class GravityAssist:

    def __init__(self, planet):
        self.planet = planet

    # -------------------------------------------------------------------
    # PLANETARY & SATELLITE PARAMETERS
    # -------------------------------------------------------------------

    def planetary_parameters(self, G, M, M_planet, R_planet, R_E):
        #finding the orbital times of the Earth and planet around the Sun
        t_planet_orbit = 2 * np.pi * np.sqrt(R_planet**3 / (G * M))
        t_earth_orbit = 2 * np.pi * np.sqrt(R_E**3 / (G * M))

        #finding the orbital velocities of earth and planet in their orbit
        v_earth_circ = np.sqrt( (G*M)/R_E )
        v_planet_circ = np.sqrt( (G*M)/R_planet )

        #time period for Hohmann transfer possibility
        t_synodic = ((t_planet_orbit * t_earth_orbit) / abs(t_planet_orbit - t_earth_orbit)) / (86400) # the time for the same relative orbital conditions...
        #...to be met by planet and earth

        # defining the semi-major axis
        a = (R_E + R_planet)/2
        # planet's sphere of influence
        planet_SOI = a*(M_planet / M)**(2/5)

        hoh_t_transfer = 0.5 * np.sqrt( (4*np.pi**2) / (G*M) * ( a )**3 ) #seconds

        phi_hohmann = np.pi*( 1 - (2*hoh_t_transfer) / t_planet_orbit ) # this finds the angle between planet relative to +x-axis needed for gravity assist

        # initial starting speed of satellite at earth determined for Hohmann transfer. This will be disected into components later
        v_hohmann = np.sqrt( (2*G*M*R_planet) / (R_E * ( 2*a )) )

        return t_planet_orbit, t_earth_orbit, hoh_t_transfer, v_earth_circ, v_planet_circ, t_synodic, planet_SOI, phi_hohmann, v_hohmann
        # returns t_planet_orbit, t_earth_orbit, v_earth_circ, v_planet_circ, t_synodic, planet_SOI, phi_hohmann, v_hohmann

    # -------------------------------------------------------------------
    # MAXIMUM ENERGY — HOHMANN-STYLE TRANSFER
    # -------------------------------------------------------------------

    def max_energy_hohmann_traj(self, phi_hohmann, G, M, M_planet, R_E, R_planet, v_hohmann, v_planet_circ, hoh_t_transfer, planet_SOI, plots):
        if self.planet == 'Mars':
            phis = np.linspace(phi_hohmann - 0.05, phi_hohmann + 0.05, 1000)
        elif self.planet == 'Jupiter':
            phis = np.linspace(phi_hohmann - 1, phi_hohmann + 1, 1000)

        #derivatives function which will be called regularly
        def derivatives(states, t):
            sx, sy, svx, svy = states[0], states[1], states[2], states[3]
            #now ill define the coords of planet
            px, py, pvx, pvy = states[4], states[5], states[6], states[7]
            #coord of satellite from planet
            x2 = sx - px
            y2 = sy - py
            # planet second derivatives
            dpvxdt = -(G*M*px)/(px**2 + py**2)**1.5
            dpvydt = -(G*M*py)/(px**2 + py**2)**1.5
            #satellite second derivatives
            dsvxdt = - G *( (M*sx)/((sx**2 + sy**2)**1.5) + (M_planet*x2)/((x2**2 + y2**2)**1.5) )
            dsvydt = - G *( (M*sy)/((sx**2 + sy**2)**1.5) + (M_planet*y2)/((x2**2 + y2**2)**1.5) )
            return [svx, svy, dsvxdt, dsvydt, pvx, pvy, dpvxdt, dpvydt]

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

            # define initial conditions for planet and the satellite
            px0 = R_planet*np.cos(phi)
            py0 = R_planet*np.sin(phi)
            pvx0 = v_planet_circ * np.sin(-phi) #we measure the angle needed for resolving components of velocity from below the x-axis, so negative phi
            pvy0 = v_planet_circ * np.cos(-phi)

            # combine the initial conditions
            states = [sx0, sy0, svx0, svy0, px0, py0, pvx0, pvy0]
            # retrieve the solution for planet and the satellite
            rtol = 1e-11
            sols = sp.integrate.odeint(derivatives, states, t, rtol=rtol) #changed the tolerance to imporve smoothness. Sols has shape (steps, 8)
            # assigning solutions to planet and satellite
            s_x, s_y, s_vx, s_vy = sols.T[:4]
            p_x, p_y, p_vx, p_vy = sols.T[4:]

            #position & velocity vector for satellite
            r_sat = np.column_stack((s_x, s_y))
            #position & velocity vector for planet
            r_plan = np.column_stack((p_x, p_y))
            # distance between satellite & planet
            dist = [ np.linalg.norm(r_sat[i] - r_plan[i]) for i in range(len(r_sat)) ]

            #find the final energy of this configuration by looking at the last frame's velocities and positions
            final_KE = 0.5 * (s_vx[-1]**2 + s_vy[-1]**2)
            final_PE = -G * ( M/( s_x[-1]**2 + s_y[-1]**2 )**0.5 + M_planet/( (s_x[-1] - p_x[-1])**2 + (s_y[-1] - p_y[-1])**2 )**0.5 )
            if self.planet == 'Mars':
                planet_radius = mars_radius
            elif self.planet == 'Jupiter':
                planet_radius = jup_radius

            # ensure no collision with the planet
            if any(d < planet_radius for d in dist):
                energy_list.append(np.nan)
            else:
                energy_list.append(final_KE/ 1e6 + final_PE / 1e6)

        #finding the information for maximum energy
        max_energy = max(energy_list) #maximum energy achieved
        index_maxE = energy_list.index(max_energy)
        maxE_phi = phis[index_maxE]
        #finding the energy for the original Hohmann phi angle (with no planet potential considered) by finding the closest value in the linspace of phis
        for k, phi in enumerate(phis):
            if phi > phi_hohmann:
                predicted_phi = phi
                index_hohmann_phi = k
                break
        hohmann_energy = energy_list[index_hohmann_phi]

        if plots == 'yes':
            plt.plot(phis, energy_list, label='Energy per kg')
            plt.scatter(maxE_phi, max_energy, label='Maximum energy/kg achieved: {:.2f} MJ/kg\nat phi angle: {:.4f} radians'.format(max_energy, maxE_phi), c = 'r')
            plt.scatter(predicted_phi, hohmann_energy, c='black', label='Hohmann predicted phi = {:.4f} radians yields {:.4f} MJ/kg'.format(predicted_phi, hohmann_energy))
            plt.xlabel(f'{self.planet}-x-axis angle phi (radians)')
            plt.ylabel('Energy per unit mass (MJ/kg)')
            plt.title('Final energy per unit mass after {:.0f} days from launch using a\nHohmann style transfer orbit as a function of {}`s angular position upon launch.'.format(2*hoh_t_transfer / 86400, self.planet))
            plt.legend()

        # now using the phi corresponding to the maximum energy, ill plot the trajectory
        phi = maxE_phi

        # define the timescale needed for transfer orbit
        steps = 2000
        t = np.linspace(0, 2*hoh_t_transfer, steps)

        # define initial conditions for planet and the satellite
        px0 = R_planet*np.cos(phi)
        py0 = R_planet*np.sin(phi)
        pvx0 = v_planet_circ * np.sin(-phi) #we measure the angle needed for resolving components of velocity from below the x-axis, so negative phi
        pvy0 = v_planet_circ * np.cos(-phi)
        # combine the initial conditions
        states = [sx0, sy0, svx0, svy0, px0, py0, pvx0, pvy0]
        # retrieve the solution for planet and the satellite
        sols = sp.integrate.odeint(derivatives, states, t, rtol = 1e-11) #changed the tolerance to imporve smoothness. Sols has shape (steps, 8)

        #assign solutions
        s_x, s_y, s_vx, s_vy = sols.T[:4]
        p_x, p_y, p_vx, p_vy = sols.T[4:]

        if plots == 'yes':
            #two subplots. One to plot the trajectory, one to plot the energy as a function of time
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 9))

            # ----
            # plot 1
            # ----
            # Initialise with empty data for satellite and planet paths
            sat_path, = ax1.plot([], [], label='Satellite path')  # Satellite path. Comma after name unpacks the list!
            planet_path, = ax1.plot([], [], label = f'{self.planet}`s path')
            ax1.scatter(0, 0, c='orange', linewidths=5, label='Sun')
            # adding planet's SOI
            circle1 = plt.Circle((px0/AU, py0/AU), radius=float(planet_SOI/AU), fill=False, color='green', linewidth=1, label=f"{self.planet}`s SOI") #have to set it with an actual initial value
            ax1.add_patch(circle1)
            #adding satellite's SOI
            circle2 = plt.Circle((sx0/AU, sy0/AU), radius=float(planet_SOI/AU), fill=False, color='black', linewidth=1, label="satellite") #have to set it with an actual initial value
            ax1.add_patch(circle2)
            # Add time text in upper left corner
            time_text = ax1.text(0.02, 0.98, '', transform=ax1.transAxes, verticalalignment='top', fontsize=12, bbox=dict(boxstyle='round',facecolor='wheat', alpha=0.8))

            # Set fixed axis limits so the view doesn't jump around. No need to go far beyond R_planet
            ax1.set_xlim(-R_planet/AU - 5, R_planet/AU + 5)
            ax1.set_ylim(-R_planet/AU - 5, R_planet/AU + 5)
            ax1.set_aspect('equal')
            ax1.set_xlabel('x (Au)')
            ax1.set_ylabel('y (AU)')
            ax1.grid()
            ax1.set_title('Trajectory for Hohmann transfer and refined phi angle {:.4f} rad\nfor {}'.format(phi, self.planet))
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
                c_px = p_x[frame]
                c_py = p_y[frame]
                #cumulative coords
                sx = s_x[:frame]
                sy = s_y[:frame]
                svx = s_vx[:frame]
                svy = s_vy[:frame]
                px = p_x[:frame]
                py = p_y[:frame]

                sat_path.set_data(sx/AU, sy/AU)  # setting coords at particular frame
                planet_path.set_data(px/AU, py/AU)
                circle1.set_center([c_px/AU, c_py/AU])
                circle2.set_center([c_sx/AU, c_sy/AU])

                # Update time display (convert to days)
                current_time_days = t[frame] / 86400
                time_text.set_text(f'Day: {current_time_days:.0f}')

                # Update live velocity
                current_KE = 0.5 * (c_svx**2 + c_svy**2)
                current_PE = -G * ( M/( c_sx**2 + c_sy**2 )**0.5 + M_planet/( (c_sx - c_px)**2 + (c_sy - c_py)**2 )**0.5 )
                current_energy = current_KE + current_PE
                energy_text.set_text(f'Energy/kg = {current_energy:.2e} J/kg')

                #update Energy/m plot
                KE = 0.5 * (svx**2 + svy**2)
                PE = -G * ( M/( sx**2 + sy**2 )**0.5 + M_planet/( (sx - px)**2 + (sy - py)**2 )**0.5 )
                energy.set_data(t[:frame]/86400, KE + PE)      # Recalculate limits based on current frame data
                ax2.relim()
                ax2.autoscale_view()  # Adjust the view to fit the new data

                return sat_path, planet_path, circle1, circle2, time_text, energy_text, energy,

            # Use len(s_x) for frames to animate the whole transfer orbit
            ani = animation.FuncAnimation(fig=fig, func=update, frames=len(s_x), interval=30, repeat=False)
            plt.show()

        elif plots == 'no':
            return s_x, s_y, s_vx, s_vy, p_x, p_y, p_vx, p_vy
        # returns s_x, s_y, s_vx, s_vy, p_x, p_y, p_vx, p_vy if plots=False

    # -------------------------------------------------------------------
    # MAXIMUM ENERGY — PERTURBED TRANSFER
    # -------------------------------------------------------------------

    def max_energy_perturbed(self, G, M, M_planet, R_E, R_planet, v_hohmann, v_planet_circ, hoh_t_transfer, planet_SOI):

        # FUNCTIONS AND PARAMETERS NEEDED FOR ENERGY CALCULATION

        #Range of phi angles to cycle through
        phis = np.linspace(0, 2*np.pi, 180) #every other degree (improves processing time whilst giving good estimate)

        #this empty list will store the final energy values for each velocity
        energy_list = []

        #defining my derivates function to use in the loops below:
        def derivatives(states, t):
            sx, sy, svx, svy = states[0], states[1], states[2], states[3]
            #now ill define the coords of planet
            px, py, pvx, pvy = states[4], states[5], states[6], states[7]
            #coord of satellite from planet
            x2 = sx - px
            y2 = sy - py
            # planet second derivatives
            dpvxdt = -(G*M*px)/(px**2 + py**2)**1.5
            dpvydt = -(G*M*py)/(px**2 + py**2)**1.5
            #satellite second derivatives
            dsvxdt = - G *( (M*sx)/((sx**2 + sy**2)**1.5) + (M_planet*x2)/((x2**2 + y2**2)**1.5) )
            dsvydt = - G *( (M*sy)/((sx**2 + sy**2)**1.5) + (M_planet*y2)/((x2**2 + y2**2)**1.5) )
            return [svx, svy, dsvxdt, dsvydt, pvx, pvy, dpvxdt, dpvydt]

        # the below threshold is needed to maintain a limit on the KE allowed. I define this here to conserve processing time in the loop
        #now ill ensure the initial KE is kept within 1% of the Hohmann initial value
        v_error = v_hohmann / 200 # v_hohmann ±0.5%
        vsquared_l_error = (v_hohmann - v_error)**2 #finding the lower and upper error bound for the velocity squared
        vsquared_u_error = (v_hohmann + v_error)**2

        # defining the intitial satellite conditions outside of loops
        sx0 = R_E
        sy0 = 0
        vy_initials = np.linspace(0, int(v_hohmann), 50)
        vx_initials = np.linspace(-int(v_hohmann), int(v_hohmann), 100)

        # setting up an empty list to store the best energy values. For each velocity configuration I find the optimal phi with its energy. This is what is added, and then I change the velcoity configuration. Ill later add this to a pandas df
        energy_df = []

        # the configuration loops iterating through vx, vy and phi angle to find other possible trajectories with positive energies

        for k, svx0 in enumerate(vx_initials):
            for j, svy0 in enumerate(vy_initials):
                if vsquared_l_error <= (svx0**2 + svy0**2) <= vsquared_u_error:

                    #will store the energy for each value of phi, along with the velocities
                    energy_list = np.zeros(shape=(len(phis), 4))

                    for i, phi in enumerate(phis):

                        # define the timescale needed for transfer orbit
                        steps = 300 #reducing step size as i only need accuracy in latefr stages when trajectory should be smoother
                        t = np.linspace(0, 2*hoh_t_transfer, steps)

                        # define initial conditions for planet and the satellite
                        px0 = R_planet*np.cos(phi)
                        py0 = R_planet*np.sin(phi)
                        pvx0 = v_planet_circ * np.sin(-phi) #we measure the angle needed for resolving components of velocity from below the x-axis, so negative phi
                        pvy0 = v_planet_circ * np.cos(phi)

                        # combine the initial conditions
                        states = [sx0, sy0, svx0, svy0, px0, py0, pvx0, pvy0]
                        # retrieve the solution for planet and the satellite
                        sols = sp.integrate.odeint(derivatives, states, t, rtol = 1e-8) #changed the tolerance to imporve smoothness. Sols has shape (steps, 8)
                        # assigning solutions to planet and satellite
                        s_x, s_y, s_vx, s_vy = sols.T[:4]
                        p_x, p_y, p_vx, p_vy = sols.T[4:]

                        #position & velocity vector for satellite
                        r_sat = np.column_stack((s_x, s_y))
                        v_sat = np.column_stack((s_vx, s_vy))
                        #position & velocity vector for planet
                        r_planet = np.column_stack((p_x, p_y))
                        v_planet = np.column_stack((p_vx, p_vy))
                        # distance between satellite & planet
                        dist = [ np.linalg.norm(r_sat[i] - r_planet[i]) for i in range(len(r_sat)) ]

                        #find the final energy of this configuration by looking at the last frame's velocities and positions
                        final_KE = 0.5 * (s_vx[-1]**2 + s_vy[-1]**2)
                        final_PE = -G * ( M/( s_x[-1]**2 + s_y[-1]**2 )**0.5 + M_planet/( (s_x[-1] - p_x[-1])**2 + (s_y[-1] - p_y[-1])**2 )**0.5 )
                        final_energy = final_KE + final_PE

                        #before adding energies to the list ill ensure they dont go beyond mercury
                        radius_sq = []
                        for r in range(0, len(s_x)):
                            radius_sq.append(s_x[r]**2 + s_y[r]**2)

                        if self.planet == 'Mars':
                            planet_radius = mars_radius
                        elif self.planet == 'Jupiter':
                            planet_radius = jup_radius
                        if any(r_squared < mercury_orbital_r**2 for r_squared in radius_sq) or any(d < planet_radius for d in dist):
                            final_energy = -np.inf  #prevents the satellite from breaching the orbit of mercury and being destroyed. prevents inf energy values. prevents closest approach breaching planet's body
                        energy_list[i] = [float(phi), float(svx0), float(svy0), float(final_energy)]

                    #now ill find the configuration row index for all phi of this velocity config with max energy
                    try:
                        index = np.where(energy_list == max(energy_list[:, 3]))
                        #adding this configuration to the overall energy list
                        energy_df.append(energy_list[index[0][0]].tolist())
                    except:
                        energy_df.append([np.nan, np.nan, np.nan, np.nan])

        # finding the data for the maximum energy after gravity assist

        print('--------\n', 'DONE\n','----------')
        #extract maximum energy data
        energy_df_array = np.array(energy_df)
        row_index = np.where(energy_df_array == max(energy_df_array[:, 3]))[0][0]
        max_energy_data = energy_df_array[row_index]
        print(max_energy_data)

        cols = ['Phi', 'Svx0', 'Svy0','Final Total Energy']
        # Convert list of lists directly into a DataFrame
        energy_df = pd.DataFrame(energy_df, columns=cols)
        # Save to CSV
        directory = '/Users/eliotgambino/Library/CloudStorage/OneDrive-UniversityofBirmingham/Uni-Documents/Year3/modules/scientific-computing-2/project/max_energy_data/'
        energy_df.to_csv(directory + self.planet + 'max_perturbed_energy.csv', index=False)

        # plotting the trajectory of maximum energy

        # define initial conditions for planet and the satellite
        phi, svx0, svy0 = max_energy_data[0], max_energy_data[1], max_energy_data[2]
        px0 = R_planet*np.cos(phi)
        py0 = R_planet*np.sin(phi)
        pvx0 = v_planet_circ * np.sin(-phi) #we measure the angle needed for resolving components of velocity from below the x-axis, so negative phi
        pvy0 = v_planet_circ * np.cos(phi)
        # NOW PLOT THE COURSE OF MAXIMUM ENERGY
        states = [sx0, sy0, svx0, svy0, px0, py0, pvx0, pvy0]
        steps = 2000
        t = np.linspace(0, 2*hoh_t_transfer, steps)
        # retrieve the solution for planet and the satellite
        sols = sp.integrate.odeint(derivatives, states, t, rtol = 1e-11) #changed the tolerance to imporve smoothness. Sols has shape (steps, 8)
        s_x, s_y, s_vx, s_vy = sols.T[:4]
        p_x, p_y, p_vx, p_vy = sols.T[4:]

        # two subplots. One to plot the trajectory, one to plot the energy as a function of time
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 9))

        # ----
        # plot 1
        # ----
        # Initialise with empty data for satellite and planet paths
        sat_path, = ax1.plot([], [], label='Satellite`s path')  # Satellite path. Comma after name unpacks the list!
        planet_path, = ax1.plot([], [], label = f'{self.planet}`s path')
        ax1.scatter(0, 0, c='orange', linewidths=5, label='Sun')
        #adding planet's SOI
        circle1 = plt.Circle((px0/AU, py0/AU), radius=float(planet_SOI/AU), fill=False, color='green', linewidth=1, label=f"{self.planet}`s SOI") #have to set it with an actual initial value
        ax1.add_patch(circle1)
        #adding satellite's SOI
        circle2 = plt.Circle((sx0/AU, sy0/AU), radius=float(planet_SOI/AU), fill=False, color='black', linewidth=1, label="satellite") #have to set it with an actual initial value
        ax1.add_patch(circle2)
        # Add time text in upper left corner
        time_text = ax1.text(0.02, 0.98, '', transform=ax1.transAxes, verticalalignment='top', fontsize=12, bbox=dict(boxstyle='round',facecolor='wheat', alpha=0.8))

        # Set fixed axis limits so the view doesn't jump around. No need to go far beyond R_planet
        ax1.set_xlim(-R_planet/AU - 5, R_planet/AU + 5)
        ax1.set_ylim(-R_planet/AU - 5, R_planet/AU + 5)
        ax1.set_aspect('equal')
        ax1.set_xlabel('x (Au)')
        ax1.set_ylabel('y (AU)')
        ax1.grid()
        ax1.set_title('Trajectory: Phi = {:.4f}, Ux = {:.4f}m/s, Uy = {:.2f} m/s for {}'.format(phi, svx0, svy0, self.planet))
        ax1.legend()

        # ----
        # plot 2
        # ----
        energy_text = ax2.text(0.02, 0.98, '', transform=ax2.transAxes, verticalalignment='top', fontsize=12, bbox=dict(boxstyle='round',facecolor='wheat', alpha=0.8))
        energy, = ax2.plot([], [], label='Total Energy per kg')
        ax2.set_xlabel('Time (days)')
        ax2.set_ylabel('Total Energy / kg')
        ax2.set_xlim(left=0, right=t[-1]/86400)
        ax2.set_title(f'Energy per unit mass of the satellite during transfer and\ngravity assist manouever around {self.planet}')
        ax2.legend(loc='upper right')

        #the following function is used to update the animated plot with the position of the satellite, forming a trajectory
        def update(frame):
            #current coords
            c_sx = s_x[frame]
            c_sy = s_y[frame]
            c_svx = s_vx[frame]
            c_svy = s_vy[frame]
            c_px = p_x[frame]
            c_py = p_y[frame]
            #cumulative coords
            sx = s_x[:frame]
            sy = s_y[:frame]
            svx = s_vx[:frame]
            svy = s_vy[:frame]
            px = p_x[:frame]
            py = p_y[:frame]

            sat_path.set_data(sx/AU, sy/AU)  # setting coords at particular frame
            planet_path.set_data(px/AU, py/AU)
            circle1.set_center([c_px/AU, c_py/AU])
            circle2.set_center([c_sx/AU, c_sy/AU])

            # Update time display (convert to days)
            current_time_days = t[frame] / 86400
            time_text.set_text(f'Day: {current_time_days:.0f}')

            # Update live velocity
            current_KE = 0.5 * (c_svx**2 + c_svy**2)
            current_PE = -G * ( M/( c_sx**2 + c_sy**2 )**0.5 + M_planet/( (c_sx - c_px)**2 + (c_sy - c_py)**2 )**0.5 )
            current_energy = current_KE + current_PE
            energy_text.set_text(f'Energy/kg = {current_energy:.2e} J/kg')

            #update Energy/m plot
            KE = 0.5 * (svx**2 + svy**2)
            PE = -G * ( M/( sx**2 + sy**2 )**0.5 + M_planet/( (sx - px)**2 + (sy - py)**2 )**0.5 )
            energy.set_data(t[:frame]/86400, KE + PE)      # Recalculate limits based on current frame data
            ax2.relim()
            ax2.autoscale_view()  # Adjust the view to fit the new data

            return sat_path, planet_path, circle1, circle2, time_text, energy_text, energy,

        # Use len(s_x) for frames to animate the whole transfer orbit
        ani = animation.FuncAnimation(fig=fig, func=update, frames=len(s_x), interval=30, repeat=False)
        plt.show()

    # -------------------------------------------------------------------
    # SOI EXIT VELOCITY — ANALYTICAL VS NUMERICAL
    # -------------------------------------------------------------------

    def soi_exit_velocity(self, phi_hohmann, G, M, M_planet, R_E, R_planet, v_hohmann, v_planet_circ, hoh_t_transfer, planet_SOI):
        # i need to call max_energy_hohmann_traj first to get at the s_x, s_y, ... etc lists
        s_x, s_y, s_vx, s_vy, p_x, p_y, p_vx, p_vy = self.max_energy_hohmann_traj(phi_hohmann, G, M, M_planet, R_E, R_planet, v_hohmann, v_planet_circ, hoh_t_transfer, planet_SOI, plots=False)

        #position & velocity vector for satellite
        r_sat = np.column_stack((s_x, s_y))
        v_sat = np.column_stack((s_vx, s_vy))
        #position & velocity vector for Jupiter
        r_planet = np.column_stack((p_x, p_y))
        v_planet = np.column_stack((p_vx, p_vy))

        # distance between satellite & jupiter
        dist = [ np.linalg.norm(r_sat[i] - r_planet[i]) for i in range(len(r_sat)) ]

        #find index for the entry velocity info
        for i, pos in enumerate(dist):
            # when breaches SOI:
            if pos < planet_SOI:
                entry_index = i
                break
        # find index of exist velocity info
        for j, pos in enumerate(dist[entry_index: ]):
            # when exits SOI
            if pos > planet_SOI:
                exit_index = j + entry_index
                break

        # now I have the indices i can find the initial and final velocity vectors for the SOI
        v_sat_in, v_sat_out = v_sat[entry_index], v_sat[exit_index]
        v_planet_in, v_planet_out = v_planet[entry_index], v_planet[exit_index]

        # closest approach
        r_closest = min(dist)

        print('-------------\n')
        print(f'satellite entry velocity: {v_sat_in}\n',
              f'satellite exit velocity: {v_sat_out}\n',
              f'{self.planet} entry velocity: {v_planet_in}\n',
              f'{self.planet} exit velocity: {v_planet_out}\n',
              'closest appraoch: {:.4f} km'.format(r_closest/1e3))

        # asymptotic entry velocity
        v_asymp_entry = v_sat_in - v_planet_in #vector
        v_inf = np.linalg.norm(v_asymp_entry) #magnitude
        # eccentricity
        eccent = 1 + (v_inf**2 * r_closest/(G*M_planet))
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
        v_sat_primed = v_asymp_exit + v_planet_out
        v_sat_analytic_mag = np.linalg.norm(v_sat_primed)
        v_sat_out_num_mag = np.linalg.norm(v_sat_out)

        # numerical deflection angle
        Psi_numeric = np.arccos((np.dot(v_asymp_entry, v_asymp_exit) / (v_inf*v_inf_exit)))

        #using the analytical and numerical prediction for the exit velocity, I'll find the energy
        def total_energy_per_kg(v, r_sun, r_jup):
            return 0.5*v**2 - (G*M)/r_sun - (G*M_planet)/r_jup

        analytic_E = total_energy_per_kg(v_sat_analytic_mag, np.linalg.norm(r_sat[exit_index]), dist[exit_index])
        numeric_E = total_energy_per_kg(v_sat_out_num_mag, np.linalg.norm(r_sat[exit_index]), dist[exit_index])

        if np.sign(analytic_E) == 1:
            sign = 'positive'
            escape = 'can'
        else:
            sign = 'negative'
            escape = 'cannot'

        print('The analytic exit velocity from the SOI is: {:.4f} km/s\n'.format(v_sat_analytic_mag/1000),
              'The numerical exit velocity from the SOI according to ODE solver is: {:.4f} km/s\n'.format(v_sat_out_num_mag/1000),
              'The analytical deflection angle is: {:.4f} rad\n'.format(Psi),
              'The numeric deflection angle is: {:.4f} rad\n'.format(Psi_numeric),
              'The analytic SOI exit energy is: {:.2f} J/kg\n'.format(analytic_E),
              'The numeric SOI exit energy is: {:.2f} J/kg \n'.format(numeric_E),
              '\n',
              f'The analytic and numeric energy descriptions at the exit of {self.planet}`s SOI are both {sign}, therefore the satellite {escape} escape from this simplified solar system' )


# -----------------------------------------------------------------------
# MAIN — USER INTERFACE
# -----------------------------------------------------------------------

while True:
    try:
        planet = str(input('Please type the name of the planet you wish to perform a gravity assist on: Mars or Jupiter?: '))
        if planet == 'Mars' or planet == 'Jupiter':
            break
    except:
        print('No, Please enter either `Mars` or `Jupiter`')

if planet == 'Mars':
    M_planet, R_planet = M_M, R_M
elif planet == 'Jupiter':
    M_planet, R_planet = M_J, R_J

gravity_assist = GravityAssist(planet=planet)
# obtain planetary parameters
print('--------------\n',
      f'The numbers of the experiments you wish to conduct for {planet}:\n',
      '(1) Maxmum energy using a Hohmann-style trajectory\n',
      '(2) Maximum energy using a perturbed-style trajectory\n',
      f'(3) Comparison of analytic and numeric estimates of velocity and energy for the satellite exiting {planet}`s SOI\n',
      '--------------')

while True:
    try:
        number = int(input('Please type the number of the experiment you wish to conduct: '))
        if number == 1 or 2 or 3:
            break
    except:
        print('Please enter the number 1, 2 or 3')

t_planet_orbit, t_earth_orbit, hoh_t_transfer, v_earth_circ, v_planet_circ, t_synodic, planet_SOI, phi_hohmann, v_hohmann = gravity_assist.planetary_parameters(G, M, M_planet, R_planet, R_E)

if number == 1:
    while True:
        try:
            plots = str(input('Do you wish to see plots? Answer: yes or no (selecting `no` returns arrays of position and velocity. This is only needed for the SOI checker): '))
            if plots == 'yes' or 'no':
                break
        except:
            print('Please type `yes` or `no`')
    print('Thank you. Please wait for the code to run. Please ignore most of tantrums the ODE solver will throw.')
    max_hoh_energy = gravity_assist.max_energy_hohmann_traj(phi_hohmann, G, M, M_planet, R_E, R_planet, v_hohmann, v_planet_circ, hoh_t_transfer, planet_SOI, plots)
    print(v_hohmann)
elif number == 2:
    print('Thank you. Please wait for the code to run. Please ignore most of tantrums the ODE solver will throw.')
    max_energy = gravity_assist.max_energy_perturbed(G, M, M_planet, R_E, R_planet, v_hohmann, v_planet_circ, hoh_t_transfer, planet_SOI)
elif number == 3:
    print('Thank you. Please wait for the code to run. Please ignore most of tantrums the ODE solver will throw.')
    soi_exit = gravity_assist.soi_exit_velocity(phi_hohmann, G, M, M_planet, R_E, R_planet, v_hohmann, v_planet_circ, hoh_t_transfer, planet_SOI)
