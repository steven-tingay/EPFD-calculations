#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Aug 13 14:08:46 2025

@author: steven
"""

import numpy as np
from astropy import units as u
import csv
import matplotlib.pyplot as plt
import mwa_hyperbeam
from mwa_pb import mwapb, mwa_sweet_spots, primary_beam
import os
import math

plt.ioff()

# Function to slice up the sky
def sky_cells_m1583(niters, step_size=3 * u.deg, lat_range=(0 * u.deg, 90 * u.deg), test =1):

    """
    :description
    _______
        function that tesellates a sphere and defines random pointing
        directions within the cells of the tesselation, as described
        in Recommendation ITU-R M.1583

    :params
    _______
         niters:
             defines the number of iterations in random pointings
             within the cells of the tesselation
         step_size:
         lat_range:
         test:

    :returns
    ________
        tel_az:
            random pointings (az)
        tel_el:
            random pointings (el)
        grid_info:
            dictionary with the information of the cells (not random)
            keys:
                cell_lon: centre longitude of cells
                cell_lat: centre latitude of cells
                cell_lon_low:
                cell_lon_high:
                cell_lat_low:
                cell_lat_high:
                solid_angle:
    """

    def sample(niters, low_lon, high_lon, low_lat, high_lat):

        """
        :description
        ____________
            This function takes a cell and defines a random pointing
            direction within it.

        :params
        _______
            niters:
            low_lon:
            high_lon:
            low_lat:
            high_lat:
        :returns
        ________
        """

        z_low, z_high = np.cos(np.radians(90 - low_lat)), np.cos(np.radians(90 - high_lat))
        az =np.random.uniform(low_lon, high_lon, size=niters)
        el = 90 - np.degrees(np.arccos(np.random.uniform(z_low, z_high, size=niters)))

        return az, el

    cell_edges, cell_mids, solid_angles, tel_az, tel_el = [], [], [], [], []
    lat_range = (lat_range[0].to_value(u.deg), lat_range[1].to_value(u.deg))
    ncells_lat = int((lat_range[1] - lat_range[0]) / step_size.to_value(u.deg) + 0.5)
    edge_lats = np.linspace(lat_range[0], lat_range[1], ncells_lat + 1, endpoint=True)
    mid_lats = 0.5 * (edge_lats[1:] + edge_lats[:-1])

    for low_lat, mid_lat, high_lat in zip(edge_lats[:-1], mid_lats, edge_lats[1:]):
        ncells_lon = int(360 * np.cos(np.radians(mid_lat)) / step_size.to_value(u.deg) + 0.5)
        edge_lons = np.linspace(0, 360, ncells_lon + 1, endpoint=True)
        mid_lons = 0.5 * (edge_lons[1:] + edge_lons[:-1])
        solid_angle = (edge_lons[1] - edge_lons[0]) * np.degrees(np.sin(np.radians(high_lat)) - np.sin(np.radians(low_lat)))

        for low_lon, mid_lon, high_lon in zip(edge_lons[:-1], mid_lons, edge_lons[1:]):
            cell_edges.append((low_lon, high_lon, low_lat, high_lat))
            cell_mids.append((mid_lon, mid_lat))
            solid_angles.append(solid_angle)
            cell_tel_az, cell_tel_el = sample(niters, low_lon, high_lon, low_lat, high_lat)
            tel_az.append(cell_tel_az)
            tel_el.append(cell_tel_el)

    tel_az = np.array(tel_az).T  # TODO, return u.deg
    tel_el = np.array(tel_el).T
    grid_info = np.column_stack([cell_mids, cell_edges, solid_angles])
    grid_info.dtype = np.dtype([  # TODO, return a QTable
        ('cell_lon', float), ('cell_lat', float),
        ('cell_lon_low', float), ('cell_lon_high', float),
        ('cell_lat_low', float), ('cell_lat_high', float),
        ('solid_angle', float),
        ])

    if test:
        # tel_az1, tel_el1, grid_info1 = sky_cells_m1583(
        #                                             niters,
        #                                             step_size=3 * u.deg,
        #                                             lat_range=(0 * u.deg, 90 * u.deg),
        #                                             test =0)
        npix = len(tel_az[0])
        fig = plt.figure(figsize=[12,10])
        plt.plot(tel_az[0], tel_el[0], 'bx')
        plt.plot(tel_az[1], tel_el[1], 'rx')
        plt.grid()
        plt.xlabel('az')
        plt.ylabel('el')
        plt.show()

        fig = plt.figure()
        plt.hist(tel_el.flatten(), bins=90, range=(0, 90))
        plt.xlabel('el')
        plt.show()

    return tel_az, tel_el, grid_info


grid_info=sky_cells_m1583(2)[2]

Theta=np.array([])
R_inner=np.array([])
R_outer=np.array([])
for cell in grid_info:
    theta = np.linspace(np.radians(cell[0][2]),np.radians(cell[0][3]) , 10)
    Theta=np.append(Theta,theta)
    R_inner = np.append(R_inner,np.radians(90-cell[0][5])*np.ones_like(theta))
    R_outer = np.append(R_outer,np.radians(90-cell[0][4])*np.ones_like(theta))

fig = plt.figure() 
ax = fig.add_subplot(111, projection='polar')
ax.grid(False)
ax.set_yticklabels([])
ax.plot(Theta,R_inner,'b',linewidth=0.1)
ax.plot(Theta,R_outer,'b',linewidth=0.1)
for i in range(0,len(Theta),10):
    ax.plot([Theta[i],Theta[i]],(R_inner[i],R_outer[i]),'b',linewidth=0.1)
    ax.plot([Theta[i+9],Theta[i+9]],(R_inner[i],R_outer[i]),'b',linewidth=0.1)
fig.savefig("grid-template.jpg")
plt.close()


"""
Description of Dylan's EDA2 data

This dataset is a .csv (space separated) file listing all Starlink satellite detections in Grigg et al. 2025 (https://www.aanda.org/articles/aa/full_html/2025/07/aa54787-25/aa54787-25.html) using the Engineering Development Array 2.

Each column is as follows:

0 - datetime as a timestamp. Use str(datetime.utcfromtimestamp(dt_float)) to read it into a string
1 - image index - image number in the dataset
2 - central frequency (Hz) of the coarse channel
3 - norad id
4 - fine channel frequency index. 0-30 are the fine channels and 31 is from the stacked image. the 
5 - polarisation index. 0 - XX, 1 - YY
6 - flux density (Jy/beam). if frequency index (col 4) is 0-30 then it's the pixel value, if frequency index is 31 then it's the fitted flux density
7 - tle range (km)
8 - right ascension from the fit (deg)
9 - declination from the fit (deg)
10 - right ascension from the tle predicted position (deg)
11 - declination from the tle predicted position (deg)
12 - azimuth from the fit (deg)
13 - elevation from the fit (deg)
14 - x pixel location of the peak of the fit
15 - y pixel location of the peak of the fit
16 - x pixel location of the tle predicted position
17 - y pixel location of the tle predicted position
18 - euclidean distance (in pixels) between the fitted and tle predicted locations
19 - uncertainty in the x pixel location of the peak of the fit (in pixels) - calculated by doing the sqrt of the diagonal of the covariance of the fit
20 - uncertainty in the y pixel location of the peak of the fit (in pixels) - calculated by doing the sqrt of the diagonal of the covariance of the fit

Please note as mentioned above that a fine channel frequency index of 31 is the frequency stacked image (0.90 MHz bandwidth), and that the rest are from fine channel images (28.9 kHz bandwidth).

Some columns like 12 and 13 don't really apply to the fine channels as a fit is only attempted in the stacked image, so the value is just copied from the stacked image at the same timestep.

For more information, please refer to the paper (link will be provided when published), or feel free to drop me an email at dylan.grigg@icrar.org
"""


# Set up MWA beam calculation for just a single dual-pol antenna
delays=np.zeros(16,dtype=int)
amps=np.zeros(16,dtype=int)
amps[0]=1

# Channel to access from Dylan's data (31 = full band measurement)
chan=31

# Polarisation to choose (0 = XX)
pol=[0]

# Low frequency (Hz)
flow=149e6

# High frequency (Hz)
fhigh=153e6

# Lower bound for time
tlow=1.72e9

# Upper bound for time
thigh=1.722e9

# Single antenna gain - approximate from https://www.haystack.mit.edu/wp-content/uploads/2020/07/memo_EDGES_037.pdf
a_gain=8 # dBi

# Number of antennas (256 for EDA2)
N_ant=256 # Number of antennas in array

# Set up some arrays
freq=np.array([])
time=np.array([])
az=np.array([])
el=np.array([])
flux=np.array([])

# Populate arrays with Dylan's data
with open('/Users/steven/Downloads/identifications_test_v5_starlink_3_min_final_export.csv', 'r') as file:
        reader = csv.reader(file)
        for row in reader:
            row_list=row[0].split()
            if float(row_list[4])==chan and float(row_list[5]) in pol and float(row_list[2])>flow and float(row_list[2])<fhigh and float(row_list[0])>tlow and float(row_list[0])<thigh:
                freq=np.append(freq,float(row_list[2]))
                time=np.append(time,float(row_list[0]))
                az=np.append(az,float(row_list[12]))
                el=np.append(el,float(row_list[13]))
                flux=np.append(flux,float(row_list[6]))

# Convert az/el to radians and get elevation definition right for MWA beam model
az=np.pi*np.array(az)/180
el=np.pi*(90-np.array(el))/180

# Just plot the data
plt.figure()
plt.scatter(time,flux)
plt.xlabel("Time (s)")
plt.ylabel("Flux density (Jy)")

# Number of time bins to calculate EPFD over
step=2000

# Number of bins per step
Nstep=1

# Number of samples in which EPFD is calculated
Nsamp=40

# Set up more arrays
mean_epfd=np.array([])
mean_t=np.array([])
mean_cell_total_epfd=np.array([])

# Loop over the EPFD samples
for l in range(0,Nsamp):
    start_t=round(time[0]+l*step*Nstep/2)
    stop_t=round(time[0]+l*step*Nstep/2+step*Nstep)
    mean_t=np.append(mean_t,start_t+step*Nstep/2)
    cell_epfd=np.zeros(len(grid_info))
    
    # Loop over time bounds specified
    for t in range(start_t,stop_t,step):
        
        N=0
        az_t=np.array([])
        el_t=np.array([])
        flux_t=np.array([])
        freq_t=np.array([])
        outf="grid-"+str(t)+".jpg"
        
        ind=np.where((time>=t) & (time<t+step))[0]
        
        for i in ind:
            az_t=np.append(az_t,az[i])
            el_t=np.append(el_t,el[i])
            flux_t=np.append(flux_t,flux[i])
            freq_t=np.append(freq_t,freq[i])
            N=N+1
            
        # Set up sky grid plot
        fig = plt.figure() 
        ax = fig.add_subplot(111, projection='polar')
        ax.grid(False)
        ax.set_yticklabels([])
        
        # If there are measurements at this time step
        if len(az_t)>0:
            
            ax.plot(Theta,R_inner,'b',linewidth=0.1)
            ax.plot(Theta,R_outer,'b',linewidth=0.1)
            
            # Find out where in the grid the measurements lie and add them to cells
            for i in range(0,len(Theta),10):
                # Plot the grid
                ax.plot([Theta[i],Theta[i]],(R_inner[i],R_outer[i]),'b',linewidth=0.1)
                ax.plot([Theta[i+9],Theta[i+9]],(R_inner[i],R_outer[i]),'b',linewidth=0.1)
                for j in range(0,len(az_t)):
                    if az_t[j]>Theta[i] and az_t[j]<Theta[i+9] and el_t[j]>R_inner[i] and el_t[j]<R_outer[i]:
                        print(t,"Add to cell\n")
                        # Calculate the MWA antenna response for cell az/el
                        tbeam = primary_beam.MWA_Tile_advanced(za=math.pi/2-el_t[j],az=az_t[j],freq=150e6,delays=delays,power=True,jones=False)
                        # Increment the EPFD at this time for this cell (W/m^2/Hz)
                        cell_epfd[int(i/10)]+=flux_t[j]*1e-26*tbeam[0]*10**(a_gain/10)*N_ant
            # Plot the measurements
            ax.scatter(az_t,el_t,s=5)
            fig.savefig(outf)
            plt.close()
            os.system("magick "+outf+" -pointsize 36 label:'"+str(t)+"' -gravity Center -append "+outf)
        
        # Otherwise, create a blank sky grid for this time step
        else:
            os.system("cp grid-template.jpg "+outf)
            
    # Average EPFD values in cells over time        
    mean_cell_epfd=cell_epfd/(Nstep*step)
    
    # Add to array of EPFD values (dB)
    mean_cell_total_epfd=np.append(mean_cell_total_epfd,10*np.log10(mean_cell_epfd))

# Contorsions to create CFD - yuk
np.nan_to_num(mean_cell_total_epfd,neginf=np.nanmin(mean_cell_total_epfd))
#non_nan_mask = ~np.isinf(mean_cell_total_epfd)
sorted_data = np.sort(mean_cell_total_epfd)
#sorted_data[sorted_data==False]=np.min(sorted_data)
y_values = np.arange(1, len(sorted_data) + 1) / len(sorted_data)

# Plot the CFD
plt.figure()
plt.plot(sorted_data, y_values, drawstyle='steps-post')
plt.plot([-259,-259],[0.987,1])
plt.title("Empirical CDF")
plt.xlabel("Value (dB($W/m^2/Hz$))")
plt.ylabel("Cumulative Probability")
plt.grid(True)
plt.savefig("epfd-cdf.pdf")
plt.close()

# Create animated gif of sky grid and tidy up
os.system("magick grid* grid.gif")
os.system("rm -rf grid-*06.jpg")
os.system("rm -rf grid-*16.jpg")
os.system("rm -rf grid-*26.jpg")
os.system("rm -rf grid-*36.jpg")
os.system("rm -rf grid-*46.jpg")
os.system("rm -rf grid-*56.jpg")
os.system("rm -rf grid-*66.jpg")
os.system("rm -rf grid-*76.jpg")
os.system("rm -rf grid-*86.jpg")
os.system("rm -rf grid-*96.jpg")

