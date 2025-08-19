#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Aug  4 20:22:07 2025

@author: croc

coordinate vector 2d tuple = (x,y) in shape(2,1) 
"""

# y = 2 - 0.5*np.cos(2*np.pi*(x-3))*np.exp(-np.abs(x-3)/1)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

plt.close('all')

def loss_function(v):
    # vo = np.array([2,2]).reshape(2,1)
    # r = np.linalg.norm(v - vo , axis = 0) # norm in the tuple direction
    # L = -0.8*np.cos(2*np.pi*r) * np.exp(-np.abs(r)/1)
    # L = L + 2
    
    # r = np.linalg.norm(v , axis = 0) # norm in the tuple direction
    # L = v[0]*np.exp(-r)
    
    # x, y = v[0], v[1]
    # L = (1 - x / 2. + x ** 5 + y ** 3) * np.exp(-x ** 2 - y ** 2)
    
    vo = np.array([1.5,1.5]).reshape(2,1)
    r = np.linalg.norm(v - vo , axis = 0) # norm in the tuple direction
    L = np.heaviside((np.abs(r)-1), 1) + np.heaviside((np.abs(r)-2), 1) + np.heaviside((np.abs(r)-3), 1)
    L = L + 3 # offset
    L = 1 + L*0
    
    return L
    
def g_dynamics(tau, dt, g, v):   
    a = np.cos(0.2)
    B = np.sqrt(1-a**2) * np.linalg.norm(g,axis=0)/np.linalg.norm(v,axis=0)
    A = (1-a)
    g_t = ( (tau/dt)*(-A*g - B*v) ) * (dt/tau) + g
    
    return g_t

def v_dynamics(tau, dt, g, v):   
    a = np.cos(0.2)
    A = np.sqrt(1-a**2) * np.linalg.norm(v,axis=0)/np.linalg.norm(g,axis=0)
    B = (1-a)
    v_t = ( (tau/dt)*(A*g - B*v) ) * (dt/tau) + v
    
    return v_t
    
def set_wm_wo(g, wo, wm, Lo, Lm):
    # return as order (wo, wm) <- (Lo > Lm)
    if Lm > Lo:
        return -g, wm, wo, Lm, Lo # swtich roles
    else:
        return g, wo, wm, Lo, Lm # stay same

X = np.linspace(-5,5,500)
Y = np.linspace(-5,5,500)
X, Y = np.meshgrid(X, Y)
V = np.array([ np.ravel(X), np.ravel(Y) ])
L = loss_function(V)
L = L.reshape(X.shape[1], Y.shape[0])

# Loss function plot

# Plot the surface
fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
ax.plot_surface(X, Y, L, cmap=cm.coolwarm)

fig, ax = plt.subplots()
c = ax.pcolormesh(X, Y, L, cmap=cm.coolwarm)
# set the limits of the plot to the limits of the data
fig.colorbar(c, ax=ax)


# set initial points
wo = np.array([-3,-1]).reshape(2,1)
wm = np.array([-3,1]).reshape(2,1)
p_wo = fig.gca().plot(wo[0], wo[1], 'g.', markersize=10)[0]
p_wm = fig.gca().plot(wm[0], wm[1], 'b.', markersize=10)[0]
v = np.array([3,0]).reshape(2,1)
v = v / np.linalg.norm(v, axis=0) # unit vector
v = 1*np.linalg.norm(wm-wo, axis=0) * v # velocity smaller/bigger than gravitational pull?

v_list = []
i_list = []
g_list = []
# l_list = []
fig_f = plt.figure()
v_graph = fig_f.gca().plot(i_list,v_list)[0]
g_graph = fig_f.gca().plot(i_list,g_list)[0]
# l_graph = fig_f.gca().plot(i_list,l_list)[0]


# set dynamics parameters
dt = 1e-6
tau_g = 1*1e-4
tau_v = tau_g
g = wm - wo

for i in range(2000):
    # set wm as the smaller loss
    Lo, Lm = loss_function(wo), loss_function(wm)
    g, wo, wm, Lo, Lm = set_wm_wo(g, wo, wm, Lo, Lm)
    
    # move to next value
    # g_t = g_dynamics(tau_g, dt, g, v) # if g variable was used in stead of g_t
    # v_t = v_dynamics(tau_v, dt, g, v) # then v_dynmacis would have used the updated g
    # wo = wm - g_t
    # g = g_t
    # v = v_t
    
    g, v = g_dynamics(tau_g, dt, g, v), v_dynamics(tau_v, dt, g, v)
    wo = wm - g
    
    # plot
    p_wo.set_data([wo[0]], [wo[1]])
    p_wm.set_data([wm[0]], [wm[1]])
    
    v_list.append(np.linalg.norm(v,axis=0))
    i_list.append(i)
    v_graph.set_xdata(i_list)
    v_graph.set_ydata(v_list)
    fig_f.gca().set_xlim(i_list[0], i_list[-1])
    fig_f.gca().set_ylim(0,2)
    
    g_list.append(np.linalg.norm(wm-wo, axis=0))
    g_graph.set_xdata(i_list)
    g_graph.set_ydata(g_list)
    
    # l_list.append(l)
    # l_graph.set_xdata(i_list)
    # l_graph.set_ydata(l_list)

    

    fig.canvas.draw()
    fig.canvas.flush_events()
    fig_f.canvas.draw()
    fig_f.canvas.flush_events()
    # fig.show()
    
    # plt.pause(1e-2)



