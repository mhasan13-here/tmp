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
    
    r = np.linalg.norm(v , axis = 0) # norm in the tuple direction
    L = v[0]*np.exp(-r)
    
    # x, y = v[0], v[1]
    # L = (1 - x / 2. + x ** 5 + y ** 3) * np.exp(-x ** 2 - y ** 2)
    
    # vo = np.array([1.5,1.5]).reshape(2,1)
    # r = np.linalg.norm(v - vo , axis = 0) # norm in the tuple direction
    # L = np.heaviside((np.abs(r)-1), 1) + np.heaviside((np.abs(r)-2), 1) + np.heaviside((np.abs(r)-3), 1)
    # L = L + 3 # offset
    # L = 1 + L*0
    
    return L

def grad_loss_function(v):
    vo = np.array([2,2]).reshape(2,1)
    r = np.linalg.norm(v - vo, axis = 0) # norm in the tuple direction
    g = np.exp(-np.abs(r)/1) * (0.8*(2*np.pi/r)*np.sin(2*np.pi*r) + (1/r)*0.8*np.cos(2*np.pi*r))
    
    return g*(v - vo)


def wm_dynamics(w, tau, dt, wo, wm, Lo, Lm):
    # move wm towards minizing area
    w_t = ( -(wm - wo)*(Lm - Lo) )* (dt/tau) + w 
    return w_t
    
def wo_dynamics(w, tau, dt, wm, r):
    # move wo towards r+wm 
    w_t = ( (tau/dt)*(r+wm - wo) ) * (dt/tau) + w
    
    return w_t
    
def set_wm_wo(wo, wm, Lo, Lm):
    # return as order (wo, wm) <- (Lo > Lm)
    R = np.linalg.norm(wm-wo, axis=0)
    if Lm > Lo:
        return wm, wo, Lm, Lo, R # swtich roles
    else:
        return wo, wm, Lo, Lm, R # stay same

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
wm = np.array([5,1]).reshape(2,1)
p_wo = fig.gca().plot(wo[0], wo[1], 'g.', markersize=10)[0]
p_wm = fig.gca().plot(wm[0], wm[1], 'b.', markersize=10)[0]




# set dynamics parameters
dt = 1e-6
tau_wo = 1*1e-4 # wo is faster
tau_wm = 2*1e-4 # wm is slower

for i in range(2000):
    # set wm as the smaller loss
    Lo, Lm = loss_function(wo), loss_function(wm)
    wo, wm, Lo, Lm, R = set_wm_wo(wo, wm, Lo, Lm)
    
    # move to next value
    u = np.random.uniform(-1,1, wo.shape)  #generate random direction
    u = u / np.linalg.norm(u, axis=0) # unity vector
    wo = wo_dynamics(wo, tau_wo, dt, wm , 0.99*R*u)
    
    # plot
    p_wo.set_data([wo[0]], [wo[1]])
    p_wm.set_data([wm[0]], [wm[1]])
    
    

    fig.canvas.draw()
    fig.canvas.flush_events()
    # fig.show()
    
    # plt.pause(1e-2)



