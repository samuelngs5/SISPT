

from scipy import optimize
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp2d
import scipy
from scipy.integrate import quad
import warnings
from scipy.special import erf, factorial, logsumexp, gamma


from utils import pixel_grid, Eifunc, spotplot
from illumination import shifts, patx, paty
from config import param, phaseIDs,  nb_step

# MLE Estimation



def L_flat(x, image, xv, yv, N, sigma, b, delta_t):

    
    x = [x[0], x[1], sigma, N, b]

    lamb = Eifunc(x, xv, yv, a=108)

    return np.sum(lamb - image*np.log(lamb))


def L_struc(x, image, xv, yv, N, sigma, b, delta_t,pat, amplitude, offset, period, ID):

    
    par_x = x[0]
    par_y = x[1]

    

    

    _N = N*pat([par_x, par_y],amplitude, offset,period, ID)
    _b = b*pat([par_x, par_y], amplitude, offset, period, ID)


    x = [par_x, par_y, sigma, _N, _b]
    lamb = Eifunc(x, xv, yv, a=108)
    
    
    Ltot = np.sum(lamb - image*np.log(lamb))
        
        

    return Ltot
    


def flat_fit(images, xv, yv, N, sigma, b, delta_t):

    positions_mle = np.zeros((nb_step, 2))
    x0 = [0, 0]
    for t in range(nb_step):
        im = images[t]

        est_mle = optimize.minimize(
            L_flat, x0, args=(im, xv, yv, N, sigma, b, delta_t), method='Nelder-Mead')
        x0 = est_mle.x # on updtate la valeur de depart de x pour l'etape de maximisations de likeli 
        positions_mle[t] = est_mle.x

    return positions_mle


def struct_fit(images, xv, yv, N, sigma, b, delta_t,pat, amplitude, offset,period):

    positions_mle = np.zeros((nb_step, 2))
    x0 = [0, 0]
    for t in range(nb_step):
        im = images[t]
        ID = t%(len(phaseIDs))

        est_mle = optimize.minimize(
            L_struc, x0, args=(im, xv, yv, N, sigma, b, delta_t,pat, amplitude, offset,period, ID), method='Nelder-Mead')
        x0 = est_mle.x
        positions_mle[t] = est_mle.x

    return positions_mle


# MLE coeff D

def logL_D(D, delta_t, locvars, x):
    D = abs(D)*1e6

    N = nb_step
    w = 2*D*delta_t

    mu = np.zeros(N-1)
    eta = np.zeros(N-1)
    alpha = np.zeros(N-1)

    e = locvars
    mu[0] = x[0]
    eta[0] = e[0] + w
    alpha[0] = eta[0] + e[1]

    for i in range(1, N-1):
        mu[i] = (mu[i-1]*e[i] + eta[i-1]*x[i])/alpha[i-1]
        eta[i] = eta[i-1]*e[i]/alpha[i-1] + w
        alpha[i] = eta[i] + e[i+1]

    logL = -0.5*((N-1)*np.log(2*np.pi) + np.sum(np.log(alpha)) +
                 np.sum((x[1:] - mu)**2/alpha))

    return -logL


def MLEfit_D(delta_t, locvars, x, D_initial):
    est = scipy.optimize.minimize(logL_D, x0=D_initial, args=(
        delta_t, locvars, x), method='Nelder-Mead').x
    return abs(est)
