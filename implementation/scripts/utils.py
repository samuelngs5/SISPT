
from scipy import optimize
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp2d
import scipy
from scipy.integrate import quad
import warnings
from scipy.special import erf, factorial, logsumexp, gamma
# Pixel grid function
def pixel_grid(par, npix, psize):
    """Center coordinates of pixel grid

    par : tuple (x,y) center of the grid
    npix : nombre de pixels
    psize: taille des pixels
    """
    xc, yc = round(par[0] / psize) * psize, round(par[1] / psize) * psize
    ll, ul = np.floor(npix / 2) * psize, np.floor(npix / 2 + 0.5) * psize
    # positions of the pixels for the x axis
    xv = np.arange(xc - ll, xc + ul, step=psize, dtype=int)
    # positions of the pixels for the y axis
    yv = np.arange(yc - ll, yc + ul, step=psize, dtype=int)
    return xv, yv  # pixel index vectors




# Function for plotting spots


def spotplot(data, X, Y, vmin=None, vmax=None, cmap='viridis'):
    if vmin == None:
        plt.imshow(data, extent=[np.min(Y)-0.5, np.max(Y) +
                   0.5, np.max(X)+0.5, np.min(X)-0.5], cmap=cmap)
    else:
        plt.imshow(data, extent=[np.min(
            Y)-0.5, np.max(Y)+0.5, np.max(X)+0.5, np.min(X)-0.5], vmin=vmin, vmax=vmax, cmap=cmap)
    plt.gca().invert_yaxis()



# PSF function


def Eifunc(x, xv, yv, a=108):
    """Expected counts of a pixelated Gaussian with source count N and
    background count per pixel b.
    Cette distribution est Gaussienne, pour avoir le nb moyen sur un pixel, 
    il faut intégrer la Gaussienne sur un pixel(d'où l'apparition du erf)

    x      = [x_0,y_0,sigma,N,b] OR [x_0,y_0,sigma_x,sigma_y,N,b]
    xv, yv : pixel index vectors
    X, Y   = pixel index vectors, 1D vectors/lists, e.g. using pixel_grid
    return = 2D matrix of expected pixel counts
    """
    X, Y = np.meshgrid(xv, yv)

    if len(x) == 5:  # 1st form of x (with only sig_x=sig_y=sigma)
        E = 1/4*x[3]*(erf((X+0.5*a-x[0])/(np.sqrt(2)*x[2]))-erf((X-0.5*a-x[0])/(np.sqrt(2)*x[2])))*(
            erf((Y+0.5*a-x[1])/(np.sqrt(2)*x[2]))-erf((Y-0.5*a-x[1])/(np.sqrt(2)*x[2]))) + np.abs(x[4])
        return E
    elif len(x) == 6:  # 2nd form of x (sig_x != sig_y)
        E = 1/4*x[4]*(erf((X+0.5*a-x[0])/(np.sqrt(2)*x[2]))-erf((X-0.5*a-x[0])/(np.sqrt(2)*x[2])))*(
            erf((Y+0.5*a-x[1])/(np.sqrt(2)*x[3]))-erf((Y-0.5*a-x[1])/(np.sqrt(2)*x[3]))) + np.abs(x[5])
        return E

