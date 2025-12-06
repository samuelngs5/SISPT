from scipy import optimize
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp2d
import scipy
from scipy.integrate import quad
import warnings
from scipy.special import erf, factorial, logsumexp, gamma
from opensimplex import OpenSimplex
from scipy.ndimage import gaussian_filter


from utils import spotplot
from scipy.special import erf

from config import phaseIDs, shifts, amplitude, offset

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

    
    E = 1/4*x[3]*(erf((X+0.5*a-x[0])/(np.sqrt(2)*x[2]))-erf((X-0.5*a-x[0])/(np.sqrt(2)*x[2])))*(
        erf((Y+0.5*a-x[1])/(np.sqrt(2)*x[2]))-erf((Y-0.5*a-x[1])/(np.sqrt(2)*x[2]))) + np.abs(x[4])
    
    return E
    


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


# Sinusoidal pattern function with par = [amplitude, period, constant offset]

def sinfunc(par, x, shift):
    return par[0] * np.sin(2 * np.pi / par[1] * x - shift) + par[2]



# Standard pattern parameters used, with contrast = 0.9 and period = 230 nm : offset = 0.5, amplitude = 0.45

 
# Define pattern functions for the two orientations


def patx(x,amplitude, offset, period, shift):
    return sinfunc([amplitude, period, offset], x[0], shift)


def paty(x, amplitude, offset, period, shift):
    return sinfunc([amplitude, period, offset], x[1], shift)



def pat_standard(x, amplitude, offset, period, ID):
    if ID<3:
        return patx(x,amplitude, offset,period, shifts[ID])
    else:
        
        return paty(x,amplitude, offset,period, shifts[ID])


def patxy(x,amplitude, offset,period, ID):
    return sinfunc([amplitude, period, offset], x[0], shifts[ID]) + sinfunc([amplitude, period, offset], x[1], shifts[ID])

def patxy2(x,amplitude, offset,period, ID):
    period*=0.5
    return sinfunc([amplitude, period, offset], x[0], shifts[ID]) + sinfunc([amplitude, period, offset], x[1], shifts[ID])



# Initialisation globale du générateur
noise_gen = OpenSimplex(seed=42)


'''

def pat_perlin(x, amplitude, offset, period, shift):
    """
    Motif Perlin-like avec shift spatial contrôlé (version compatible numba)
    """
    scale = 1.0 / period
    x0 = float(x[0] - shift)
    x1 = float(x[1] - shift)
    val = noise_gen.noise2(x0 * scale, x1 * scale)
    return offset + amplitude * val
'''
def pat_perlin(XY, amplitude, offset, period, ID):
    """
    XY : soit [x, y] scalaires, soit [X, Y] tableaux 2D
    ID : utilisé pour shift
    """
    scale = 1.0 / period
    shift = shifts[ID]*period

    x = XY[0]
    y = XY[1]

    
    x0 = float(np.ravel(x)[0])
    y0 = float(np.ravel(y)[0])
    try:
        val = noise_gen.noise2((x0 - shift) * scale, (y0 - shift) * scale)
    except AttributeError:
        val = noise_gen.noise2d((x0 - shift) * scale, (y0 - shift) * scale)

    return offset + amplitude * val

def pat_perlin2(XY, amplitude, offset, period, ID):
    """
    XY : soit [x, y] scalaires, soit [X, Y] tableaux 2D
    ID : utilisé pour shift
    """
    scale = 2.0 / period
    shift = shifts[ID]*period

    x = XY[0]
    y = XY[1]

    
    x0 = float(np.ravel(x)[0])
    y0 = float(np.ravel(y)[0])

    try:
        val = noise_gen.noise2((x0 - shift) * scale, (y0 - shift) * scale)
    except AttributeError:
        val = noise_gen.noise2d((x0 - shift) * scale, (y0 - shift) * scale)

    return offset + amplitude * val
  
def generate_gaussian_random_field(H, W, sigma=10, seed=0, gain=1.0):
    np.random.seed(seed)
    noise = np.random.randn(H, W)
    field = gaussian_filter(noise, sigma=sigma)

    # Appliquer un gain manuel pour augmenter le contraste
    field *= gain
    return field


field = generate_gaussian_random_field(H=100, W=100, sigma=10, gain=100.0)

def pat_grf(x, amplitude, offset, period, ID):
    """
    Motif basé sur un champ gaussien lissé.
    Entrée : x = [x_coord, y_coord], scalaires
    """


    scale = 1 / period
    shift = shifts[ID]*period

    # Appliquer le shift et normaliser
    i = int((x[1] - shift) * scale)
    j = int((x[0] - shift) * scale)

    # Clamping pour éviter les débordements
    i = np.clip(i, 0, field.shape[0] - 1)
    j = np.clip(j, 0, field.shape[1] - 1)

    val = field[i, j]

    # Normalisation du champ dans [-1, 1]
    val = (val - np.min(field)) / (np.max(field) - np.min(field))  # [0, 1]
    val = 2 * val - 1  # [-1, 1]

    return offset + amplitude * val



def pat_all(x, amplitude, offset, period, ID):

    if ID%2 ==0:
        return pat_perlin(x, amplitude, offset, period, ID)
    else:
        return patxy(x, amplitude, offset, period, ID)
    
    

# c'est ici qu'on choisit le motif pour la simulation
pat = patxy


'''
def affichage_SI(period_EM):
    #affichage 

    # Plot all phases in chosen order
    xvec, yvec = [np.linspace(-5*period_EM, 5*period_EM, 100) for _ in range(2)]
    [Xpat, Ypat] = np.meshgrid(xvec, yvec)

    plt.figure(figsize=(12, 6))
    for im, ID in enumerate(phaseIDs):
        plt.subplot(2, 3, im+1)
        
        _ = pat([Xpat, Ypat],amplitude, offset,period_EM, ID)
        spotplot(_, Ypat, Xpat)
        plt.title(f'E{im+1}: periodic, ID {ID}')
        

        plt.xlabel('x (nm)')
        plt.ylabel('y (nm)')
        plt.colorbar()

    plt.tight_layout()
'''



def affichage_SI(period_EM):
    # Vecteurs x et y
    xvec, yvec = [np.linspace(-1.5*period_EM, 1.5*period_EM, 100) for _ in range(2)]
    Xpat, Ypat = np.meshgrid(xvec, yvec)

    plt.figure(figsize=(12, 6))

    for im, ID in enumerate(phaseIDs):
        plt.subplot(2, 3, im + 1)

        # On crée une image vide
        img = np.zeros_like(Xpat)

        # On remplit en appelant pat(x, y, ...)
        for i in range(Xpat.shape[0]):
            for j in range(Xpat.shape[1]):
                x = Xpat[i, j]
                y = Ypat[i, j]
                img[i, j] = pat([x, y], amplitude, offset, period_EM, ID)

        spotplot(img, Ypat, Xpat)
        plt.title(f'E{im+1}: periodic, ID {ID}')

    plt.xlabel('x (nm)')
    plt.ylabel('y (nm)')
    plt.colorbar()
    plt.tight_layout()


