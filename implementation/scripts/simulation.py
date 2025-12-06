# Function that simulates Brownian motion with specific D and starting position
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
from config import shifts, DELTA

delta = DELTA
def brownian_motion(pos0, D, dt, t_total):
    """ Function simulating Brownian motion in 1D/2D/3D. 
    Function returns array of visited positions.

    --- Inputs ---
    pos0:    Starting position, list of size (1 x n) where n is dimensionality
    D:       Diffusion coefficient, units of um^2/s
    dt:      Time step size
    t_total: Total duration of motion

    --- Outputs ---
    pos:     Array of positions visited at given time stamps
    tvec:    Array of time stamps where position is visited
    """

    sigma = np.sqrt(2 * D * dt)  # Width of displacement distribution en micromerte
    _pos = np.array(pos0, ndmin=2)  # Create position array
    tvec = np.arange(0, t_total, dt)  # Time steps evaluated
    dxy = 1e3 * np.random.normal(
        0, sigma, (len(tvec) - 1, len(pos0)))  # Displacements en nm
    xy = np.cumsum(dxy, axis=0) + _pos  # Positions
    pos = np.append(_pos, xy, axis=0)

    return pos, tvec


def dynamic_image_flat(pos, tvec, N_flat, npix, psize,
                       b, sigma,  center=None):
    """Function simulating images obtained during Brownian motion with flat illumination

    --- Inputs --- 
    pos:    Array of positions visited, e.g. from brownian_motion 
    tvec:   Array of time stamps, e.g. from brownian_motion
    N_flat: Emission rate from flat illumination, units photons/s
    center: Central coordinates of image (default None, centered on mean pos)
    psize:  Size of pixel in nm (default 108 nm)

    --- Outputs ---
    im:     Sum of generated images
    X, Y:   Pixel coordinate vectors
    """
    images = []
    dt = tvec[1]-tvec[0]

    # Create pixel grid around trajectory mean position (unless specified)
    if center == None:
        center = np.mean(pos, 0)
    X, Y = pixel_grid(center, npix, psize)

    # Generate images
    for p in pos:
        _N = N_flat  # Intensity at current position
        _ = np.random.poisson(
            Eifunc([p[0], p[1], sigma, _N, b], X, Y, psize))
        ''' 
        E = Eifunc([p[0], p[1], sigma, _N, b], X, Y, psize)

        print('E')
        print(E-b)
        print('max E')
        print(np.max(E))
        print('b')
        print(b)
        break
        input('voila')
        '''
        images.append(_)

    # Sum images to create one image : On somme chaque image des toutes les positions
    im_sum = np.sum(np.array(images), axis=0)

    return images, X, Y


# Function that simulates image generated during Brownian motion

def dynamic_image_SI(pos, tvec, pat,amplitude, offset, N,period, phaseIDs, imsize,  psize,
                                      b, sigma, center=None):
    """Function simulating images obtained during Brownian motion with structured illumination.

    --- Inputs --- 
    pos:    Array of positions visited, e.g. from brownian_motion 
    tvec:   Array of time stamps, e.g. from brownian_motion
    N_flat: Emission rate from flat illumination, units photons/s
    center: Central coordinates of image (default None, centered on mean pos)
    psize:  Size of pixel in nm (default 108 nm)

    --- Outputs ---
    im:     Sum of generated images
    X, Y:   Pixel coordinate vectors
    """
    liste_ID = []
    images = []
    dt = tvec[1]-tvec[0]

    # Create pixel grid around trajectory mean position (unless specified)
    if center == None:
        center = np.mean(pos, 0)
    X, Y = pixel_grid(center, imsize, psize)

    # For each illumination

    # For each position
    for t, p in enumerate(pos):

        ID = t%(len(phaseIDs))
        

        _N = N*pat([p[0], p[1]], amplitude, offset,period, ID)
        _b = b*pat([p[0], p[1]], amplitude, offset,period, ID)

        # Image obtenue pour une position p et illumination ID
        image = np.random.poisson(Eifunc([p[0], p[1], sigma, _N, _b],
                                            X, Y, psize))

        

        images.append(image)

    return images, X, Y

def dynamic_image_SI_blur(pos_blur, tvec_blur, step_blur, pat,amplitude, offset, N,period, phaseIDs, imsize,  psize,
                                      b, sigma, center=None):
    """Function simulating images obtained during Brownian motion with structured illumination.

    --- Inputs --- 
    pos:    Array of positions visited, e.g. from brownian_motion 
    tvec:   Array of time stamps, e.g. from brownian_motion
    N_flat: Emission rate from flat illumination, units photons/s
    center: Central coordinates of image (default None, centered on mean pos)
    psize:  Size of pixel in nm (default 108 nm)

    --- Outputs ---
    im:     Sum of generated images
    X, Y:   Pixel coordinate vectors
    """
    images = []
    dt = tvec_blur[1]-tvec_blur[0]

    N_blur = N/step_blur
    b_blur = b/step_blur

    # Create pixel grid around trajectory mean position (unless specified)
    if center == None:
        center = np.mean(pos_blur, 0)
    X, Y = pixel_grid(center, imsize, psize)

    # For each illumination

    # Nombre de groupes d'images à sommer
    num_frames = len(pos_blur) // step_blur

    for k in range(num_frames):
        image_sum = 0  # accumulation d’une image floutée
        ID = k % len(phaseIDs)
        for i in range(step_blur):


            idx = k * step_blur + i
            if idx >= len(pos_blur):
                break

            p = pos_blur[idx]
            
            

            _N = N_blur * pat([p[0], p[1]], amplitude, offset, period, ID)
            _b = b_blur * pat([p[0], p[1]], amplitude, offset, period, ID)

            image = np.random.poisson(Eifunc([p[0], p[1], sigma, _N, _b], X, Y, psize))
            image_sum += image

        images.append(image_sum)    

    return images, X, Y


def dynamic_image_structured_multiple(pos, tvec, pat,amplitude, offset, N,period, phaseIDs, imsize,  psize,
                                      b, sigma, center=None):
    """Function simulating images obtained during Brownian motion with structured illumination.

    --- Inputs --- 
    pos:    Array of positions visited, e.g. from brownian_motion 
    tvec:   Array of time stamps, e.g. from brownian_motion
    N_flat: Emission rate from flat illumination, units photons/s
    center: Central coordinates of image (default None, centered on mean pos)
    psize:  Size of pixel in nm (default 108 nm)

    --- Outputs ---
    im:     Sum of generated images
    X, Y:   Pixel coordinate vectors
    """
    liste_ID = []
    images = []
    dt = tvec[1]-tvec[0]

    # Create pixel grid around trajectory mean position (unless specified)
    if center == None:
        center = np.mean(pos, 0)
    X, Y = pixel_grid(center, imsize, psize)

    # For each illumination

    # For each position
    for i, p in enumerate(pos):

        frame = []

        for ID in phaseIDs:

            _N = N*pat([p[0], p[1]], amplitude, offset,period, ID)
            
            _b = b*pat([p[0], p[1]], amplitude, offset,period, ID)
            # Image obtenue pour une position p et illumination ID
            image = np.random.poisson(Eifunc([p[0], p[1], sigma, _N, _b],
                                             X, Y, psize))

            frame.append(image)

        images.append(frame)

    return images, X, Y





def dynamic_image_structured_single(pos, tvec, patx, paty, N, phaseIDs, period, center=None, npix=9, psize=108,
                                    b=0, sigma=1.1*108):
    """Function simulating images obtained during Brownian motion with structured illumination.

    --- Inputs --- 
    pos:    Array of positions visited, e.g. from brownian_motion 
    tvec:   Array of time stamps, e.g. from brownian_motion
    N_flat: Emission rate from flat illumination, units photons/s
    center: Central coordinates of image (default None, centered on mean pos)
    psize:  Size of pixel in nm (default 108 nm)

    --- Outputs ---
    im:     Sum of generated images
    X, Y:   Pixel coordinate vectors
    """
    liste_ID = []
    images = []
    dt = tvec[1]-tvec[0]


    # Create pixel grid around trajectory mean position (unless specified)
    if center == None:
        center = np.mean(pos, 0)
    X, Y = pixel_grid(center, npix, psize)

    # For each position
    for i, p in enumerate(pos):
        nb_phases = len(phaseIDs)
        ID = phaseIDs[i % nb_phases]

        if ID < 3:
            _N = N*patx([p[0], p[1]],period, shifts[ID])
        else:
            _N = N*paty([p[0], p[1]],period, shifts[ID])

        # Image obtenue pour une position p et illumination ID
        image = np.random.poisson(Eifunc([p[0], p[1], sigma, _N, b],
                                         X, Y, psize))

        liste_ID.append(ID)
        images.append(image)

    return images, liste_ID, X, Y


def err_loc(sigma,N,b,D, delta_t,p_size, R=1/6, F = 1):
    
    #effective PSF width

    sigma_a2 = sigma**2 + p_size**2/12
    b = np.abs(b)+1e-6
    q =  2*np.pi*sigma_a2*b**2/(N*p_size**2)
    
    int_f = lambda t: np.log(t)/(1+ t/(q*(1+ 2*R*D*delta_t/sigma_a2) ) )
    integral = quad(int_f,1e-6,1)
    varx = F*(sigma_a2+2*R*D*delta_t)/(N*(1+integral[0]))
    return np.sqrt(varx)



def crlb_SI_nv(xy, xv, yv, sigma, b, N,pat, amplitude, offset,period, phaseIDs ):
    """
    Calcule la CRLB sur (x, y) en illumination structurée avec plusieurs phases.

    Paramètres
    ----------
    xy : array-like shape (2,)
        Position (x, y) de la particule.
    Eifunc : function
        Fonction qui renvoie l'image attendue E(x, y) pour une phase donnée.
        Signature : Eifunc(xy, shift, pattern_params) -> np.ndarray
    pattern_params : dict
        Paramètres du pattern (amplitude, période, offset, etc.)
    shifts : list or array
        Liste des déphasages (en radians) pour chaque exposition.

    Retour
    ------
    sigma_x, sigma_y : float
        Erreurs CRLB (écarts-types) en x et y
    """
    I = np.zeros((2, 2))  # Matrice d'information de Fisher
    x = xy[0]
    y = xy[1]


    for ID in phaseIDs:
        # Image attendue pour cette phase
        _N = N*pat([x, y],amplitude, offset,period, ID)

        E = Eifunc([x,y, sigma, _N, b] , xv, yv, a=108)
        E = np.clip(E, 1e-12, None)  # éviter divisions par 0

        # Dérivées numériques par rapport à x et y
        E_dx_plus = Eifunc([x + delta, y, sigma, _N, b], xv, yv, a=108)
        E_dx_minus = Eifunc([x - delta, y, sigma, _N, b], xv, yv, a=108)
        dE_dx = (E_dx_plus - E_dx_minus) / (2 * delta)

        E_dy_plus = Eifunc([x, y + delta ,sigma, _N, b], xv, yv, a=108)
        E_dy_minus = Eifunc([x, y - delta, sigma, _N, b], xv, yv, a=108)
        dE_dy = (E_dy_plus - E_dy_minus) / (2 * delta)

        # Fisher matrix contribution for this phase
        I[0, 0] += np.sum((dE_dx ** 2) / E)
        I[0, 1] += np.sum((dE_dx * dE_dy) / E)
        I[1, 1] += np.sum((dE_dy ** 2) / E)

    I[1, 0] = I[0, 1]  # Symétrie

    # Inversion pour CRLB
    try:
        CRLB = np.linalg.inv(I)
        sigma_x = np.sqrt(CRLB[0, 0])
        sigma_y = np.sqrt(CRLB[1, 1])
    except np.linalg.LinAlgError:
        sigma_x, sigma_y = np.inf, np.inf

    return sigma_x

