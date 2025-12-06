import numpy as np
from illumination import Eifunc
from scipy.optimize import minimize_scalar

from mle import logL_D
from config import shifts, phaseIDs, p_size, DELTA
# Delta pour les dérivées numériques


delta = DELTA

def crlb_SI(X, Y, sigma, N, b, xv, yv, nb_step, pat, period, amplitude, offset, phaseIDs, psize):
    """
    Calcule la CRLB sur (x, y) en illumination structurée avec plusieurs phases.

    Paramètres
    ----------
    X, Y : array-like shape (nb_step,)
        Coordonnées x et y de la particule pour chaque pas de temps.
    sigma : float
        Largeur de la PSF (pixels).
    N : float
        Nombre total de photons par exposition.
    b : float
        Niveau de fond (photons/pixel).
    xv, yv : arrays
        Coordonnées des pixels (ex: meshgrid).
    nb_step : int
        Nombre de pas de temps.
    pat : function
        Pattern d'illumination spatiale. Signature : pat(X, amplitude, offset, period, phaseID) avec X = [x, y]
    period, amplitude, offset : floats
        Paramètres du pattern sinusoïdal.
    phaseIDs : list of int
        Liste des identifiants de phase pour chaque exposition.
    Eifunc : function
        Fonction générant l'image attendue. Signature : Eifunc([x, y, sigma, N, b], X, Y, psize)
    psize : float
        Taille du pixel (en nm ou unité arbitraire utilisée dans le modèle).

    Retour
    ------
    SIG_X, SIG_Y : list of floats
        Erreurs CRLB (écarts-types) en x et y pour chaque pas de temps.
    """
    SIG_X, SIG_Y = [], []

    for t in range(nb_step):
        x = X[t]
        y = Y[t]

        I = np.zeros((2, 2))  # Matrice de Fisher

        ID = t%(len(phaseIDs))
        _N = N*pat([x, y],amplitude, offset,period, ID)

        E = Eifunc([x,y, sigma, _N, b] , xv, yv, a=108)
        E = np.clip(E, 1e-12, None)  # éviter divisions par 0

        # Dérivées numériques par rapport à x et y

        N_plus = N * pat([x + DELTA, y], amplitude, offset, period, ID)
        N_minus = N * pat([x - DELTA, y], amplitude, offset, period, ID)

        b_plus = N * pat([x + DELTA, y], amplitude, offset, period, ID)
        b_minus = N * pat([x - DELTA, y], amplitude, offset, period, ID)


        E_dx_plus = Eifunc([x + delta, y, sigma, N_plus, b_plus], xv, yv, a=108)
        E_dx_minus = Eifunc([x - delta, y, sigma, N_minus, b_minus], xv, yv, a=108)
        dE_dx = (E_dx_plus - E_dx_minus) / (2 * delta)


        b_plus = b * pat([x , y + DELTA], amplitude, offset, period, ID)
        b_minus = b * pat([x, y - DELTA], amplitude, offset, period, ID)

        E_dy_plus = Eifunc([x, y + delta ,sigma, N_plus, b_plus], xv, yv, a=108)
        E_dy_minus = Eifunc([x, y - delta, sigma, N_minus, b_minus], xv, yv, a=108)
        dE_dy = (E_dy_plus - E_dy_minus) / (2 * delta)

        # Fisher matrix contribution for this phase
        I[0, 0] += np.sum((dE_dx ** 2) / E)
        I[0, 1] += np.sum((dE_dx * dE_dy) / E)
        I[1, 1] += np.sum((dE_dy ** 2) / E)

        I[1, 0] = I[0, 1]  # symétrie

        try:
            CRLB = np.linalg.inv(I)
            SIG_X.append(np.sqrt(CRLB[0, 0]))
            SIG_Y.append(np.sqrt(CRLB[1, 1]))
        except np.linalg.LinAlgError:
            SIG_X.append(np.inf)
            SIG_Y.append(np.inf)

    return SIG_X


import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

def crb_loc(N, b, D, delta_t, sigma, p_size, R, F):
    # Effectiver PSF width
    D*=1e6 #on convertit D en nm
    sigma_a2 = sigma**2 + p_size**2/12 + 2*R*D*delta_t
    b = np. abs (b)+1e-6
    q = 2*np.pi*sigma_a2*b/(N*p_size**2)
                               
    int_f = lambda t: np. log(t)/(1+ t/(q* (1+ 2*R*D*delta_t/sigma_a2) ) )
    integral = quad(int_f,1e-6,1)
    sigx_2 = F*(sigma_a2+2*R*D*delta_t)/(N*(1+integral[0]))

    return sigx_2


      
def visualize_logL_neighborhood( D_est, delta_t, locvars, x, span=0.01, num=15):
    """
    Affiche la log-vraisemblance autour de D_est dans une fenetre [D_est - span, D_est + span].
    """
    D_vals = np.linspace(D_est - span, D_est + span, num)

    logL_vals = [logL_D(D, delta_t, locvars, x) for D in D_vals]
    for delta in [-0.01, 0, 0.1]:
        print(f"logL_D(D={D_est + delta}) =", logL_D(D_est + delta, delta_t, locvars, x))
    plt.figure(figsize=(5, 4))
    plt.plot(D_vals, logL_vals, marker='o', linestyle='-')
    plt.title("log-vraisemblance autour de D_est")
    plt.xlabel("D")
    plt.ylabel("logL_D(D)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def crb_D_theorique(err_loc, nb_step, D, dt, R=0):
    # Formule de la CRB (Vestergaard)
    err_loc*=1e-6 #on convertit les nanometres en micrometres pour exprimer D

    # Formule de la CRB (Vestergaard)
    k = np.arange(1, nb_step + 1)
    cos_term = 1 - np.cos(np.pi * k / (nb_step + 1))
    numerator = 1 - 2 * R * cos_term
    denominator = 1 + (err_loc / (D * dt) - 2 * R) * cos_term
    sum_term = np.sum((numerator / denominator) ** 2)

    return np.sqrt(D / sum_term)

def crb_em( D_est, delta_t, locvars, x):
    """
    Approximé la CRB sur D à partir de l'information observée (Hessienne) de la log-vraisemblance
    utilisée dans la M-step de l'EM. Attention : ce n'est pas la vraie log-vraisemblance des observations,
    mais celle conditionnelle à la trajectoire estimée.

    - logL_D : fonction log-vraisemblance (ex. logL_D(D, param, locvars, x))
    - D_est : estimation de D obtenue par MLE
    - param, locvars, x : données nécessaires au calcul de logL_D
    - h : pas de discretisation

    Retourne : estimation de la CRB conditionnelle à x (sqrt(1 / -L''))
    """
    res = minimize_scalar(lambda D: -logL_D(D, delta_t, locvars, x), bounds=(0.05, 0.15), method='bounded')

    D_max = res.x

    h =  D_est * 1e-1  # par exemple 1 % de D

    f = lambda D: logL_D(D,delta_t, locvars, x)

    D_vals = np.linspace(D_est - 5*h, D_est + 5*h, 15)
    logL_vals = [f(D) for D in D_vals]

    for delta in [-h, 0, h]:
        print(f"logL_D(D={D_est + delta}) =", logL_D(D_est + delta, delta_t, locvars, x))

    plt.figure(figsize=(5, 4))
    plt.plot(D_vals, logL_vals, marker='o', linestyle='-')
    plt.title("log-vraisemblance autour de D_est")
    plt.xlabel("D")
    plt.ylabel("logL_D(D)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()  

    f_plus = f(D_est + h)
    f_minus = f(D_est - h)
    f_0 = f(D_est)

    d2_logL = (f_plus - 2 * f_0 + f_minus) / h**2

    fisher_info = d2_logL

    return np.sqrt(1 / fisher_info) if fisher_info > 0 else np.inf



'''
 _N = N * pat([x, y], amplitude, offset, period, ID)
            _b = b * pat([x, y], amplitude, offset, period, ID)

            # Image attendue
            E = Eifunc([x, y, sigma, _N, _b], xv, yv, psize)
            E = np.clip(E, 1e-12, None)

            # x direction
            N_plus = N * pat([x + DELTA, y], amplitude, offset, period, ID)
            b_plus = b * pat([x + DELTA, y], amplitude, offset, period, ID)
            N_minus = N * pat([x - DELTA, y], amplitude, offset, period, ID)
            b_minus = b * pat([x - DELTA, y], amplitude, offset, period, ID)
            E_dx_plus = Eifunc([x + DELTA, y, sigma, N_plus, b_plus], xv, yv, psize)
            E_dx_minus = Eifunc([x - DELTA, y, sigma, N_minus, b_minus], xv, yv, psize)
            dE_dx = (E_dx_plus - E_dx_minus) / (2 * DELTA)

            # y direction
            N_plus = N * pat([x, y + DELTA], amplitude, offset, period, ID)
            b_plus = b * pat([x, y + DELTA], amplitude, offset, period, ID)
            N_minus = N * pat([x, y - DELTA], amplitude, offset, period, ID)
            b_minus = b * pat([x, y - DELTA], amplitude, offset, period, ID)
            E_dy_plus = Eifunc([x, y + DELTA, sigma, N_plus, b_plus], xv, yv, psize)
            E_dy_minus = Eifunc([x, y - DELTA, sigma, N_minus, b_minus], xv, yv, psize)
            dE_dy = (E_dy_plus - E_dy_minus) / (2 * DELTA)

            # Mise à jour de la matrice de Fisher
            I[0, 0] += np.sum((dE_dx ** 2) / E)
            I[0, 1] += np.sum((dE_dx * dE_dy) / E)
            I[1, 1] += np.sum((dE_dy ** 2) / E)
'''