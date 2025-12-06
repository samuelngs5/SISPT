from scipy import optimize
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp2d
import scipy
from scipy.integrate import quad
import warnings
from scipy.special import erf, factorial, logsumexp, gamma, gammaln


from utils import Eifunc
from config import phaseIDs
from illumination import patx, paty, shifts, pat



# Assumed external dependencies, define or import as needed:
# Eifunc, patx, paty, shifts, phaseIDs


# Particle Filtering (PF)


def filtering_flat(images, xv, yv, est_D, param):
    # parameters
    nb_part = param["nb_part"]
    sigma = param["sigma"]
    N = param["N"]
    b = param["b"]
    delta_t = param["delta_t"]
    nb_step = int(np.shape(images)[0])

    particules_resample_x = np.zeros((nb_step, nb_part))
    particules_resample_y = np.zeros((nb_step, nb_part))

    particules_x = np.zeros((nb_step, nb_part))
    particules_y = np.zeros((nb_step, nb_part))

    weight = np.zeros((nb_step, nb_part))
    prob_trans = np.zeros((nb_step, nb_part, nb_part))

    
    # Initialisation PF step =====================

    Q = 1e6*2*est_D*delta_t
    const = 1/(np.sqrt(2*np.pi*Q))
    denom = 2*Q

    x0 = np.zeros(nb_part)
    y0 = np.zeros(nb_part)

    particules_x[0, :] = x0
    particules_y[0, :] = y0

    # Remaining PF ==================

    for t in range(1, nb_step):
        """
        print("\n \n \n ====================================== ")
        print("Instant t={} \n \n \n".format(t))
        print("Position veritable : {}".format(pos[t]))
        print("\nParticules t-1 : {}".format(particules_x[t-1,:]))

        """

        particules_x[t, :] = particules_x[t-1, :] + \
            np.sqrt(Q)*np.random.randn(nb_part)
        particules_y[t, :] = particules_y[t-1, :] + \
            np.sqrt(Q)*np.random.randn(nb_part)

        l = []
        for i in range(nb_part):
            #print("\n Particule {}".format(i))
            # Position de la i-ème particule à l'instant t
            par_x = particules_x[t, i]
            par_y = particules_y[t, i]

            # Calcul de l'intensité moyenne de chaque pixel sachant la position de la particule

            x = [par_x, par_y, sigma, N, b]
            lamb = Eifunc(x, xv, yv, a=108)

            im = images[t]

            li = im*np.log(lamb)-lamb-gammaln(im+1)
            l.append(np.sum(li))

            # On calcule les proba de transition

            diffs_x = particules_x[t, i]-particules_x[t-1, :]
            diffs_y = particules_y[t, i]-particules_y[t-1, :]

            probs_transx = const*np.exp(-(diffs_x**2)/denom)
            probs_transy = const*np.exp(-(diffs_y**2)/denom)

            prob_trans[t, i, :] = probs_transx*probs_transy

        l = np.array(l)
        l[np.isnan(l)] = -np.inf

        log_w = l-logsumexp(l)

        # Compute the importance weights
        weight[t, :] = np.exp(log_w)

        # Resample M new particles

        if np.all(np.isnan(weight[t, :])):


            print("pb à t={}, aucune particule valable".format(t))

            weight[t,:] = np.ones(nb_part)/nb_part
            
            
        particules_resample_x[t, :] = np.random.choice(
            particules_x[t, :], size=nb_part, p=weight[t, :])
        particules_resample_y[t, :] = np.random.choice(
            particules_y[t, :], size=nb_part, p=weight[t, :])

        """
        print("\nParticules inst {}".format(t))
        print(particules_x[t,:])
        print("weights instant {}".format(t))
        print(weight[t,:])
        print("\nParticules resample inst {}".format(t))
        print(particules_resample_x[t,:])
        """
        particules_x[t, :] = particules_resample_x[t, :]
        particules_y[t, :] = particules_resample_y[t, :]
    return particules_resample_x, particules_resample_y, weight, prob_trans


def filtering_SI_multiple(images, xv, yv, est_D, param, pat, amplitude, offset, period):
    # parameters
    nb_part = param["nb_part"]
    sigma = param["sigma"]
    N = param["N"]
    b = param["b"]
    delta_t = param["delta_t"]
    nb_step = int(np.shape(images)[0])

    particules_resample_x = np.zeros((nb_step, nb_part))
    particules_resample_y = np.zeros((nb_step, nb_part))

    particules_x = np.zeros((nb_step, nb_part))
    particules_y = np.zeros((nb_step, nb_part))

    weight = np.zeros((nb_step, nb_part))
    prob_trans = np.zeros((nb_step, nb_part, nb_part))

    # Initialisation PF step =====================

    Q = 1e6*2*est_D*delta_t # sqrt(Q) est en nm
    const = 1/(np.sqrt(2*np.pi*Q))
    denom = 2*Q

    x0 = np.random.randn(nb_part)*10
    y0 = np.random.randn(nb_part)*10

    particules_x[0, :] = x0
    particules_y[0, :] = y0
    """
    print("\n ===================================")
    print("Instant 0 \n")
    print("Position veritable : {}".format(pos[0]))
    """
    l = []
    for i in range(nb_part):

        #print("\n Particule {}".format(i))

        # Position de la i-ème particule à l'instant t
        par_x = x0[i]
        par_y = y0[i]

        # Calcul de l'intensité moyenne de chaque pixel sachant la position de la particule

        #print("[x, y, sigma, N, b] = {}".format(x))

        frame = images[0]

        li_frame = 0
        for i, image in enumerate(frame):
            ID = phaseIDs[i]

            
            _N = N*pat([par_x, par_y], amplitude, offset, period, ID)
            _b = b*pat([par_x, par_y], amplitude, offset, period, ID)

            x = [par_x, par_y, sigma, _N, b]
            lamb = Eifunc(x, xv, yv, a=108)

            im = image

            li_pix = im*np.log(lamb)-lamb-gammaln(im+1) 
            li_image = np.sum(li_pix)
            li_frame += li_image

        l.append(li_frame)

    # Compute the importance weights
    l = np.array(l)
    l[np.isnan(l)] = -np.inf

    log_w = l-logsumexp(l)

    # Compute the importance weights
    weight[0, :] = np.exp(log_w)

    # Resample M new particles

    if np.all(np.isnan(weight[0,:])):
        print("pb à t=0")
        weight[0,:]=np.ones(nb_part)/nb_part
        
    
    particules_resample_x[0, :] = np.random.choice(
        x0, size=nb_part, p=weight[0, :])
    particules_resample_y[0, :] = np.random.choice(
        y0, size=nb_part, p=weight[0, :])
    
    
    particules_x[0, :] = particules_resample_x[0, :]
    particules_y[0, :] = particules_resample_y[0, :]

    # Remaining PF ========================

    for t in range(1, nb_step):
        

        particules_x[t, :] = particules_x[t-1, :] + \
            np.sqrt(Q)*np.random.randn(nb_part)
        particules_y[t, :] = particules_y[t-1, :] + \
            np.sqrt(Q)*np.random.randn(nb_part)

        l = []
        for i in range(nb_part):

            # Position de la i-ème particule à l'instant t
            par_x = particules_x[t, i]
            par_y = particules_y[t, i]

            # Calcul de l'intensité moyenne de chaque pixel sachant la position de la particule

            frame = images[t]
            li_frame = 0
            lamb_list = []
            for i, image in enumerate(frame):
                ID = phaseIDs[i]

                _N = N*pat([par_x, par_y], amplitude, offset, period,ID)
                _b = b*pat([par_x, par_y], amplitude, offset, period, ID)


                x = [par_x, par_y, sigma, _N, _b]
                lamb = Eifunc(x, xv, yv, a=108)
                lamb_list.append(lamb)

                im = image

                li_pix = im*np.log(lamb)-lamb-gammaln(im+1)
                li_image = np.sum(li_pix)
                li_frame += li_image

            l.append(li_frame)

            
            
       
        # Compute the importance weights
        l = np.array(l)
        l[np.isnan(l)] = -np.inf

        log_w = l-logsumexp(l)

        # Compute the importance weights
        weight[t, :] = np.exp(log_w)

        # On calcule les proba de transition
        diffs_x = particules_x[t, i]-particules_x[t-1, :]
        diffs_y = particules_y[t, i]-particules_y[t-1, :]

        probs_transx = const*np.exp(-(diffs_x**2)/denom)
        probs_transy = const*np.exp(-(diffs_y**2)/denom)

        prob_trans[t, i, :] = probs_transx*probs_transy

        if np.all(np.isnan(weight[t, :])):
           
            print("pb à t={}, aucune particule valable".format(t))
            weight[t,:] = np.ones(nb_part)/nb_part
            

        # Resample M new particles

        particules_resample_x[t, :] = np.random.choice(
            particules_x[t, :], size=nb_part, p=weight[t, :])
        particules_resample_y[t, :] = np.random.choice(
            particules_y[t, :], size=nb_part, p=weight[t, :])
        
        
        particules_x[t, :] = particules_resample_x[t, :]
        particules_y[t, :] = particules_resample_y[t, :]
    return particules_resample_x, particules_resample_y, weight, prob_trans



def filtering_SI(images, xv, yv, est_D, param, pat, amplitude, offset, period):
    # parameters
    nb_part = param["nb_part"]
    sigma = param["sigma"]
    N = param["N"]
    b = param["b"]
    delta_t = param["delta_t"]
    nb_step = int(np.shape(images)[0])

    particules_resample_x = np.zeros((nb_step, nb_part))
    particules_resample_y = np.zeros((nb_step, nb_part))

    particules_x = np.zeros((nb_step, nb_part))
    particules_y = np.zeros((nb_step, nb_part))

    weight = np.zeros((nb_step, nb_part))
    prob_trans = np.zeros((nb_step, nb_part, nb_part))

    # Initialisation PF step =====================

    Q = 1e6*2*est_D*delta_t
    const = 1/(np.sqrt(2*np.pi*Q))
    denom = 2*Q

    x0 = np.random.randn(nb_part)*10
    y0 = np.random.randn(nb_part)*10

    particules_x[0, :] = x0
    particules_y[0, :] = y0
    """
    print("\n ===================================")
    print("Instant 0 \n")
    print("Position veritable : {}".format(pos[0]))
    """
    l = []
    for i in range(nb_part):

        #print("\n Particule {}".format(i))

        # Position de la i-ème particule à l'instant t
        par_x = x0[i]
        par_y = y0[i]

        # Calcul de l'intensité moyenne de chaque pixel sachant la position de la particule

        #print("[x, y, sigma, N, b] = {}".format(x))

        image = images[0]

        
        
            
        ID = 0

        
        _N = N*pat([par_x, par_y], amplitude, offset, period, ID)
        _b = b*pat([par_x, par_y], amplitude, offset, period,ID)

        x = [par_x, par_y, sigma, _N, _b]
        lamb = Eifunc(x, xv, yv, a=108)

        im = image

        li_pix = im*np.log(lamb)-lamb-gammaln(im+1) 
        li_image = np.sum(li_pix)

        l.append(li_image)

    # Compute the importance weights
    l = np.array(l)
    l[np.isnan(l)] = -np.inf

    log_w = l-logsumexp(l)

    # Compute the importance weights
    weight[0, :] = np.exp(log_w)

    # Resample M new particles

    if np.all(np.isnan(weight[0,:])):
        print("pb à t=0")
        weight[0,:]=np.ones(nb_part)/nb_part
        
    
    particules_resample_x[0, :] = np.random.choice(
        x0, size=nb_part, p=weight[0, :])
    particules_resample_y[0, :] = np.random.choice(
        y0, size=nb_part, p=weight[0, :])
    
    
    particules_x[0, :] = particules_resample_x[0, :]
    particules_y[0, :] = particules_resample_y[0, :]

    # Remaining PF ========================

    for t in range(1, nb_step):
        

        particules_x[t, :] = particules_x[t-1, :] + \
            np.sqrt(Q)*np.random.randn(nb_part)
        particules_y[t, :] = particules_y[t-1, :] + \
            np.sqrt(Q)*np.random.randn(nb_part)

        l = []
        for i in range(nb_part):

            # Position de la i-ème particule à l'instant t
            par_x = particules_x[t, i]
            par_y = particules_y[t, i]

            # Calcul de l'intensité moyenne de chaque pixel sachant la position de la particule

            image = images[t]
            li_frame = 0
            lamb_list = []
           
            ID = t%(len(phaseIDs))

            _N = N*pat([par_x, par_y], amplitude, offset, period,ID)
            _b = b*pat([par_x, par_y], amplitude, offset, period,ID)

            x = [par_x, par_y, sigma, _N, _b]
            lamb = Eifunc(x, xv, yv, a=108)

            im = image

            li_pix = im*np.log(lamb)-lamb-gammaln(im+1)
            li_image = np.sum(li_pix)

            l.append(li_image)

            
            
       
        # Compute the importance weights
        l = np.array(l)
        l[np.isnan(l)] = -np.inf

        log_w = l-logsumexp(l)

        # Compute the importance weights
        weight[t, :] = np.exp(log_w)

        # On calcule les proba de transition
        diffs_x = particules_x[t, i]-particules_x[t-1, :]
        diffs_y = particules_y[t, i]-particules_y[t-1, :]

        probs_transx = const*np.exp(-(diffs_x**2)/denom)
        probs_transy = const*np.exp(-(diffs_y**2)/denom)

        prob_trans[t, i, :] = probs_transx*probs_transy

        if np.all(np.isnan(weight[t, :])):
           
            print("pb à t={}, aucune particule valable".format(t))
            weight[t,:] = np.ones(nb_part)/nb_part
            

        # Resample M new particles

        particules_resample_x[t, :] = np.random.choice(
            particules_x[t, :], size=nb_part, p=weight[t, :])
        particules_resample_y[t, :] = np.random.choice(
            particules_y[t, :], size=nb_part, p=weight[t, :])
        
        
        particules_x[t, :] = particules_resample_x[t, :]
        particules_y[t, :] = particules_resample_y[t, :]
    return particules_resample_x, particules_resample_y, weight, prob_trans


