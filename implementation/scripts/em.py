from scipy import optimize
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp2d
import scipy
from scipy.integrate import quad
import warnings
from scipy.special import erf, factorial, logsumexp, gamma
import time

from config import nb_step, nb_part
def backward_smoother(weight, prob_trans):

    t0 = time.time()

    smoothed_weight = np.zeros((nb_step, nb_part))
    wtij = np.zeros((nb_step, nb_part, nb_part))

    smoothed_weight[nb_step-1, :] = weight[nb_step-1, :]

    for t in range(nb_step-2, -1, -1):

        # Calcul des smoothed weights

        for i in range(nb_part):

            sum_j = 0
            for j in range(nb_part):

                sum_l = 0
                for l in range(nb_part):

                    sum_l += weight[t, l]*prob_trans[t+1, j, l]

                if sum_l == 0:
                    sum_j += smoothed_weight[t+1, j]/nb_part
                else:
                    sum_j += smoothed_weight[t+1, j] * \
                        weight[t, i]*prob_trans[t+1, j, i]/sum_l

            smoothed_weight[t, i] = sum_j

        # Calcul des transitions weights

        wtij_test = np.zeros((nb_part, nb_part))
        wtij_test = weight[t, :]*np.transpose(smoothed_weight[t+1, :]*np.transpose(
            prob_trans[t+1, :, :])/np.sum(weight[t, :]*prob_trans[t+1, :, :], axis=1))

        liste_suml = np.zeros(nb_part)
        for i in range(nb_part):
            for j in range(nb_part):

                sum_l = 0
                for l in range(nb_part):
                    sum_l += weight[t, l]*prob_trans[t+1, j, l]

                if sum_l == 0:
                    wtij[t, i, j] = smoothed_weight[t+1, j]/nb_part
                else:

                    wtij[t, i, j] = weight[t, i] * \
                        smoothed_weight[t+1, j]*prob_trans[t+1, j, i]/sum_l

    tf = time.time()

    print("Temps backward : {0:.3g}".format(tf-t0))
    return smoothed_weight, wtij


def backward_smoother_bis(weight, prob_trans):
    t0 = time.time()

    smoothed_weight = np.zeros((nb_step, nb_part))
    wtij = np.zeros((nb_step, nb_part, nb_part))

    smoothed_weight[nb_step-1, :] = weight[nb_step-1, :]

    for t in range(nb_step-2, -1, -1):

        a = np.transpose(weight[t, :]*prob_trans[t+1, :, :]) / \
            np.sum(weight[t, :]*prob_trans[t+1, :, :], axis=1)

        for j in range(nb_part):

            if np.sum(weight[t, :]*prob_trans[t+1, j, :]) == 0:
                a[:, j] = np.ones(nb_part)/nb_part

        # Calcul des smoothed weights

        smoothed_weight[t, :] = np.sum(
            np.transpose(smoothed_weight[t+1, :]*a), axis=0)

        # Calcul des transitions weights

        wtij[t, :, :] = smoothed_weight[t+1, :]*a

    tf = time.time()
    print("Temps backward : {0:.3g}".format(tf-t0))
    return smoothed_weight, wtij


# Algo d'EM

def em_computation(smoothed_weight, smoothed_par, wtij, delta_t):

    t0 = time.time()

    Da = np.sum(smoothed_weight[0, :]*smoothed_par[0, :]**2)

    Db = 0

    for k in range(nb_step-1):

        xj = np.resize(smoothed_par[k+1, :], (nb_part, nb_part))
        xi = np.transpose(np.resize(smoothed_par[k, :], (nb_part, nb_part)))
        Db += np.sum(wtij[k, :, :]*(xj-xi)**2)

    Dx = np.abs((Da+Db)/(2*nb_step*delta_t))

    Da *= 1e-6
    Db *= 1e-6
    Dx *= 1e-6

    if np.isnan(Dx):
        print("soucis nan (pb avec wtij)")

        Dx = est_D
    tf = time.time()

    print("Temps estimation D : {0:.3g}".format(tf-t0))

    return Dx, Da, Db
