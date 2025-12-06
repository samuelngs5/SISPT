#parametres entres par l'utilisateur
import numpy as np

# Paramètres simulation
pos0 = [0, 0]

nb_step = 100
p_size = 108

param = {}
sigma = 1.1*p_size
param["sigma"] = sigma
period = 230

# Delta pour les dérivées numériques CRLB
DELTA = 1e-3




#parametre acquisition/illumination

step_blur = 1

amplitude = 1
offset=1

shifts= np.array([0, 1/6, 2/6, 3/6, 4/6, 5/6]) * 2*np.pi 
R=0 
F = 1

phaseIDs = [0, 1, 2, 3, 4, 5] 


#parametre simulation fenetre
pos0 = [0, 0]
psize = 108
npix = 40

# parameters EM
nb_part = 500
nb_iterations = 10


param["nb_part"] = nb_part
param["sigma"] = 1.1*108

