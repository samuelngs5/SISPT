
from scipy import optimize
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp2d
import scipy
from scipy.integrate import quad
import warnings
from scipy.special import erf, factorial, logsumexp, gamma
from statistics import mean
import json
import os
import time
from simulation import brownian_motion, dynamic_image_flat, dynamic_image_structured_multiple


from em import backward_smoother_bis, em_computation
from mle import MLEfit_D, flat_fit, struct_fit
from filtering import filtering_flat, filtering_SI_multiple
from utils import pixel_grid, Eifunc, spotplot
from illumination import shifts, patx, paty,  affichage_SI , pat
from config import nb_iterations, nb_part, sigma, nb_step, psize, pos0, phaseIDs, npix, R, F, p_size,  amplitude, offset, step_blur
from methods import EM_FI, EM_MLE_FI, EM_SI, MLE_FI, MLE_SI, EM_MLE_SI              
from crlb import crb_D_theorique, crb_em, crb_loc           
warnings.filterwarnings("ignore")




# Paramètres en argument
traj = int(sys.argv[1])
q = float(sys.argv[2])
D = float(sys.argv[3])
N = float(sys.argv[4])
delta_t = float(sys.argv[5])


b=p_size**2*q*N/(2*np.pi*sigma**2)
print(f'b = {b}')


param = {}
param["delta_t"] = delta_t
param["N"] = N  # taux*delta_t = N par frame
param["b"] = b
param["delta_t"] = delta_t
param["sigma"] = sigma
param['nb_part'] = nb_part
param['nb_step'] = nb_step


# Paramètres simulation


#on evite les pb numeriques qui apparaissent quand b=0 strict
if b==0:
    b=1

t_total = nb_step*delta_t
dt = delta_t

sigma_blur = np.sqrt( sigma**2 +2*R*D*delta_t)


#parametre SI,
period_EM = 2*5600* np.sqrt(2 * D * delta_t)
period_MLE=230

#period_EM = 1000
#period_MLE = 500
print(f'period EM = {period_EM} and period_MLE= {period_MLE}')

affichage_SI(period_EM)

# Simulation du mouvement
np.random.seed(traj)

pos_blur, tvec_blur = brownian_motion(pos0, D, delta_t/step_blur, t_total)
pos = pos_blur[::step_blur]
tvec = tvec_blur[::step_blur]


plt.plot(pos[:, 0], pos[:, 1], 'ro-')
plt.plot(pos_blur[:, 0], pos_blur[:, 1], 'b-', alpha = 0.3, linewidth=1)
plt.show()


#initialisation de D
print('Initialisation de D pour l\'EM')

log_sample = np.random.uniform(low=np.log10(D / 10), high=np.log10(10 * D))
D_initial = 10 ** log_sample

print(f'D initial : {D_initial}')



# Main


print("++++++++++++++++++++\n\n trajectoire n°{}\n\n +++++++++++++++++++++++++".format(traj))


output_dir = os.path.join(os.path.dirname(__file__), "..", "output")
os.makedirs(output_dir, exist_ok=True)
 


print("\nParamètre q = {}, D = {} N = {} Dt = {} Nb de particules = {}\n".format(q, D, N, delta_t, nb_part))

METHODS = ['']


#est_D_EM_FI = EM_FI(pos, tvec, param, traj, b,D, N, delta_t, D_initial, nb_iterations,  nb_step, output_dir)

est_D_EM_MLE_FI = EM_MLE_FI(pos, tvec, param, traj, b,q, D, N, delta_t, D_initial, nb_iterations,  nb_step, output_dir)

#est_D_EM_SI = EM_SI(pos, tvec, param, traj, b,D, N, delta_t, D_initial, nb_iterations,  nb_step, output_dir, amplitude, offset,period_EM)


#est_D_MLE_FI = MLE_FI(pos, tvec, param, traj, b,D, N, delta_t, D_initial,   nb_step, sigma, output_dir)


est_D_MLE_SI = MLE_SI(pos_blur, tvec_blur,step_blur,  param, traj, b,q,D, N, delta_t, D_initial,  nb_step, sigma, output_dir, amplitude, offset,period_MLE)


# on modelise le motion blur avec psf symetrique elargie 
#est_D_EM_MLE_SI =EM_MLE_SI(pos_blur, tvec_blur,step_blur, param, traj, b,q, R, D, N, delta_t, D_initial, nb_iterations,  nb_step, output_dir,pat, amplitude, offset,period_EM)

# sans psf elargie 
est_D_EM_MLE_SI =EM_MLE_SI(pos_blur, tvec_blur,step_blur, param, traj, b,q, 0, D, N, delta_t, D_initial, nb_iterations,  nb_step, output_dir,pat, amplitude, offset,period_EM)


#calcul des crb

print("\nerreur de localisation theorique (vestergaard)  :")
err_loc = crb_loc(N, b, D, delta_t, sigma, p_size,R, F)
print(np.sqrt(err_loc))

print("\n CRLB D theorique :")
crb_D_theo = crb_D_theorique(err_loc, nb_step, D, delta_t, R)
print(crb_D_theo)

print("\n CRLB D from EM :")

locvars = np.zeros(nb_step)
crb_em_val = crb_em(est_D_EM_MLE_SI, delta_t, locvars, pos[:, 0])

print(crb_em_val)

#enregistrement crb dans un fichier json
crb_data = {
    "traj": traj,
    "params": {
        "q": q,
        "D": D,
        "N": N,
        "delta_t": delta_t
    },
    "crb": {
        "err_loc": err_loc,
        "crb_D_theo": crb_D_theo,
        "crb_D_em": crb_em_val
    }
}

filename_crb = os.path.join(output_dir, f"crb_{traj}_{q}_{D}_{N}_{delta_t}.txt")
with open(filename_crb, "w") as f:
    json.dump(crb_data, f, indent=2)

print ('\n \n recapitulatif')
print(f'estimations de D = {D}')


#print(f'EM FI : {est_D_EM_FI }')
#print(f'EM SI : {est_D_EM_SI }')
#print(f'EM-MLE FI : {est_D_EM_MLE_FI }')
print(f'EM-MLE SI : {est_D_EM_MLE_SI }')
#print(f'MLE FI : {est_D_MLE_FI }')
#print(f'MLE SI : {est_D_MLE_SI }')


print('\n ')
print('verif du bruit/signal')
center = np.mean(pos, 0)

X, Y = pixel_grid(center , npix, psize)

E = Eifunc([0, 0, sigma, N, b], X, Y, psize)

print(f'max E = {np.max(E-b)}')
print(f'b={b}')

