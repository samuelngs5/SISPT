import time
from simulation import dynamic_image_flat, dynamic_image_structured_multiple, err_loc, crlb_SI_nv, dynamic_image_SI, dynamic_image_SI_blur
from filtering import filtering_flat, filtering_SI_multiple, filtering_SI
from em import backward_smoother_bis, em_computation
from mle import MLEfit_D, flat_fit, struct_fit
from illumination import shifts, pat
from config import phaseIDs, p_size, F, R, amplitude, offset
from scipy.integrate import quad


from statistics import mean
import os
import json
import matplotlib.pyplot as plt
import numpy as np

from config import npix, psize, sigma
from crlb import crlb_SI, crb_D_theorique, crb_em, crb_loc, visualize_logL_neighborhood



def EM_FI(pos, tvec, param, traj, b,D, N, delta_t, D_initial, nb_iterations,  nb_step, output_dir):
    print(" \n ~~~~~~~~  EM FI   ~~~~~~~~ \n ")
    images, xv, yv = dynamic_image_flat(
        pos, tvec, N,npix=npix, psize=psize, b=b, sigma=sigma)  # N : photons
    est_D = D_initial

    liste_D_FI = []
    liste_D_FI_MLE = []
    liste_error_FI = []
    for e in range(nb_iterations):

        print('====================\n \n \n Iteration EM n°{}'.format(e+1))

        #PS and PF

        t0 = time.time()
        sm_posx, sm_posy, weights, prob_trans = filtering_flat(
            images, xv, yv, est_D, param)
        tf = time.time()

        print("\nTemps filtering : {}".format(tf-t0))

        plt.plot(pos[:, 0], pos[:, 1], 'ro-')
        for i in range(3):
            plt.plot(sm_posx[:, i], sm_posy[:, i], '--')
        plt.title("EM FI n°{}".format(e+1))
        plt.show()

        sm_weight, wtij = backward_smoother_bis(weights, prob_trans)

        

        # Estimation de D
        
        est_D, Da, Db = em_computation(sm_weight, sm_posx, wtij, delta_t)
        liste_D_FI.append(est_D)
        print("\nEstimation de D : {0:.3g}".format(est_D))
        
        
        

        diff_x = np.mean(sm_posx, axis=1) - pos[:, 0]
        diff_y = np.mean(sm_posy, axis=1) - pos[:, 1]
        error_loc = sum(np.sqrt(diff_x**2+diff_y**2))/nb_step
        liste_error_FI.append(error_loc)
        print("Erreur de localisation : {0:.3g}".format(error_loc))

    est_D_EM_FI = est_D
    print("\n=====================")
    print("\nListe D : {}".format(liste_D_FI))
    print("Liste erreurs loc : {}".format(liste_error_FI))
    print("\nMoyenne D : {0:.3g}".format(mean(liste_D_FI[1:])))
    print("Moyenne erreur loc : {0:.3g}".format(mean(liste_error_FI)))


    """
    filename_D = "dossier_sim/out_D_FI_{}_{}_{}_{}_{}.txt".format(traj, b, D, N, dt)
    filename_err = "dossier_sim/out_err_FI_{}_{}_{}_{}_{}.txt".format(traj, b, D, N, dt)
    """

    filename_D = os.path.join(output_dir, f"out_D_EM_FI_{traj}_{b}_{D}_{N}_{delta_t}.txt")
    filename_err = os.path.join(output_dir, f"out_err_EM_FI_{traj}_{b}_{D}_{N}_{delta_t}.txt")



    with open(filename_D, "w") as opfile:
        json.dump(liste_D_FI, opfile)

    with open(filename_err, "w") as opfile:
        json.dump(liste_error_FI, opfile)


    return est_D_EM_FI




def EM_MLE_FI(pos, tvec, param, traj, b,q, D, N, delta_t, D_initial, nb_iterations,  nb_step, output_dir):
    print(" \n ~~~~~~~~  EM-MLE FI   ~~~~~~~~ \n ")
    images, xv, yv = dynamic_image_flat(
        pos, tvec, N,npix=npix, psize=psize, b=b, sigma=sigma)
    est_D = D_initial

    liste_D_FI = []
    liste_D_FI_MLE = []
    liste_error_FI = []
    for e in range(nb_iterations):

        print('====================\n \n \n Iteration EM n°{}'.format(e+1))

        #PS and PF

        t0 = time.time()
        sm_posx, sm_posy, weights, prob_trans = filtering_flat(
            images, xv, yv, est_D, param)
        tf = time.time()

        print("\nTemps filtering : {}".format(tf-t0))

        plt.plot(pos[:, 0], pos[:, 1], 'ro-')
        for i in range(3):
            plt.plot(sm_posx[:, i], sm_posy[:, i], '--')
        plt.title("EM-MLE FI n°{}".format(e+1))
        plt.show()

        sm_weight, wtij = backward_smoother_bis(weights, prob_trans)

        

       
        # Estimation MLE de D
        
        x = np.mean(sm_posx, axis=1)

        locvars = np.zeros(len(x))

        est_D_MLE = MLEfit_D(delta_t, locvars, x, D_initial)[0]
        liste_D_FI_MLE.append(est_D_MLE)

        print("\nEstimation de D : {0:.3g}".format(est_D))
        print("Estimation MLE de D : {0:.3g}".format(est_D_MLE))
        
        
        # TEST
        est_D = est_D_MLE

        diff_x = np.mean(sm_posx, axis=1) - pos[:, 0]
        diff_y = np.mean(sm_posy, axis=1) - pos[:, 1]
        error_loc = sum(np.sqrt(diff_x**2+diff_y**2))/nb_step
        liste_error_FI.append(error_loc)
        print("Erreur de localisation : {0:.3g}".format(error_loc))

    est_D_EM_MLE_FI = est_D
    print("\n=====================")
    print("Liste D MLE : {}".format(liste_D_FI_MLE))
    print("Liste erreurs loc : {}".format(liste_error_FI))
    print("Moyenne erreur loc : {0:.3g}".format(mean(liste_error_FI)))


    """
    filename_D = "dossier_sim/out_D_FI_{}_{}_{}_{}_{}.txt".format(traj, b, D, N, dt)
    filename_err = "dossier_sim/out_err_FI_{}_{}_{}_{}_{}.txt".format(traj, b, D, N, dt)
    """

    filename_D = os.path.join(output_dir, f"out_D_EM-MLE_FI_{traj}_{q}_{D}_{N}_{delta_t}.txt")



    with open(filename_D, "w") as opfile:
        json.dump(liste_D_FI_MLE, opfile)

    return est_D_EM_MLE_FI

def EM_SI(pos, tvec, param, traj, b,q, D, N, delta_t, D_initial, nb_iterations,  nb_step, output_dir, amplitude, offset, period_EM):
    
    print(" \n ~~~~~~~~  EM SI   ~~~~~~~~ \n ")

    images, xv, yv = dynamic_image_structured_multiple(
        pos, tvec, pat, amplitude, offset,N, period_EM,  phaseIDs, imsize=npix, psize=psize, b=b, sigma=sigma)
    est_D = D_initial

    liste_D = []
    liste_error = []
    for e in range(nb_iterations):

        print('====================\n \n \nIteration EM n°{}'.format(e+1))

        #PS and PF
        t0 = time.time()
        sm_posx, sm_posy, weights, prob_trans = filtering_SI_multiple(
            images, xv, yv, est_D, param, pat, amplitude, offset, period_EM)
        tf = time.time()

        print("\nTemps filtering : {0:.3g}".format(tf-t0))
        plt.plot(pos[:, 0], pos[:, 1], 'ro-')
        for i in range(3):
            plt.plot(sm_posx[:, i], sm_posy[:, i], '--')
        plt.title("EM SI n°{} ".format(e+1))
        plt.show()

        sm_weight, wtij = backward_smoother_bis(weights, prob_trans)

        

        # Estimation de D
        
        est_D, Da, Db = em_computation(sm_weight, sm_posx, wtij, delta_t)
            
        liste_D.append(est_D)
        
        print("\nEstimation de D : {0:.3g}".format(est_D))

        
        

        diff_x = np.mean(sm_posx, axis=1) - pos[:, 0]
        diff_y = np.mean(sm_posy, axis=1) - pos[:, 1]
        error_loc = sum(np.sqrt(diff_x**2+diff_y**2))/nb_step
        liste_error.append(error_loc)
        print("Erreur de localisation : {0:.3g}".format(error_loc))

    est_D_EM_SI = est_D
    print("\n=====================")
    print("\nListe D : {}".format(liste_D))
    print("Liste erreurs loc : {}".format(liste_error))


    moy_EM = mean(liste_D[1:])

    print("\nMoyenne D : {0:.3g}".format(moy_EM))
    print("Moyenne erreur loc : {0:.3g}".format(mean(liste_error)))





    filename_D = os.path.join(output_dir, f"out_D_EM_SI_{traj}_{q}_{D}_{N}_{delta_t}.txt")
    filename_err = os.path.join(output_dir, f"out_err_EM_SI_{traj}_{q}_{D}_{N}_{delta_t}.txt")



    with open(filename_D, "w") as opfile:
        json.dump(liste_D, opfile)

    with open(filename_err, "w") as opfile:
        json.dump(liste_error, opfile)

    return est_D_EM_SI


def EM_MLE_SI(pos_blur, tvec_blur,step_blur, param, traj, b, q, R, D, N, delta_t, D_initial, nb_iterations,  nb_step, output_dir,pat , amplitude, offset,period_EM):
    print(f" \n ~~~~~~~~  EM-MLE SI ~~~~~~~~ \n ")

    images, xv, yv = dynamic_image_SI_blur(pos_blur, tvec_blur,step_blur, pat,amplitude, offset, N,period_EM, phaseIDs, npix,  psize,
                                      b, sigma, center=None)
    
    X,Y = xv, yv
    
    pos = pos_blur[::step_blur]
    tvec = tvec_blur[::step_blur]

    #on modifie la taille de la PSF en modelisant le motion blur par un agrandissement symetrique 
    sigma_blur = np.sqrt(sigma**2 + 2*R*delta_t*D*1e6 )
    param["sigma"] = sigma_blur

    print(f'sigma : {sigma} et sigma blur : {sigma_blur}')

    import math

    # Paramètres
    step = 10 # on affiche une image tous les step
    indices = list(range(0, len(images), step))
    n_images = len(indices)

    # Organisation : par exemple 4 colonnes
    n_cols = 4
    n_rows = math.ceil(n_images / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    axes = axes.flatten()

    for j, i in enumerate(indices):
        ax = axes[j]
        
        # Affichage image
        im = ax.imshow(images[i], cmap='cividis', interpolation='nearest',
                    extent=[X[0], X[-1], Y[0], Y[-1]], origin='lower')

        # Trajectoire jusqu'à t[i]
        #ax.plot(pos[:i+1, 0], pos[:i+1, 1], color='cyan', linewidth=1)
        ax.plot(pos_blur[step_blur*(i):step_blur*(i+1), 0], pos_blur[step_blur*(i):step_blur*(i+1), 1], 'r-', alpha = 0.5, linewidth=1)

        # Position réelle actuelle
        ax.plot(pos[i, 0], pos[i, 1], 'bo')


        # Titre lisible
        ax.set_title(f"t = {tvec[i]:.2f} s", fontsize=8, pad=2)
        # Afficher les graduations uniquement sur les bords
        
        
        ax.set_aspect('equal')

    # Supprimer les axes vides si figure incomplète
    for k in range(n_images, len(axes)):
        fig.delaxes(axes[k])

    # Ajouter une colorbar uniquement sur la dernière figure active
    cax = fig.add_axes([axes[-1].get_position().x1 + 0.01, 
                        axes[-1].get_position().y0, 
                        0.015, 
                        axes[-1].get_position().height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Photons count")
    param_text = (f"D = {D} µm²/s\n"
              f"Δt = {delta_t} s\n"
              f"N = {N} photons\n"
              f"q = {q} rapport signal/bruit")
    fig.text(0.6, 0.2, param_text,
         fontsize=10, ha='center', va='top',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.show()





    est_D = D_initial

    liste_D = []
    liste_error = []
    for e in range(nb_iterations):

        print('====================\n \n \nIteration EM n°{}'.format(e+1))

        #PS and PF
        t0 = time.time()
        sm_posx, sm_posy, weights, prob_trans = filtering_SI(
            images, xv, yv, est_D, param, pat, amplitude, offset,period_EM)
        tf = time.time()

        print("\nTemps filtering : {0:.3g}".format(tf-t0))
        plt.plot(pos[:, 0], pos[:, 1], 'ro-')
        for i in range(3):
            plt.plot(sm_posx[:, i], sm_posy[:, i], '--')
        plt.title("EM-MLE SI n°{} ".format(e+1))
        plt.show()

        sm_weight, wtij = backward_smoother_bis(weights, prob_trans)

        

    
        
        # Estimation MLE de D
        
        x = np.mean(sm_posx, axis=1)
        y = np.mean(sm_posy, axis=1)

        locvars = np.zeros(len(x))
        est_D_x = MLEfit_D(delta_t, locvars, x, D_initial)[0]
        est_D_y = MLEfit_D(delta_t, locvars, y, D_initial)[0]

        est_D = est_D_x
        liste_D.append(est_D)

        print("\nEstimation de D : {0:.3g}".format(est_D))
        
        

        diff_x = np.mean(sm_posx, axis=1) - pos[:, 0]
        diff_y = np.mean(sm_posy, axis=1) - pos[:, 1]
        error_loc = sum(np.sqrt(diff_x**2+diff_y**2))/nb_step
        liste_error.append(error_loc)
        print("MSE localisation sur la trajectoire : {0:.3g}".format(error_loc))

    

    est_D_EM_MLE_SI = est_D

    filename_D = os.path.join(output_dir, f"out_D_EM-MLE_SI{np.round(R,2)}_{traj}_{q}_{D}_{N}_{delta_t}.txt")



    with open(filename_D, "w") as opfile:
        json.dump(liste_D, opfile)


    print("\n=====================")
    print("Liste D MLE : {}".format(liste_D))
    print("Liste erreurs loc : {}".format(liste_error))



    print("estimation D : {0:.3g}".format(est_D))
    print("Moyenne erreur loc : {0:.3g}".format(mean(liste_error)))


    print('\nles positions')
    print(x)
    print("\nerreur de localisation theorique (vestergaard)  :")
    err_loc = crb_loc(N, b, D, delta_t, sigma, p_size,R, F)
    err_loc_um2 = err_loc  #conversion en nanometre depuis micrometre
    print(np.sqrt(err_loc))

    print('crlb SI')
    print(crlb_SI(x, y, sigma, N, b, xv, yv, nb_step, pat, period_EM, amplitude, offset, phaseIDs, psize))
   
    print('\n crlb si nv')

    crlb = []
    for i in range(nb_step):
            crlb.append(crlb_SI_nv([x[i], y[i]], xv, yv, sigma, b, N,pat, amplitude, offset,period_EM, phaseIDs ))

    print(crlb)
    '''
    print("\n CRLB D from EM dans em-mle-si:")

    locvars = np.zeros(len(x))




    print(crb_em( est_D, delta_t, locvars, x))
    


    '''
    
    



    return est_D_EM_MLE_SI
        
def MLE_FI(pos, tvec, param, traj, b,D, N, delta_t, D_initial,   nb_step, sigma, output_dir):
    print("\n ~~~~~~~~  MLE FI Estimation   ~~~~~~~~ \n ")

    images, xv, yv = dynamic_image_flat(
        pos, tvec, N,npix=npix, psize=psize, b=b, sigma=sigma)

    pos_mle = flat_fit(images, xv, yv, N, sigma, b, delta_t)

    x = pos_mle[:, 0]
    y = pos_mle[:, 1]
    locvars = np.ones(len(x))*err_loc(sigma,N,b,D, delta_t,p_size, R, F )


    print('positions x')
    print(x)
    print('locvars')
    print(locvars)

    est_D = MLEfit_D(delta_t, locvars, x, D_initial)[0]

    est_D_MLE_FI = est_D

    print("Estimation D : {}".format(est_D))
    est_D = [est_D]
    #print("Estimation de D : {0:.3g}".format(est_D))

    diff_x = x - pos[:, 0]
    diff_y = y - pos[:, 1]
    error_loc = sum(np.sqrt(diff_x**2+diff_y**2))/nb_step

    print("Erreur de localisation : {0:.3g}".format(error_loc))
    error_loc = [error_loc]
    plt.plot(pos[:, 0], pos[:, 1], 'ro-')
    plt.plot(x, y, '--')
    plt.title("MLE FI")
    plt.show()




    filename_D = os.path.join(output_dir, f"out_D_MLE_FI_{traj}_{b}_{D}_{N}_{delta_t}.txt")
    filename_err = os.path.join(output_dir, f"out_err_MLE_FI_{traj}_{b}_{D}_{N}_{delta_t}.txt")



    with open(filename_D, "w") as opfile:
        json.dump(est_D, opfile)

    with open(filename_err, "w") as opfile:
        json.dump(error_loc, opfile)


    return est_D_MLE_FI



def MLE_SI(pos_blur, tvec_blur, step_blur,  param, traj, b,q,D, N, delta_t, D_initial,  nb_step,sigma,  output_dir, amplitude, offset,period_MLE):
    print("\n ~~~~~~~~  MLE SI Estimation   ~~~~~~~~ \n ")

    images, xv, yv = dynamic_image_SI_blur(pos_blur, tvec_blur,step_blur, pat,amplitude, offset, N,period_MLE, phaseIDs, npix,  psize,
                                      b, sigma, center=None)
    
    X,Y = xv, yv
    
    pos = pos_blur[::step_blur]
    tvec = tvec_blur[::step_blur]

    #on modifie la taille de la PSF en modelisant le motion blur par un agrandissement symetrique 
    sigma_blur = np.sqrt(sigma**2 + 2*R*delta_t*D*1e6 )
    param["sigma"] = sigma_blur

    print(f'sigma : {sigma} et sigma blur : {sigma_blur}')
    pos_mle = struct_fit(images, xv, yv, N, sigma_blur, b, delta_t,pat,amplitude, offset, period_MLE)

    x = pos_mle[:, 0]
    y = pos_mle[:, 1]
    #locvars = np.zeros(len(x))


    err_loc = np.sqrt(crb_loc(N, b, D, delta_t, sigma, p_size,R, F))
    locvars = np.ones(len(x))*err_loc


    locvars = np.where(np.isinf(locvars), 1e6, locvars)

    print('positions x')
    print(x)
    print('locvars')
    print(locvars)

    est_D = MLEfit_D(delta_t, locvars, x, D_initial)[0]
    est_D_MLE_SI = est_D

    print("Estimation D : {}".format(est_D))
    est_D = [est_D]
    #print("Estimation de D : {0:.3g}".format(est_D))

    diff_x = x - pos[:, 0]
    diff_y = y - pos[:, 1]
    error_loc = sum(np.sqrt(diff_x**2+diff_y**2))/nb_step

    print("MSE de localisation : {0:.3g}".format(error_loc))
    error_loc = [error_loc]
    plt.plot(pos[:, 0], pos[:, 1], 'ro-')
    plt.plot(x, y, '--')
    plt.title("MLE SI")
    plt.show()

    filename_D = os.path.join(output_dir, f"out_D_MLE_SI_{traj}_{q}_{D}_{N}_{delta_t}.txt")
    filename_err = os.path.join(output_dir, f"out_err_MLE_SI_{traj}_{q}_{D}_{N}_{delta_t}.txt")



    with open(filename_D, "w") as opfile:
        json.dump(est_D, opfile)

    with open(filename_err, "w") as opfile:
        json.dump(error_loc, opfile)

    return est_D_MLE_SI