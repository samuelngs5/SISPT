import os
import argparse
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import json

# Dossier contenant les fichiers output
OUTPUT_DIR = '../output'

# Méthodes à visualiser
METHODS = ['FI', 'SI', 'MLE_FI', 'MLE_SI']

# Fonction pour lire les estimations de D pour chaque méthode sur 100 trajectoires

def read_estimations_all_trajectories(b, D, N, dt, n_trajectories=100):
    results = {method: [] for method in METHODS}
    for traj_num in range(1, n_trajectories + 1):
        for method in METHODS:
            filename = f"out_D_{method}_{traj_num}_{b}_{D}_{N}_{dt}.txt"
            filepath = os.path.join(OUTPUT_DIR, filename)
            if os.path.isfile(filepath):
                try:
                    with open(filepath, 'r') as fichier:
                        data = json.load(fichier)
                        if method in ['FI', 'SI']:
                            value = data[-1]  # Dernière valeur pour EM
                        else:
                            value = data[0]   # Valeur unique pour MLE
                        results[method].append(value)
                except Exception as e:
                    print(f"Erreur lors de la lecture de {filepath} : {e}")
            else:
                print(f"Fichier non trouvé : {filepath}")
    # Convertir en tableaux numpy
    for method in METHODS:
        results[method] = np.array(results[method])
    return results

# Fonction pour tracer le boxplot
def plot_estimations(results, true_D, b, D, N, dt):
    data = []
    labels = []
    colors = ['pink', 'lightblue', 'lightgreen', 'steelblue']

    for method in METHODS:
        data.append(results[method])
        labels.append(method.replace('_', '/'))

    plt.figure(figsize=(10, 6))
    bplot = plt.boxplot(data, labels=labels, patch_artist=True)

    for patch, color in zip(bplot['boxes'], colors):
        patch.set_facecolor(color)

    plt.axhline(true_D, color='red', linestyle='--')
    plt.title(f"Paramètres : b = {b}, D = {D}, N = {N}, dt = {dt}")
    plt.ylabel("Estimations de D")
    plt.show()

# Point d'entrée ligne de commande pour récupérer les paramètres
def main():
    parser = argparse.ArgumentParser(description="Visualisation des estimations de D sur plusieurs trajectoires")
    parser.add_argument('--b', type=float, required=True, help='Valeur de b')
    parser.add_argument('--D', type=float, required=True, help='Valeur de D')
    parser.add_argument('--N', type=float, required=True, help='Nombre de points')
    parser.add_argument('--dt', type=float, required=True, help='Pas de temps')

    args = parser.parse_args()

    results = read_estimations_all_trajectories(args.b, args.D, args.N, args.dt)
    plot_estimations(results, args.D, args.b, args.D, args.N, args.dt)

if __name__ == '__main__':
    main()