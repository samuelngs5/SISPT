import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import re

OUTPUT_DIR = '../output'
METHODS = ['EM-MLE_SI0', 'MLE_SI', '']

FILENAME_PATTERN = re.compile(
    r"out_D_(?P<method>[A-Z\-]+_SI\d+)_(?P<traj>\d+)_(?P<q>[\d.]+)_(?P<D>[\d.]+)_(?P<N>[\d.]+)_(?P<dt>[\d.]+)\.txt"
)

# Lire les estimations de D pour un jeu de paramètres donné
def read_estimations(method, q, D, N, dt):
    values = []
    for traj_num in range(1, 101):
        filename = f"out_D_{method}_{traj_num}_{q}_{D}_{N}_{dt}.txt"
        filepath = os.path.join(OUTPUT_DIR, filename)
        if os.path.isfile(filepath):
            try:
                with open(filepath, 'r') as f:
                    data = json.load(f)
                    value = data[-1] 
                    values.append(value)
            except:
                continue
    return np.array(values)

# Regrouper les fichiers par jeux de paramètres
def group_files_by_parameters():
    param_sets = set()
    for filename in os.listdir(OUTPUT_DIR):
        match = FILENAME_PATTERN.match(filename)
        if match:
            q = float(match.group('q'))
            D = float(match.group('D'))
            N = float(match.group('N'))
            dt = float(match.group('dt'))
            param_sets.add((q, D, N, dt))
    return sorted(param_sets)

# Génération des heatmaps par b
def plot_variance_ratio_heatmaps(method1, method2):
    #assert method1 in METHODS and method2 in METHODS, "Unknown methods"

    param_sets = group_files_by_parameters()
    INCLUDED_N = [50.0, 200.0, 500.0, 1000.0]
    INCLUDED_DT = [0.001, 0.01, 0.03, 0.1, 0.3]

    grouped_by_q = defaultdict(list)
    for q, D, N, dt in param_sets:
        if (INCLUDED_N and N not in INCLUDED_N) or (INCLUDED_DT and dt not in INCLUDED_DT):
            continue
        grouped_by_q[q].append((q, D, N, dt))

    for q, param_list in grouped_by_q.items():
        results = defaultdict(lambda: defaultdict(float))
        for q, D, N, dt in param_list:
            key_x = np.log10(D * dt)
            key_y = N
            est1 = read_estimations(method1, q, D, N, dt)
            est2 = read_estimations(method2, q, D, N, dt)
            if len(est1) > 10 and len(est2) > 10:
                var1 = np.var(est1, ddof=1)
                var2 = np.var(est2, ddof=1)
                if var2 > 0:
                    results[key_y][key_x] = var1 / var2

        if not results:
            print(f"Skipping b = {q} (no valid data)")
            continue

        x_vals = sorted(set(k for d in results.values() for k in d))
        y_vals = sorted(results.keys())
        Z = np.full((len(y_vals), len(x_vals)), np.nan)
        for i, y in enumerate(y_vals):
            for j, x in enumerate(x_vals):
                if x in results[y]:
                    Z[i, j] = results[y][x]

        if np.isnan(Z).all():
            print(f"Skipping b = {q} (empty matrix)")
            continue

        plt.figure(figsize=(10, 6))


        fig, ax = plt.subplots(figsize=(10, 6))
        X, Y = np.meshgrid(x_vals, y_vals)
        contourf = ax.contourf(X, Y, Z, levels=20, cmap="coolwarm")
        contour = ax.contour(X, Y, Z, levels=10, colors='black', linewidths=0.5)
        ax.clabel(contour, inline=True, fontsize=8, fmt="%.2f")
        cbar = fig.colorbar(contourf, ax=ax)
        cbar.set_label(f'Var({method1}) / Var({method2})')

        ax.set_xlabel("log$_{10}$(D × Δt)")
        ax.set_ylabel("N")
        ax.set_title(f"Variance Ratio Heatmap (q = {q}): {method1} vs {method2}")
        plt.tight_layout()
        plt.savefig(f"heatmap_variance_ratio_q{q}.png")
        #plt.show()

    from PIL import Image

    # Regroupement des heatmaps en une seule image horizontale
    all_heatmaps = [f for f in os.listdir('.') if f.startswith('heatmap_variance_ratio_q') and f.endswith('.png')]
    if not all_heatmaps:
        print("❌ Aucune heatmap trouvée pour regroupement.")
        return

    # Tri des fichiers par valeur de q (extrait depuis le nom de fichier)
    
    def extract_q(filename):
        match = re.search(r'q([\d.]+)', filename)
        if match:
            try:
                # Nettoie la chaîne et retire les points en trop en fin de chaîne
                q_str = match.group(1).rstrip('.')
                return float(q_str)
            except ValueError:
                return 0.0
        return 0.0
    all_heatmaps.sort(key=extract_q)

    images = [Image.open(f) for f in all_heatmaps]
    widths, heights = zip(*(img.size for img in images))

    spacing = 30  # espacement horizontal entre les images
    total_width = sum(widths) + spacing * (len(images) - 1)
    max_height = max(heights)

    combined_img = Image.new('RGB', (total_width, max_height), (255, 255, 255))

    x_offset = 0
    for img in images:
        combined_img.paste(img, (x_offset, 0))
        x_offset += img.size[0] + spacing

    combined_img.save("all_heatmaps_variance_ratio.png")
    print("✅ Image combinée enregistrée : all_heatmaps_variance_ratio.png")
    # Supprimer les fichiers individuels après création de l'image finale
    for filename in all_heatmaps:
        try:
            os.remove(filename)
        except Exception as e:
            print(f"Erreur lors de la suppression de {filename} : {e}")
if __name__ == '__main__':
    plot_variance_ratio_heatmaps('EM-MLE_SI0', 'EM-MLE_FI')