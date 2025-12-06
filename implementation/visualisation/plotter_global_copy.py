import os
import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import re
from tqdm import tqdm
from collections import defaultdict
from PIL import Image

# Dossier contenant les fichiers output
OUTPUT_DIR = '../output'

# Méthodes à visualiser (sans MLE_FI)
#METHODS = [  'EM-MLE_SI0', 'EM-MLE_SI0.17', 'MLE_SI0', 'MLE_SI0.17']
#METHODS = [  'EM-MLE_SI0', 'EM-MLE_SInew1', 'EM-MLE_SInew2', 'EM-MLE_SInew3','EM-MLE_SInew4','EM-MLE_SInew5', 'MLE_SI0']
METHODS = [  'EM-MLE_SI0', 'EM-MLE_FI']


# Regex pour extraire les paramètres depuis les noms de fichiers
FILENAME_PATTERN = re.compile(
    r"out_D_(?P<method>[A-Z\-]+_SI\d+|FI|SI|MLE_FI|MLE_SI)_(?P<traj>\d+)_(?P<b>[\d.]+)_(?P<D>[\d.]+)_(?P<N>[\d.]+)_(?P<dt>[\d.]+)\.txt"
)


# Regrouper les fichiers par jeux de paramètres
def group_files_by_parameters():
    param_sets = set()
    for filename in os.listdir(OUTPUT_DIR):
        match = FILENAME_PATTERN.match(filename)
        if match:
            b = float(match.group('b'))
            D = float(match.group('D'))
            N = float(match.group('N'))
            dt = float(match.group('dt'))
            param_sets.add((b, D, N, dt))
    return sorted(param_sets)

# Lire les estimations de D pour un jeu de paramètres donné
def read_estimations_for_param_set(param):
    b, D, N, dt = param
    results = {method: [] for method in METHODS}
    for traj_num in range(1, 101):
        for method in METHODS:
            filename = f"out_D_{method}_{traj_num}_{b}_{D}_{N}_{dt}.txt"
            filepath = os.path.join(OUTPUT_DIR, filename)
            if os.path.isfile(filepath):
                try:
                    with open(filepath, 'r') as f:
                        data = json.load(f)
                        value = data[-1] if method in ['FI', 'SI'] else data[0]
                        results[method].append(value)
                except Exception as e:
                    print(f"Erreur de lecture {filepath}: {e}")
            else:
                print(f"Fichier manquant: {filepath}")
    for method in METHODS:
        results[method] = np.array(results[method])
    return results

# Tracer les boxplots sous forme de tableau classé et sauvegarder un seul PNG combiné


from collections import defaultdict
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont

# Définir une liste de couleurs distinctes pour chaque méthode
COLOR_MAP = {
    'EM-MLE_SI0': 'tab:pink',
    
    'MLE_SI0': 'tab:green',
    'EM_SI': 'tab:orange',
    'MLE': 'tab:purple',
    'EM-MLE_FI': 'tab:blue'
}



def plot_all_param_sets_grid():
    param_sets = group_files_by_parameters()

    b_vals = sorted(set(p[0] for p in param_sets))
    D_vals = sorted(set(p[1] for p in param_sets))
    N_vals = sorted(set(p[2] for p in param_sets))
    dt_vals = sorted(set(p[3] for p in param_sets))

    print("Valeurs détectées :")
    print(f"  b  : {b_vals}")
    print(f"  D  : {D_vals}")
    print(f"  N  : {N_vals}")
    print(f"  dt : {dt_vals}")


    
        
    # on veut filter les valeurs des parametres pour l'affichage final
    # ❗ Liste des valeurs autorisées 
    INCLUDED_N = [50.0, 200.0, 1000]     # ou [] pour tout garder
    INCLUDED_DT = [0.001, 0.01, 0.03, 0.1, 0.3] # ou [] pour tout garder
    


    grouped_by_b = defaultdict(lambda: defaultdict(lambda: defaultdict(tuple)))
    for b, D, N, dt in param_sets:
        if (INCLUDED_N and N not in INCLUDED_N) or (INCLUDED_DT and dt not in INCLUDED_DT):
            continue  # on saute les valeurs de N ou dt exclues
        grouped_by_b[b][N][(D, dt)] = (b, D, N, dt)

    all_figs = []

    for b, grid_by_N in tqdm(grouped_by_b.items(), desc="Figures par b"):
        partial_figs = []

        for N, grid_dict in grid_by_N.items():
            fig, ax = plt.subplots(figsize=(8, 6))

            try:
                D_ref = next(iter(grid_dict))
                D_val = D_ref[0]
            except StopIteration:
                continue

            results_per_method = {method: {'dt': [], 'mean': [], 'std': []} for method in METHODS}

            for (D, dt), param in sorted(grid_dict.items(), key=lambda x: x[0][1]):  # tri par dt
                results = read_estimations_for_param_set(param)
                for method in METHODS:
                    estimates = results[method]
                    if len(estimates) == 0:
                        continue
                    results_per_method[method]['dt'].append(dt)
                    results_per_method[method]['mean'].append(np.mean(estimates))
                    results_per_method[method]['std'].append(np.std(estimates))

            for method in METHODS:
                data = results_per_method[method]
                if not data['dt']:
                    continue
                dt = np.array(data['dt'])
                mean = np.array(data['mean'])
                std = np.array(data['std'])
                lower = mean - std
                upper = mean + std
                color = COLOR_MAP.get(method, 'gray')

                # Zone d'incertitude
                ax.fill_between(dt, lower, upper, color=color, alpha=0.2)

                # Moyenne
                ax.plot(dt, mean, color=color, marker='o', label=method.replace('_', '/'))

                # Barres d'écart type pointillées
                ax.plot(dt, lower, color=color, linestyle='dashed', linewidth=1)
                ax.plot(dt, upper, color=color, linestyle='dashed', linewidth=1)
            ax.axhline(D_val, linestyle='--', color='red', label='True D')
            ax.set_xscale('log')
            ax.set_xlabel(r'$\Delta t$')
            ax.set_ylabel('Estimated $D$')
            ax.set_title(f"q = {b}, b = {np.round(108**2*b*N/(2*np.pi*118**2), 3)}, N = {N}")
            ax.legend()
            ax.grid(True, which='both', linestyle=':', linewidth=0.5)

            plt.tight_layout()
            tmp_file = f"tmp_curve_b_{b}_N_{N}.png"
            fig.savefig(tmp_file)
            partial_figs.append(tmp_file)
            plt.close(fig)
        if partial_figs:
            images = [Image.open(f) for f in partial_figs]
            widths, heights = zip(*(img.size for img in images))

            total_height = sum(heights)
            max_width = max(widths)
            combined_img = Image.new('RGB', (max_width, total_height), (255, 255, 255))

            y_offset = 0
            for img in images:
                combined_img.paste(img, (0, y_offset))
                y_offset += img.size[1]

            combined_file = f"combined_boxplots_b_{b}.png"
            combined_img.save(combined_file)
            all_figs.append(combined_file)

            for f in partial_figs:
                os.remove(f)

    if all_figs:
        images = [Image.open(f) for f in all_figs]
        widths, heights = zip(*(img.size for img in images))

        cols = len(set(p[0] for p in param_sets))
        rows = (len(images) + cols - 1) // cols

        max_width = max(widths)
        max_height = max(heights)
        spacing_x = 100
        spacing_y = 20

        final_width = cols * max_width + (cols - 1) * spacing_x
        final_height = rows * max_height + (rows - 1) * spacing_y + 50

        final_img = Image.new('RGB', (final_width, final_height), (255, 255, 255))

        for idx, img in enumerate(images):
            row = idx // cols
            col = idx % cols
            x_offset = col * (max_width + spacing_x)
            y_offset = row * (max_height + spacing_y) + 50
            final_img.paste(img, (x_offset, y_offset))

        draw = ImageDraw.Draw(final_img)
        font = ImageFont.load_default()
        for i, b in enumerate(sorted(set(p[0] for p in param_sets))):
            x = i * (max_width + spacing_x) + max_width // 2
            draw.text((x, 10), f"b = {b}", fill=(0, 0, 0), anchor="mm", font=font)

        final_img.save("all_boxplots_combined_by_b.png")
        print("Image finale enregistrée : all_boxplots_combined_by_b.png")

        for f in all_figs:
            os.remove(f)


if __name__ == '__main__':
    plot_all_param_sets_grid()