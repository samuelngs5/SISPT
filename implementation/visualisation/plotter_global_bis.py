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
METHODS = [ 'EM-MLE_SI',  'EM-MLE_FI']

# Regex pour extraire les paramètres depuis les noms de fichiers
FILENAME_PATTERN = re.compile(r"out_D_(?P<method>FI|SI|MLE_FI|MLE_SI)_(?P<traj>\d+)_(?P<b>[\d.]+)_(?P<D>[\d.]+)_(?P<N>[\d.]+)_(?P<dt>[\d.]+)\.txt")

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
def read_crbs_for_param_set(param, n_traj=100):
    """
    Pour un jeu de paramètres (b, D, N, dt),
    lit les fichiers crb_{traj}_{b}_{D}_{N}_{dt}.txt
    et renvoie deux tableaux numpy : [crb_D_theo], [crb_D_em].
    """
    b, D, N, dt = param
    theo_vals, em_vals = [], []
    for traj in range(1, n_traj + 1):
        fname = f"crb_{traj}_{b}_{D}_{N}_{dt}.txt"
        fpath = os.path.join(OUTPUT_DIR, fname)
        if os.path.isfile(fpath):
            try:
                with open(fpath, 'r') as f:
                    data = json.load(f)
                theo_vals.append(data['crb']['crb_D_theo'])
                em_vals.append( data['crb']['crb_D_em'] )
            except Exception as e:
                print(f"Erreur lecture CRB {fpath}: {e}")
        else:
            print(f"[CRB manquant] {fpath}")
    return np.array(theo_vals), np.array(em_vals)


from collections import defaultdict
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image, ImageDraw, ImageFont

# Définir une liste de couleurs distinctes pour chaque méthode
COLOR_MAP = {
    'EM-MLE_SI': 'tab:pink',
    'MLE_SI': 'tab:green',
    'EM_SI': 'tab:orange',
    'MLE_FI': 'tab:purple',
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


    
        

    


    grouped_by_b = defaultdict(lambda: defaultdict(lambda: defaultdict(tuple)))
    for b, D, N, dt in param_sets:
        grouped_by_b[b][N][(D, dt)] = (b, D, N, dt)

    all_figs = []

    for b, grid_by_N in tqdm(grouped_by_b.items(), desc="Figures par b"):
        partial_figs = []

        for N, grid_dict in grid_by_N.items():
            Ds = sorted(set(D for (D, _) in grid_dict))
            dts = sorted(set(dt for (_, dt) in grid_dict))

            fig, axes = plt.subplots(len(Ds), len(dts), figsize=(5 * len(dts), 5 * len(Ds)))
            if len(Ds) == 1 and len(dts) == 1:
                axes = np.array([[axes]])
            elif len(Ds) == 1:
                axes = np.array([axes])
            elif len(dts) == 1:
                axes = np.array([[ax] for ax in axes])

            fig.suptitle(f"b = {b}, N = {N}", fontsize=20)

            for i, D in enumerate(Ds):
                for j, dt in enumerate(dts):
                    ax = axes[i][j]
                    if (D, dt) in grid_dict:
                        param = grid_dict[(D, dt)]
                        results = read_estimations_for_param_set(param)

                        for method in METHODS:
                            color = COLOR_MAP.get(method, None)
                            estimations = results[method]
                            mean = np.mean(estimations)
                            std = np.std(estimations)
                            ax.errorbar([method], [mean], yerr=[std], fmt='o',
                                        label=method.replace('_', '/'),
                                        color=color, capsize=5)
                            
                        crb_theos, crb_ems = read_crbs_for_param_set(param)
                        if len(crb_theos)>0 and len(crb_ems)>0:
                            theo_mean = np.mean(crb_theos)
                            em_mean  = np.mean(crb_ems[np.isfinite(crb_ems)])
                            D_true = param[1]

                            # bande CRB théorique
                            ax.axhspan(D_true - theo_mean, D_true + theo_mean,
                                    color='gray', alpha=0.3,
                                    label='CRB théorique' if j==0 and i==0 else None)

                            # bande CRB EM
                            ax.axhspan(D_true - em_mean, D_true + em_mean,
                                    color='blue', alpha=0.2,
                                    label='CRB EM' if j==0 and i==0 else None)
                            txt = (
                                    f"±CRB_théo = {theo_mean:.3g}\n"
                                    f"±CRB_EM  = {em_mean:.3g}"
                                )
                            # positionne en haut à droite, un peu décalé
                            ax.text(0.95, 0.95, txt,
                                    transform=ax.transAxes,
                                    ha='left', va='top',
                                    fontsize=8,
                                    bbox=dict(boxstyle='round,pad=0.3', alpha=0.3))
                        # --- 3) ligne de la vraie valeur ---
                        ax.axhline(D_true, color='red', linestyle='--',
                                label='D vraie' if (j==0 and i==0) else None)

                        ax.set_ylabel("Estimations de D")
                        ax.set_title(f"D={D_true}, dt={dt}")
                        ax.legend()
                        ax.axhline(param[1], color='red', linestyle='--')
                        ax.set_ylabel("Estimations de D")
                        ax.set_title(f"D={param[1]}, dt={dt}")
                        ax.legend()
                    else:
                        ax.axis('off')

            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            tmp_file = f"tmp_boxplot_b_{b}_N_{N}.png"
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