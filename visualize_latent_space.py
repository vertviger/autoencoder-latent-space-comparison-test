import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

def visualize_latent_space_2d(latent_points, latent_stds, all_labels, model_name = "Model"):
    z_all = np.concatenate(latent_points, axis = 0)
    y_all = np.concatenate(all_labels, axis = 0)
    if z_all.shape[0] >= 2 and z_all.shape[1] >= 2:
        coords = PCA(n_components = 2).fit_transform(z_all)
        fig_lat, ax_lat = plt.subplots(figsize = (7, 5))
        ax_lat.scatter(
            coords[:, 0],
            coords[:, 1],
            c = y_all,
            cmap="tab20",
            s=40, 
            edgecolors="k",
            linewidths=0.4
        )
        if len(latent_stds) > 0:
            stds = np.concatenate(latent_stds, axis = 0).mean(axis=1)
            scale = np.std(coords) / max(np.std(z_all), 1e-6)
            for (x, y), r in zip(coords, stds*scale):
                ax_lat.add_patch(
                    Ellipse((x, y), width = 2*r, height = 2*r, color="gray", alpha=0.025)
                )
        ax_lat.set_title(f"{model_name} - 2D latent space")
        ax_lat.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()