import matplotlib.pyplot as plt
import torch


@torch.no_grad()
def interpolate_between_images(
    model,
    img_start,
    img_end,
    device,
    num_intermediate=6,
    start_label="Start",
    end_label="End",
    title="VAE Latent Interpolation",
):
    """
    Plots: [Orig Start] | [Recon Start (t=0.0)] -> [6 steps] -> [Recon End (t=1.0)] | [Orig End]
    """
    model.eval()

    x1 = img_start.unsqueeze(0).to(device)
    x2 = img_end.unsqueeze(0).to(device)

    # Encode both images to their deterministic latent means
    mu1, _ = model.encode(x1)
    mu2, _ = model.encode(x2)

    # Linear interpolation between mu1 and mu2
    alphas = torch.linspace(0.0, 1.0, steps=num_intermediate + 2, device=device)
    z_interp = torch.cat([(1.0 - a) * mu1 + a * mu2 for a in alphas], dim=0)

    # Decode all interpolated latent vectors
    decoded = model.decode(z_interp).cpu().clamp(0.0, 1.0)

    # Display list blueprint
    orig_start_cpu = img_start.cpu().clamp(0.0, 1.0)
    orig_end_cpu = img_end.cpu().clamp(0.0, 1.0)

    total_cols = decoded.size(0) + 2
    fig, axes = plt.subplots(1, total_cols, figsize=(2.3 * total_cols, 2.9))

    # Original start image
    axes[0].imshow(orig_start_cpu.permute(1, 2, 0).numpy())
    axes[0].set_title(f"Orig: {start_label}", fontsize=8.5, fontweight="bold")
    axes[0].axis("off")

    # Decoded sequence
    for i in range(decoded.size(0)):
        col = i + 1
        if i == 0:
            lbl = "Recon Start\n(t=0.00)"
        elif i == decoded.size(0) - 1:
            lbl = "Recon End\n(t=1.00)"
        else:
            lbl = f"Step {i}\n(t={alphas[i]:.2f})"

        axes[col].imshow(decoded[i].permute(1, 2, 0).numpy())
        axes[col].set_title(lbl, fontsize=8)
        axes[col].axis("off")

    # Original end image
    axes[-1].imshow(orig_end_cpu.permute(1, 2, 0).numpy())
    axes[-1].set_title(f"Orig: {end_label}", fontsize=8.5, fontweight="bold")
    axes[-1].axis("off")

    plt.suptitle(title, fontsize=11)
    plt.tight_layout()
    plt.show()