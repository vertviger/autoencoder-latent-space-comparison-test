import time 
import matplotlib.pyplot as plt
import torch 
import torch.nn as nn 
import random

def evaluate_and_visualize_reconstr(
        model, 
        test_loader, 
        test_dataset, 
        hardware, 
        num_classes_to_show = 6, 
        samples_per_class = 1, 
        random_classes = True,
        model_name = "ConvAutoEncoder"
):
    start_time = time.perf_counter()
    model.eval()
    criterion = nn.MSELoss(reduction="sum")
    total_squared_error = 0.0
    total_elements = 0

    available_classes = sorted({lbl for _, lbl in test_dataset.samples})
    n_select = min(num_classes_to_show, len(test_dataset.classes)) 

    if random_classes:
        selected_classes = sorted(random.sample(available_classes, n_select))
    else:
        selected_classes = available_classes[:n_select]
    collected = {c: [] for c in selected_classes}

    with torch.no_grad():
        for images, labels in test_loader: 
            images = images.to(hardware)
            recon, _z = model(images)
            total_squared_error += criterion(recon, images).item()
            total_elements += images.numel()

            for img, lbl in zip(images, labels):
                c = lbl.item()
                if c in collected and (len(collected[c]) < samples_per_class):
                    collected[c].append(img.cpu())
    test_mse = total_squared_error / total_elements
    elapsed_time = time.perf_counter() - start_time
    print(f"Test finished in {elapsed_time:.2f} sec | Test MSE Loss: {test_mse:.4f}")

    # visualization
    plot_items = []
    for c in selected_classes: 
        for img_tensor in collected[c]:
            plot_items.append((c, img_tensor))

    if not plot_items:
        print("No test samples to display")
        return

    originals_batch = torch.stack([item[1] for item in plot_items]).to(hardware)
    with torch.no_grad():
        recons_batch, _z = model(originals_batch)
    recons_batch = recons_batch.cpu()

    n_cols = len(plot_items)
    fig, axes = plt.subplots(2, n_cols, figsize=(3.2*n_cols, 6.2))
    if n_cols == 1:
        axes = axes.reshape(2, 1)
    for col_idx, (class_idx, orig_img) in enumerate(plot_items):
        class_name = test_dataset.classes[class_idx]
        recon_img = recons_batch[col_idx].clamp(0.0, 1.0)
        sample_mse = nn.functional.mse_loss(recon_img, orig_img).item()
        axes[0, col_idx].imshow(orig_img.permute(1, 2, 0).numpy())
        axes[0, col_idx].set_title(f"{class_name}\nOriginal", fontsize=9)
        axes[0, col_idx].axis("off")

        axes[1, col_idx].imshow(recon_img.permute(1, 2, 0).numpy())
        axes[1, col_idx].set_title(f"Reconstructed (MSE: {sample_mse:.4f})", fontsize=9)
        axes[1, col_idx].axis("off")

    plt.suptitle(
        f"{model_name} - Original vs. Reconstructed ({len(selected_classes)} Classes, Test MSE: {test_mse:.4f})",
        fontsize = 11,
    )
    plt.tight_layout()
    plt.show()