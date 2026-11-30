import torch
import torchvision
import torchvision.transforms as transforms
import os
from torch.utils.data import DataLoader
import torch.nn as nn 
from torch import optim
import time
import torch.nn.functional as Functional

from show_vae_transition import interpolate_between_images
from test_and_visualize_model import evaluate_and_visualize_reconstr
from visualize_latent_space import visualize_latent_space_2d

# CNN class
class VarAutoEncoder(nn.Module):
    def __init__(self, latent_dim = 64, in_channels = 3):
        super().__init__()
        self.latent_dim = latent_dim
        # encoder
        self.encoder_cnn = nn.Sequential(
            # Layer 1 3 -> 64 | 224 -> 112
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Layer 2 64 -> 128 | 112 -> 56
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Layer 3 128 -> 256 | 56 -> 28
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Layer 4 256 -> 512 | 28 -> 14
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
            # Output dimensions 512 x 14 x 14
        )
        # compressing to latent_dim
        self.flatten_dim = 512*14*14
        self.enc_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_dim, 512),
            nn.ReLU(inplace = True),
        )
        self.fc_mu = nn.Linear(512, latent_dim)
        self.fc_logvar = nn.Linear(512, latent_dim)
        # expand from latent_dim
        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.flatten_dim),
            nn.ReLU(inplace=True)
        )
        # decoder
        self.decoder_cnn = nn.Sequential(
            # 14 -> 28
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # 28 -> 56
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # 56 -> 112
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # 112 -> 224
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
    # encode method 
    def encode(self, x):
        h = self.enc_fc(self.encoder_cnn(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        logvar = torch.clamp(self.fc_logvar(h), min=-10.0, max=10.0)
        return mu, logvar
    def reparametrize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5*logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu
    # decode method 
    def decode(self, z):
        h = self.from_latent(z)
        h = h.view(-1, 512, 14, 14)
        return self.decoder_cnn(h)
    # forward method
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparametrize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z
    # sample latent vectors from N(0, I) and decode to images
    def sample(self, num_samples, device):
        z = torch.randn(num_samples, self.latent_dim, device=device)
        with torch.no_grad():
            return self.decode(z)

def vae_loss(recon, images, mu, logvar, beta = 1e-3):
    recon_loss = Functional.mse_loss(recon, images, reduction="mean")
    kl_per_sample = -0.5 * torch.sum(1.0+logvar-mu.pow(2)-logvar.exp(), dim=1)
    kl_loss = kl_per_sample.mean()
    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss

if __name__ == '__main__':

    # used hardware check
    hardware = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training using: {hardware}")
    # images transformations
    transform_tran_img = transforms.Compose([
        transforms.Resize((224, 224)), 
        transforms.ToTensor(),
    ])

    transform_valid_img = transforms.Compose([
        transforms.Resize((224, 224)), 
        transforms.ToTensor(),
    ])

    dataset_dir = "./dataset"
    train_dataset = torchvision.datasets.ImageFolder(os.path.join(dataset_dir, "train"), transform = transform_tran_img)
    valid_dataset = torchvision.datasets.ImageFolder(os.path.join(dataset_dir, "valid"), transform= transform_valid_img)
    test_dataset = torchvision.datasets.ImageFolder(os.path.join(dataset_dir, "test"), transform= transform_valid_img)
    
    train_loader = DataLoader(train_dataset, 
                                batch_size = 32, 
                                shuffle = True, 
                                num_workers=8, 
                                pin_memory=True,
                                persistent_workers=True)

    valid_loader = DataLoader(valid_dataset, 
                                batch_size=32, 
                                shuffle = False, 
                                num_workers=2, 
                                pin_memory=True,
                                persistent_workers=True)

    test_loader = DataLoader(test_dataset, 
                                batch_size=64, 
                                shuffle = False, 
                                num_workers=0, 
                                pin_memory=True)

    class_count = len(train_dataset.classes)
    print(f"Number of classes {class_count}: {train_dataset.classes}")

    latent_dim = 16
    beta = 1e-4
    weigths_path = f"best_VAE_{latent_dim}_weights.pth"

    model = VarAutoEncoder(latent_dim=latent_dim).to(hardware)
    optimizer = optim.AdamW(model.parameters(), lr = 3e-4, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=8, factor=0.2)
    # let the user choose whether to retrain the model or just run test case
    choice = input("Select Y for training, N for test (Y/N): ").strip().upper()
    # Training and Test selected
    if choice == 'Y':
        start_time = time.perf_counter()
        
        # save best loss values for best weights update 
        best_val_loss = float('inf')
        if os.path.exists(weigths_path):
            checkpoint = torch.load(weigths_path, map_location=hardware)
            if isinstance(checkpoint, dict) and 'best_val_loss' in checkpoint:
                best_val_loss = checkpoint['best_val_loss']
                print("best validation loss was found from old runs")

        print("Starting training/validation phase")
        # training setup
        number_epochs = 100
        for epoch in range(number_epochs):
            model.train()
            running_loss = 0.0
            running_recon_loss = 0.0
            running_kl_loss = 0.0
            for images, _labels in train_loader:
                images = images.to(hardware)
                optimizer.zero_grad()
                recon, mu, logvar, _z = model(images)
                loss, recon_loss, kl_loss = vae_loss(recon, images, mu, logvar, beta=beta)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) #clipping gradient so no nan loss values occur
                optimizer.step()
                running_loss+=loss.item()
                running_recon_loss+=recon_loss.item()
                running_kl_loss+=kl_loss.item()

            # validation loop
            model.eval()
            running_val_loss = 0.0
            running_val_recon_loss = 0.0
            running_val_kl_loss = 0.0
            with torch.no_grad():
                for images, _labels in valid_loader:
                    images = images.to(hardware)
                    recon, mu, logvar, _z = model(images)
                    loss, recon_loss, kl_loss = vae_loss(recon, images, mu, logvar, beta=beta)
                    running_val_loss += loss.item()
                    running_val_recon_loss+=recon_loss.item()
                    running_val_kl_loss+=kl_loss.item()
                avg_val_loss = running_val_loss/len(valid_loader)
                avg_val_recon_loss = running_val_recon_loss/len(valid_loader)
                avg_val_kl_loss = running_val_kl_loss/len(valid_loader)
                scheduler.step(avg_val_loss)
                print(f"| Epoch {epoch}/{number_epochs} | Validation loss: {avg_val_loss:.4f} | Best Validation loss: {best_val_loss:.4f} |")
            # saving weights if the loss is better than saved
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                checkpoint = {
                    'model_state_dict': model.state_dict(),
                    'best_val_loss': best_val_loss
                }
                torch.save(checkpoint, weigths_path)
                print("Saved weights were updated due to lower loss value")

        # time taken showcase
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        print(f"Training took {elapsed_time:.2f} seconds")
    
    # Test only selected
    elif choice == 'N':
        print("Starting test phase")
        if os.path.exists(weigths_path):
            checkpoint = torch.load(weigths_path, map_location=hardware)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
                print("Loaded saved weights")
        else:
            raise FileNotFoundError("No weights found, you must train model first!")
    else: 
        raise ValueError("Invalid selection!")

    # test phase
    latent_points, latent_stds, all_labels = evaluate_and_visualize_reconstr(model=model, test_loader=test_loader, test_dataset=test_dataset, hardware=hardware, num_classes_to_show=6, samples_per_class=1, num_generated_samples=6, model_name="Variational Auto Encoder")
    visualize_latent_space_2d(latent_points, latent_stds, all_labels, model_name="Variational Auto Encoder") 

    idx_a = 0
    idx_b = len(test_dataset) - 1
    
    img_a, lbl_a = test_dataset[idx_a]
    img_b, lbl_b = test_dataset[idx_b]
    
    interpolate_between_images(
        model=model,
        img_start=img_a,
        img_end=img_b,
        device=hardware,
        num_intermediate=6,
        start_label=test_dataset.classes[lbl_a],
        end_label=test_dataset.classes[lbl_b],
        title=f"VAE (dim={latent_dim}) Latent Interpolation",
    )