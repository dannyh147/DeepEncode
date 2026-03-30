import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
from vq_vae_model import VQVAE


# Hyperparameters
batch_size = 32
learning_rate = 1e-3
num_epochs = 20
image_size = 64

# Data pipeline: resize to 64x64 and normalize to [0, 1]
transform = transforms.Compose([
    transforms.Resize(image_size),
    transforms.CenterCrop(image_size),
    transforms.ToTensor(),
])

# --- Choose one of these dataset options ---

# Option A: Load images from a local folder (any folder of .png/.jpg images)
# Expects structure: data_dir/class1/img1.png, data_dir/class2/img2.png ...
# For a flat folder of images, just put them all in one subfolder:
#   ./data/images/img1.png, ./data/images/img2.png, ...
# train_dataset = datasets.ImageFolder(root="../data", transform=transform)

# Option B: Use CIFAR-10 (auto-downloads, 32x32 images upscaled to 64x64)
train_dataset = datasets.CIFAR10(root="../data", train=True, download=True, transform=transform)

# Option C: Use CelebA faces (auto-downloads)
# train_dataset = datasets.CelebA(root="../data", split="train", download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)

# Initialize model and optimizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = VQVAE().to(device)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Training
model.train()
for epoch in range(num_epochs):
    total_recon_loss = 0.0
    total_vq_loss = 0.0
    num_batches = 0

    for images, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=True):
        images = images.to(device)

        optimizer.zero_grad()

        reconstructions, vq_loss = model(images)
        recon_loss = F.mse_loss(reconstructions, images)
        loss = recon_loss + vq_loss

        loss.backward()
        optimizer.step()

        total_recon_loss += recon_loss.item()
        total_vq_loss += vq_loss.item()
        num_batches += 1

    avg_recon = total_recon_loss / num_batches
    avg_vq = total_vq_loss / num_batches
    print(f"Epoch {epoch+1}/{num_epochs} - Recon: {avg_recon:.4f}, VQ: {avg_vq:.4f}, Total: {avg_recon + avg_vq:.4f}")

# Save the trained model
torch.save(model.state_dict(), "../model_weights/vqvae_trained.pt")
print("Model saved to ../model_weights/vqvae_trained.pt")
