import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from vq_vae_model import VQVAE

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = VQVAE().to(device)
model.load_state_dict(torch.load("../model_weights/vqvae_trained.pt", map_location=device))
model.eval()

# Load a few test images
transform = transforms.Compose([
    transforms.Resize(64),
    transforms.CenterCrop(64),
    transforms.ToTensor(),
])
test_dataset = datasets.CIFAR10(root="../data", train=False, download=True, transform=transform)

# Reconstruct 8 images
fig, axes = plt.subplots(2, 8, figsize=(16, 4))
with torch.no_grad():
    for i in range(8):
        img = test_dataset[i][0].unsqueeze(0).to(device)
        recon, _ = model(img)

        # Original
        axes[0, i].imshow(img.squeeze(0).permute(1, 2, 0).cpu())
        axes[0, i].axis("off")
        if i == 0:
            axes[0, i].set_title("Original", fontsize=12)

        # Reconstruction
        axes[1, i].imshow(recon.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu())
        axes[1, i].axis("off")
        if i == 0:
            axes[1, i].set_title("Reconstructed", fontsize=12)

plt.tight_layout()
plt.savefig("../reasults/reconstruction_comparison.png", dpi=150)
plt.show()
print("Saved to reconstruction_comparison.png")
