import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "model_code"))

import cv2
import torch
import numpy as np
from vq_vae_model import VQVAE
# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = VQVAE().to(device)
weights_path = os.path.join(os.path.dirname(__file__), "..", "model_weights", "vqvae_trained.pt")
model.load_state_dict(torch.load(weights_path, map_location=device))
model.eval()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
if not cap.isOpened():
    print("Error: Could not open webcam")
    sys.exit(1)

print("Press 'q' to quit")

with torch.no_grad():
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess: BGR -> RGB, resize to 640x480, normalize to [0,1]
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (640, 480))
        tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        tensor = tensor.unsqueeze(0).to(device)

        # Reconstruct
        recon, _ = model(tensor)

        # Post-process reconstruction
        out = recon.squeeze(0).permute(1, 2, 0).cpu().numpy()
        out = (out * 255).clip(0, 255).astype(np.uint8)
        out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

        # Display side by side at 640x480
        original_display = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        # Side by side
        combined = np.hstack([original_display, out])
        cv2.putText(combined, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(combined, "Reconstructed", (650, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("VQ-VAE Webcam Test", combined)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
