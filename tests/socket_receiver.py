import sys
import os
import socket
import struct
import time

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "model_code"))

import cv2
import torch
import numpy as np
from vq_vae_model import VQVAE

HOST = "127.0.0.1"
PORT = 5555

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = VQVAE().to(device)
weights_path = os.path.join(os.path.dirname(__file__), "..", "model_weights", "vqvae_trained.pt")
model.load_state_dict(torch.load(weights_path, map_location=device))
model.eval()


def recv_exact(sock, n):
    """Receive exactly n bytes from socket."""
    data = b""
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            return None
        data += chunk
    return data


print(f"Connecting to sender at {HOST}:{PORT}...")
conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
conn.connect((HOST, PORT))
print("Connected!")

bytes_received = 0
bytes_received_last_sec = 0
last_print_time = time.time()
frame_count = 0

with torch.no_grad():
    while True:
        # Receive header
        header = recv_exact(conn, 12)
        if header is None:
            print("Sender disconnected")
            break

        latent_h, latent_w, data_len = struct.unpack("!III", header)

        # Receive indices data
        indices_bytes = recv_exact(conn, data_len)
        if indices_bytes is None:
            print("Sender disconnected")
            break

        received_this_frame = 12 + data_len
        bytes_received += received_this_frame
        bytes_received_last_sec += received_this_frame
        frame_count += 1

        # Decode: indices -> codebook lookup -> decoder -> image
        indices_np = np.frombuffer(indices_bytes, dtype=np.uint16).reshape(latent_h, latent_w)
        flat_indices = torch.from_numpy(indices_np.astype(np.int64)).view(-1).to(device)

        quantized = model.vq._embedding(flat_indices)
        quantized = quantized.view(1, latent_h, latent_w, -1)
        quantized = quantized.permute(0, 3, 1, 2).contiguous()
        recon = model.decoder(quantized)

        # Post-process
        out = recon.squeeze(0).permute(1, 2, 0).cpu().numpy()
        out = (out * 255).clip(0, 255).astype(np.uint8)
        out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

        cv2.imshow("VQ-VAE Receiver", out)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # Print stats every second
        now = time.time()
        if now - last_print_time >= 1.0:
            kb_per_sec = bytes_received_last_sec / 1024
            print(f"Frames: {frame_count} | This second: {kb_per_sec:.1f} KB/s | Total received: {bytes_received / 1024:.1f} KB")
            bytes_received_last_sec = 0
            last_print_time = now

conn.close()
cv2.destroyAllWindows()
print(f"Done. Total received: {bytes_received / 1024:.1f} KB over {frame_count} frames")
