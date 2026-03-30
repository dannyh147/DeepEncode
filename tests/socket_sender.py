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

VIDEO_PATH = sys.argv[1] if len(sys.argv) > 1 else "../data/test_video.mp4"
HOST = "127.0.0.1"
PORT = 5555

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = VQVAE().to(device)
weights_path = os.path.join(os.path.dirname(__file__), "..", "model_weights", "vqvae_trained.pt")
model.load_state_dict(torch.load(weights_path, map_location=device))
model.eval()

# Open video
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Error: Could not open video: {VIDEO_PATH}")
    sys.exit(1)

fps = cap.get(cv2.CAP_PROP_FPS) or 30
frame_delay = 1.0 / fps

print(f"Video FPS: {fps:.1f}")
print(f"Waiting for receiver to connect on {HOST}:{PORT}...")

# Set up server socket
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind((HOST, PORT))
server.listen(1)
conn, addr = server.accept()
print(f"Receiver connected from {addr}")

bytes_sent = 0
bytes_sent_last_sec = 0
last_print_time = time.time()
frame_count = 0

with torch.no_grad():
    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            if not ret:
                break

        t_start = time.time()

        # Preprocess
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (100, 100))
        tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        tensor = tensor.unsqueeze(0).to(device)

        # Encode: image -> encoder -> pre_vq_conv -> quantizer -> indices
        z = model.encoder(tensor)
        z = model.pre_vq_conv(z)
        _, _, indices = model.vq(z)
        latent_h, latent_w = z.shape[2], z.shape[3]
        indices = indices.view(latent_h, latent_w)

        indices_np = indices.cpu().numpy().astype(np.uint16)
        indices_bytes = indices_np.tobytes()

        # Send: header (latent_h, latent_w, data_len) + data
        header = struct.pack("!III", latent_h, latent_w, len(indices_bytes))
        try:
            conn.sendall(header + indices_bytes)
        except BrokenPipeError:
            print("Receiver disconnected")
            break

        sent_this_frame = len(header) + len(indices_bytes)
        bytes_sent += sent_this_frame
        bytes_sent_last_sec += sent_this_frame
        frame_count += 1

        # Print stats every second
        now = time.time()
        if now - last_print_time >= 1.0:
            kb_per_sec = bytes_sent_last_sec / 1024
            print(f"Frames: {frame_count} | This second: {kb_per_sec:.1f} KB/s | Total sent: {bytes_sent / 1024:.1f} KB")
            bytes_sent_last_sec = 0
            last_print_time = now

        # Maintain video frame rate
        elapsed = time.time() - t_start
        if elapsed < frame_delay:
            time.sleep(frame_delay - elapsed)

cap.release()
conn.close()
server.close()
print(f"Done. Total sent: {bytes_sent / 1024:.1f} KB over {frame_count} frames")
