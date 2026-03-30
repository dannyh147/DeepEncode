import zlib
import numpy as np
import torch


def compress_latent_space(model, image):
    model.eval()
    with torch.no_grad():
        # Pass image through encoder
        z = model.encoder(image)
        z = model.pre_vq_conv(z)
        
        # Get the discrete indices from the vector quantizer
        _, _, encoding_indices = model.vq(z)
        
        # Convert indices to a numpy array of 16-bit integers
        indices_np = encoding_indices.cpu().numpy().astype(np.uint16)
        
        # Convert the array to raw bytes
        raw_bytes = indices_np.tobytes()
        
        # Apply Entropy Coding (Zlib/Huffman)
        compressed_data = zlib.compress(raw_bytes, level=9)
        
        print(f"Original latent bytes: {len(raw_bytes)}")
        print(f"Entropy compressed bytes: {len(compressed_data)}")
        
        return compressed_data