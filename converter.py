import numpy as np
import struct
import csv

def convert_images(images_path, labels_path, output_csv):
    # Read labels
    with open(labels_path, 'rb') as f:
        _, num_labels = struct.unpack(">II", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    
    # Read images
    with open(images_path, 'rb') as f:
        _, num, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows*cols)
    
    # Write CSV
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        for i in range(num):
            writer.writerow([labels[i]] + images[i].tolist())

# Example usage
convert_images('t10k-images.idx3-ubyte', 't10k-labels.idx1-ubyte', 'mnist_test.csv')
