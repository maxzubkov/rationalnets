import numpy as np
import sys
import os
import matplotlib.pyplot as plt
import mpld3
import plotly.graph_objs as go
import plotly.io as pio
import logging
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.cm as cm

def generate_lattice(n, dimensions, step_sizes, marker=None, dtype=np.float64):
    """
    Generate a regular lattice.
    
    Parameters:
    - n: int, number of dimensions
    - dimensions: list of int, size of the lattice along each dimension
    - step_sizes: list of float, step size between lattice points along each dimension
    - marker: array-like or None, point to add to each lattice point (for translation)
    - dtype: data-type, desired data-type for array elements (e.g., np.float32, np.float64, np.float16)
    
    Returns:
    - lattice: NumPy array, coordinates of the lattice points with specified dtype
    """

    if len(dimensions) != n or len(step_sizes) != n:
        raise ValueError(f"Length of dimensions ({len(dimensions)}) and step_sizes ({len(step_sizes)}) must be equal to n ({n})")
    
    if marker is not None and len(marker) != n:
        raise ValueError(f"Length of marker ({len(marker)}) must be equal to the number of dimensions ({n})")
    
    # Generate the lattice using NumPy's meshgrid function
    grids = np.meshgrid(*[np.arange(0, dim+step, step, dtype=dtype) for dim, step in zip(dimensions, step_sizes)], indexing='ij')
    
    # Reshape and stack the arrays to create coordinates for all points in the lattice
    lattice = np.vstack([grid.ravel() for grid in grids]).T.astype(dtype)

    # Add the marker to each point, if specified
    if marker is not None:
        lattice += np.array(marker, dtype=dtype)
    
    return lattice

def save_weights(dpn, save_dir, str):
    # Save initial weights
    count = get_file_count(save_dir) // 5
    layer_weights_biases = {}
    for name, param in dpn.named_parameters():
        if 'weight' in name or 'bias' in name:
            layer_name = name.split('.')[0]
            if layer_name not in layer_weights_biases:
                layer_weights_biases[layer_name] = {'weight': None, 'bias': None}   
            if 'weight' in name:
                layer_weights_biases[layer_name]['weight'] = param.data.cpu().numpy()
            elif 'bias' in name:
                layer_weights_biases[layer_name]['bias'] = param.data.cpu().numpy()
    for layer_name, params in layer_weights_biases.items():
        weight = params['weight']
        bias = params['bias']
        if bias is None:
            bias = np.zeros((weight.shape[0],))
        combined = np.column_stack((weight, bias))
        zeros_row = np.zeros((1, combined.shape[1]))
        zeros_row[0, -1] = 1
        combined = np.vstack((combined, zeros_row))
        # Calculate the current count and create a file name
        filename = os.path.join(save_dir, f'{count}_{layer_name}_'+str+'.npy')   
        # Save the matrix
        np.save(filename, combined)

def get_file_count(directory):
    return len([name for name in os.listdir(directory) if os.path.isfile(os.path.join(directory, name))])

import numpy as np
import matplotlib.pyplot as plt

def plot(X, colors, cmap="jet", s=25, alpha=0.8, title=None, save_path=None, dpi=300):
    """
    2D scatter plot with optional save to file.
    """
    X = np.asarray(X)
    colors = np.asarray(colors)

    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("X must have shape (n_samples, 2)")
    if colors.ndim != 1 or colors.shape[0] != X.shape[0]:
        raise ValueError("colors must be 1D with same length as X")

    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(X[:, 0], X[:, 1], c=colors, cmap=cmap, s=s, alpha=alpha)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("loss")

    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    if title:
        ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()

    # save if requested
    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")