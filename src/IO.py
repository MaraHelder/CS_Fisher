import h5py
import os
import json
import numpy as np
import pyccl as ccl

from src.configs import DictAsMember
from src import fisher_matrix


def save_fisher_matrix(fisher, filename, output_dir="."):
    """Save a fisher_matrix object to an HDF5 file."""

    os.makedirs(output_dir, exist_ok=True)

    filepath = os.path.join(output_dir, f"{filename}.h5")

    with h5py.File(filepath, "w") as f:

        # Cosmology and parameter definitions
        f.attrs["cosmo_config"] = json.dumps(fisher.cosmo_config)
        f.attrs["n_points"] = fisher.n_points

        for name in ("cosmo_params", "astro_params", "redshift_params"):
            f.attrs[name] = json.dumps(getattr(fisher, name))

        # Numerical quantities
        for name in ("fisher_matrix", "covariance", "d_C_ell",
                     "data_covariance", "SNR", "z", "dndz", "ell",
                     "sigma_e", "n_bar", "fsky", "Delta_ell"):

            value = getattr(fisher, name)
            if value is not None:
                f.create_dataset(name, data=value)

        # Theoretical C_ells
        cells = f.create_group("C_ell")
        for name, value in fisher.C_ell.items():
            cells.create_dataset(name, data=value)

        # Optional priors
        if hasattr(fisher, "priors"):
            f.attrs["priors"] = json.dumps([
                np.asarray(x).tolist() for x in fisher.priors
            ])

    return filepath


def load_fisher_matrix(filename, input_dir="."):
    """Load a fisher_matrix object from an HDF5 file."""

    filepath = os.path.join(input_dir, f"{filename}.h5")

    with h5py.File(filepath, "r") as f:

        # Create object without calling __init__
        fisher = fisher_matrix.__new__(fisher_matrix)

        # Cosmology and parameter definitions
        fisher.cosmo_config = json.loads(f.attrs["cosmo_config"])
        fisher.cosmo = ccl.Cosmology(**fisher.cosmo_config)
        fisher.n_points = int(f.attrs["n_points"])

        for name in ("cosmo_params", "astro_params", "redshift_params"):
            setattr(fisher, name, json.loads(f.attrs[name]))

        # Numerical quantities
        for name in ("fisher_matrix", "covariance", "d_C_ell",
                     "data_covariance", "SNR", "z", "dndz", "ell",
                     "sigma_e", "n_bar", "fsky", "Delta_ell"):

            setattr(fisher, name, f[name][()] if name in f else None)

        # Theoretical C_ells
        fisher.C_ell = {
            name: f["C_ell"][name][()]
            for name in f["C_ell"]
        }

        # Optional priors
        if "priors" in f.attrs:
            fisher.priors = [
                np.asarray(x) for x in json.loads(f.attrs["priors"])
            ]

        # Reconstruct parameter lists and derived IA attributes
        fisher.construct_parameter_lists()

        fisher.A_IA = fisher.astro_params["fiducial"][
            fisher.astro_params["name"].index("A_IA")
        ]
        fisher.eta = fisher.astro_params["fiducial"][
            fisher.astro_params["name"].index("eta")
        ]

    return fisher




def save_fisher_matrix_validation(config: DictAsMember,
                                  shifts_array: np.ndarray,
                                  validation_array: np.ndarray,
                                  name: str):
    output_dir = config.paths.output.fisher_matrix
    os.makedirs(output_dir, exist_ok=True)

    np.savez(os.path.join(output_dir, f'{config.name}_{name}.npz'),
             shifts=shifts_array, validation=validation_array)

def load_fisher_matrix_validation(config: DictAsMember,
                                  name: str) -> (np.ndarray, np.ndarray):
    data = np.load(os.path.join(config.paths.output.fisher_matrix,
                                f'{config.name}_{name}.npz'))
    return data['shifts'], data['validation']
