"""Simulate a small network from inside MPI processes started by the user.

This is run by ``test_user_launched_mpi`` using ``mpiexec``.
"""

import sys

# mpi4py must be imported before hnn_core, otherwise NEURON does not detect MPI
from mpi4py import MPI

import numpy as np

from hnn_core import MPIBackend, neymotin_2020_model, simulate_dipole
from hnn_core.network_builder import _get_nhosts

net = neymotin_2020_model(add_erp_drives=True, mesh_shape=(3, 3))

with MPIBackend(n_procs=2, mpi_cmd="USER_LAUNCHED_MPI"):
    dpl = simulate_dipole(net, tstop=40, dt=0.025, n_trials=1)[0]

if MPI.COMM_WORLD.Get_rank() == 0:
    np.savez(sys.argv[1], n_hosts=_get_nhosts(), dpl=dpl.data["agg"])
