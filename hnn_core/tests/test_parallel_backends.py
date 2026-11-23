from pathlib import Path
from os import environ
import io
import itertools
from contextlib import redirect_stdout
from threading import Thread, Event
from time import sleep
from urllib.request import urlretrieve

import numpy as np
from numpy import loadtxt
from numpy.testing import assert_array_equal, assert_allclose, assert_raises

import pytest

from hnn_core import (
    MPIBackend,
    neymotin_2020_model,
    read_spikes,
)
from hnn_core.dipole import simulate_dipole
from hnn_core.parallel_backends import (
    requires_mpi4py,
    requires_psutil,
    _determine_cores_hwthreading,
)
from hnn_core.network_builder import NetworkBuilder


def _terminate_mpibackend(event, backend):
    # wait for run_subprocess to start MPI proc and put handle on queue
    proc = backend.proc_queue.get()
    # put the proc back in the queue. used by backend.terminate()
    backend.proc_queue.put(proc)

    # give the process a little time to startup
    sleep(0.1)

    # run terminate until it is successful
    while not event.is_set():
        backend.terminate()
        sleep(0.01)


@pytest.mark.parametrize(
    "fix_net_model", ["fix_net_neymotin_2020", "fix_net_duecker_ET"]
)
def test_gid_assignment(fix_net_model, request):
    """Test that gids are assigned without overlap across ranks"""
    net_model = request.getfixturevalue(fix_net_model)
    net, net_customizations = net_model()
    inh_name_suffix = net_customizations["inh_name_suffix"]
    weights_ampa = {
        f"L2_{inh_name_suffix}": 1.0,
        "L2_pyramidal": 2.0,
        "L5_pyramidal": 3.0,
    }
    syn_delays = {
        f"L2_{inh_name_suffix}": 0.1,
        "L2_pyramidal": 0.2,
        "L5_pyramidal": 0.3,
    }

    net.add_bursty_drive(
        "bursty_dist",
        location="distal",
        burst_rate=10,
        weights_ampa=weights_ampa,
        synaptic_delays=syn_delays,
        cell_specific=False,
        n_drive_cells=5,
    )
    net.add_evoked_drive(
        "evoked_prox",
        mu=1.0,
        sigma=1.0,
        numspikes=1,
        weights_ampa=weights_ampa,
        location="proximal",
        synaptic_delays=syn_delays,
        cell_specific=True,
        n_drive_cells="n_cells",
    )
    net._instantiate_drives(tstop=20, n_trials=2)

    all_gids = list()
    for type_range in net.gid_ranges.values():
        all_gids.extend(list(type_range))
    all_gids.sort()

    n_hosts = 3
    all_gids_instantiated = list()
    for rank in range(n_hosts):
        net_builder = NetworkBuilder(net)
        net_builder._gid_list = list()
        net_builder._gid_assign(rank=rank, n_hosts=n_hosts)
        all_gids_instantiated.extend(net_builder._gid_list)
    all_gids_instantiated.sort()
    assert all_gids_instantiated == sorted(set(all_gids_instantiated))
    assert all_gids == all_gids_instantiated


# The purpose of this incremental mark is to avoid running the full length
# simulation when there are failures in previous (faster) tests. When a test
# in the sequence fails, all subsequent tests will be marked "xfailed" rather
# than skipped.
@pytest.mark.incremental
@pytest.mark.uses_mpi
class TestParallelBackends:
    dpls_reduced_mpi = None
    dpls_reduced_default = None
    dpls_reduced_joblib = None

    def test_run_default(self, fix_net_neymotin_2020, fix_run_simulation):
        """Test consistency between default backend simulation and master"""
        global dpls_reduced_default
        net, _ = fix_net_neymotin_2020(add_drives_from_params=True, reduced=True)
        dpls_reduced_default = fix_run_simulation(net, tstop=40, backend=None)
        # test consistency across all parallel backends for multiple trials
        assert_raises(
            AssertionError,
            assert_array_equal,
            dpls_reduced_default[0].data["agg"],
            dpls_reduced_default[1].data["agg"],
        )

    def test_run_joblibbackend(self, fix_net_neymotin_2020, fix_run_simulation):
        """Test consistency between joblib backend simulation with master"""
        global dpls_reduced_default, dpls_reduced_joblib

        net, _ = fix_net_neymotin_2020(add_drives_from_params=True, reduced=True)
        dpls_reduced_joblib = fix_run_simulation(
            net, tstop=40, backend="joblib", n_jobs=2
        )

        for trial_idx in range(len(dpls_reduced_default)):
            assert_array_equal(
                dpls_reduced_default[trial_idx].data["agg"],
                dpls_reduced_joblib[trial_idx].data["agg"],
            )

    @requires_mpi4py
    @requires_psutil
    @pytest.mark.parametrize("sensible_default", [False, True])
    def test_detect_cores(self, sensible_default):
        """Test that multiple cores can be detected"""
        [detected_cores_nohw, detected_hwthreading] = _determine_cores_hwthreading(
            use_hwthreading_if_found=False, sensible_default_cores=sensible_default
        )
        assert detected_cores_nohw > 1
        assert isinstance(detected_hwthreading, bool)

        [detected_cores_yeshw, detected_hwthreading] = _determine_cores_hwthreading(
            use_hwthreading_if_found=True, sensible_default_cores=sensible_default
        )
        assert detected_cores_yeshw > 1
        assert isinstance(detected_hwthreading, bool)

        assert detected_cores_yeshw >= detected_cores_nohw

    @requires_mpi4py
    @requires_psutil
    def test_mpi_nprocs(self):
        """Test that MPIBackend can use more than 1 processor"""
        # if only 1 processor is available, then MPIBackend tests will not
        # be valid
        with MPIBackend(n_procs=None) as backend:  # Use all available cores
            assert backend.n_procs > 1

    @requires_mpi4py
    @requires_psutil
    def test_run_mpibackend(self, fix_net_neymotin_2020, fix_run_simulation):
        """Test running a MPIBackend on reduced model"""
        global dpls_reduced_default, dpls_reduced_mpi
        net, _ = fix_net_neymotin_2020(add_drives_from_params=True, reduced=True)
        # Use all available cores
        dpls_reduced_mpi = fix_run_simulation(net, tstop=40, backend="mpi")
        for trial_idx in range(len(dpls_reduced_default)):
            # account for rounding error incured during MPI parallelization
            assert_allclose(
                dpls_reduced_default[trial_idx].data["agg"],
                dpls_reduced_mpi[trial_idx].data["agg"],
                rtol=0,
                atol=1e-14,
            )

    @requires_mpi4py
    @requires_psutil
    def test_terminate_mpibackend(self, fix_net_neymotin_2020):
        """Test terminating MPIBackend from thread"""
        net, _ = fix_net_neymotin_2020(add_drives_from_params=True, reduced=True)
        with MPIBackend(n_procs=None) as backend:  # Use all available cores
            event = Event()
            # start background thread that will kill all MPIBackends
            # until event.set()
            kill_t = Thread(target=_terminate_mpibackend, args=(event, backend))
            # make thread a daemon in case we throw an exception
            # and don't run event.set() so that py.test will
            # not hang before exiting
            kill_t.daemon = True
            kill_t.start()

            with pytest.warns(UserWarning) as record:
                with pytest.raises(
                    RuntimeError, match="MPI simulation failed. Return code: 1"
                ):
                    simulate_dipole(net, tstop=40, n_trials=2)

            event.set()
        expected_string = "Child process failed unexpectedly"
        assert expected_string in record[0].message.args[0]

    @requires_mpi4py
    @requires_psutil
    @pytest.mark.parametrize("use_hwthreading_if_found", [True, False])
    def test_run_mpibackend_oversubscribed(
        self, use_hwthreading_if_found, fix_default_params
    ):
        """Test running MPIBackend with oversubscribed number of procs"""
        params = fix_default_params
        params.update(
            {"t_evprox_1": 5, "t_evdist_1": 10, "t_evprox_2": 20, "N_trials": 2}
        )
        net = neymotin_2020_model(
            params, add_drives_from_params=True, mesh_shape=(3, 3)
        )

        # Fail state: try running with more procs than cells in the network
        # (will probably oversubscribe too)
        too_many_procs = net._n_cells + 1

        with pytest.raises(
            ValueError, match=("More MPI processes were assigned than there are cells")
        ):
            with MPIBackend(n_procs=too_many_procs) as backend:
                simulate_dipole(net, tstop=40)

        # Force oversubscription and make sure there are always enough cells in
        # the network
        [detected_cores, detected_hwthreading] = _determine_cores_hwthreading(
            use_hwthreading_if_found=use_hwthreading_if_found,
            sensible_default_cores=False,
        )

        oversubscribed_procs = detected_cores + 1
        n_grid_1d = int(np.ceil(np.sqrt(oversubscribed_procs)))
        params.update(
            {"t_evprox_1": 5, "t_evdist_1": 10, "t_evprox_2": 20, "N_trials": 2}
        )
        net = neymotin_2020_model(
            params, add_drives_from_params=True, mesh_shape=(n_grid_1d, n_grid_1d)
        )

        # Case 1 (default): Check that oversubscription turns on if needed, and
        # provides a warning
        override_oversubscribe_option = None
        with pytest.warns(
            UserWarning,
            match=(
                "Number of requested MPI processes exceeds "
                "available cores. Enabling MPI "
                "oversubscription automatically."
            ),
        ):
            with MPIBackend(
                n_procs=oversubscribed_procs,
                use_hwthreading_if_found=use_hwthreading_if_found,
                override_oversubscribe_option=override_oversubscribe_option,
            ) as backend:
                assert backend.n_procs == oversubscribed_procs
                assert "--oversubscribe" in " ".join(backend.mpi_cmd)
                simulate_dipole(net, tstop=40)

        # Case 2: Check that '--oversubscribe' option is passed if
        # oversubscription is forced on. No simulation is run in this case
        # since MacOS CI runners randomly (but not always) fail to run in the
        # following case, even though the same simulation succeeds in Case 1
        # above. This is probably due to MPI instability with the MacOS CI
        # runners (see #992 for an example).
        override_oversubscribe_option = True
        with MPIBackend(
            n_procs=oversubscribed_procs,
            use_hwthreading_if_found=use_hwthreading_if_found,
            override_oversubscribe_option=override_oversubscribe_option,
        ) as backend:
            assert "--oversubscribe" in " ".join(backend.mpi_cmd)

        # Case 3: Check that the simulation fails if oversubscribe is forced
        # off
        override_oversubscribe_option = False
        with MPIBackend(
            n_procs=oversubscribed_procs,
            use_hwthreading_if_found=use_hwthreading_if_found,
            override_oversubscribe_option=override_oversubscribe_option,
        ) as backend:
            assert "--oversubscribe" not in " ".join(backend.mpi_cmd)
            with pytest.raises(
                RuntimeError, match="MPI simulation failed. Return code: 1"
            ):
                simulate_dipole(net, tstop=40)

    @requires_mpi4py
    @requires_psutil
    @pytest.mark.parametrize(
        "use_hwthreading_if_found,sensible_default_cores,override_oversubscribe_option",
        [
            x
            for x in itertools.product(
                [True, False], [True, False], [None, True, False]
            )
        ],
    )
    def test_run_mpibackend_hwthreading(
        self,
        use_hwthreading_if_found,
        sensible_default_cores,
        override_oversubscribe_option,
        fix_net_neymotin_2020,
    ):
        """Test running MPIBackend with oversubscribed number of procs"""
        net, _ = fix_net_neymotin_2020(add_drives_from_params=True, reduced=True)

        n_procs = 2
        # Test that the network runs at all
        with MPIBackend(n_procs=n_procs) as backend:
            simulate_dipole(net, tstop=40, n_trials=2)

        [_, detected_hwthreading] = _determine_cores_hwthreading(
            use_hwthreading_if_found=use_hwthreading_if_found,
            sensible_default_cores=sensible_default_cores,
        )

        # Case 1 (default): Check that hwthreading turns on if needed
        override_hwthreading_option = None

        # Possibly needed to prevent MPIBackend failures to exit processes
        del net
        net, _ = fix_net_neymotin_2020(add_drives_from_params=True, reduced=True)

        with MPIBackend(
            n_procs=n_procs,
            use_hwthreading_if_found=use_hwthreading_if_found,
            sensible_default_cores=sensible_default_cores,
            override_oversubscribe_option=override_oversubscribe_option,
            override_hwthreading_option=override_hwthreading_option,
        ) as backend:
            if detected_hwthreading:
                assert "--use-hwthread-cpus" in " ".join(backend.mpi_cmd)
            simulate_dipole(net, tstop=40, n_trials=2)

        # Case 2: Check that hwthreading turns on if forced. Note that the
        # simulation should NOT be run in this case, since the underlying
        # hardware will NOT necessarily have hardware-threading available.
        override_hwthreading_option = True
        with MPIBackend(
            n_procs=n_procs,
            use_hwthreading_if_found=use_hwthreading_if_found,
            sensible_default_cores=sensible_default_cores,
            override_oversubscribe_option=override_oversubscribe_option,
            override_hwthreading_option=override_hwthreading_option,
        ) as backend:
            assert "--use-hwthread-cpus" in " ".join(backend.mpi_cmd)

        # Case 3: Check that hwthreading turns off if forced off.
        override_hwthreading_option = False

        # Possibly needed to prevent MPIBackend failures to exit processes
        del net
        net, _ = fix_net_neymotin_2020(add_drives_from_params=True, reduced=True)

        with MPIBackend(
            n_procs=n_procs,
            use_hwthreading_if_found=use_hwthreading_if_found,
            sensible_default_cores=sensible_default_cores,
            override_oversubscribe_option=override_oversubscribe_option,
            override_hwthreading_option=override_hwthreading_option,
        ) as backend:
            assert "--use-hwthread-cpus" not in " ".join(backend.mpi_cmd)
            simulate_dipole(net, tstop=40, n_trials=2)

    @pytest.mark.parametrize("backend", ["mpi", "joblib"])
    def test_compare_hnn_core(
        self, fix_net_neymotin_2020, fix_run_simulation, backend, n_jobs=1
    ):
        """Test hnn-core does not break."""
        # small snippet of data on data branch for now. To be deleted
        # later. Data branch should have only commit so it does not
        # pollute the history.
        data_url = (
            "https://raw.githubusercontent.com/jonescompneurolab/"
            "hnn-core/test_data/dpl.txt"
        )
        if not Path("dpl.txt").exists():
            urlretrieve(data_url, "dpl.txt")
        dpl_master = loadtxt("dpl.txt")

        # TODO AES: CURRENTLY NEEDS LEGACY MODE
        net, _ = fix_net_neymotin_2020(legacy_mode=True, add_drives_from_params=True)
        dpls = fix_run_simulation(net, tstop=170, backend=backend)
        dpl = dpls[0].smooth(30).scale(3000)

        # write the dipole to a file and compare
        fname = "./dpl2.txt"
        dpl.write(fname)

        dpl_pr = loadtxt(fname)
        assert_array_equal(dpl_pr[:, 2], dpl_master[:, 2])  # L2
        assert_array_equal(dpl_pr[:, 3], dpl_master[:, 3])  # L5

        # Test spike type counts
        spike_type_counts = {}
        for spike_gid in net.cell_response.spike_gids[0]:
            if net.gid_to_type(spike_gid) not in spike_type_counts:
                spike_type_counts[net.gid_to_type(spike_gid)] = 1
            else:
                spike_type_counts[net.gid_to_type(spike_gid)] += 1
        assert "common" not in spike_type_counts
        assert "exgauss" not in spike_type_counts
        assert "extpois" not in spike_type_counts
        assert spike_type_counts == {
            "evprox1": 270,
            "L2_basket": 55,
            "L2_pyramidal": 114,
            "L5_pyramidal": 396,
            "L5_basket": 86,
            "evdist1": 270,
            "evprox2": 270,
        }


# there are no dependencies if this unit tests fails; no need to be in
# class marked incremental
@requires_mpi4py
@requires_psutil
@pytest.mark.uses_mpi
def test_mpi_failure(fix_net_neymotin_2020, fix_run_simulation):
    """Test that an MPI failure is handled and messages are printed"""
    # this MPI parameter will cause a MPI job to fail
    environ["OMPI_MCA_btl"] = "self"

    net, _ = fix_net_neymotin_2020(add_drives_from_params=True, reduced=True)
    with pytest.warns(UserWarning) as record:
        with io.StringIO() as buf, redirect_stdout(buf):
            with pytest.raises(RuntimeError, match="MPI simulation failed"):
                # Use all available cores
                fix_run_simulation(net, tstop=40, backend="mpi", postproc=False)
            stdout = buf.getvalue()

    assert "MPI processes are unable to reach each other" in stdout

    expected_string = "Child process failed unexpectedly"
    assert len(record) == 1
    assert record[0].message.args[0] == expected_string

    del environ["OMPI_MCA_btl"]


@pytest.mark.uses_mpi
@pytest.mark.duecker
<<<<<<< HEAD
# DEBUG, currently only uses MPI
# @pytest.mark.parametrize("backend", ["mpi", "joblib"])
def test_compare_duecker_model_output():
=======
@pytest.mark.parametrize("backend", ["mpi", "joblib"])
def test_compare_duecker_model_output(backend):
>>>>>>> 49f210fb ([MRG] Introduce Duecker ET model (revised history) (#1227))
    """Test that the Duecker model dipole output does not change"""

    from script_duecker_simulate_save import rerun_and_save_duecker_model

    # Run the Duecker model, save dipole and spiking output to files, then reload data
    # ----------------------------------------------------------------------------------
    # This creates two new files, `dipole_duecker_output_new.txt` and
    # `spikes_duecker_output_new.txt` in the local directory..
<<<<<<< HEAD
    rerun_and_save_duecker_model(suffix="new")
=======
    rerun_and_save_duecker_model(suffix="new", backend=backend)
>>>>>>> 49f210fb ([MRG] Introduce Duecker ET model (revised history) (#1227))

    dpl_new_reloaded = loadtxt("dipole_duecker_output_new.txt")
    cell_response_new_reloaded = read_spikes("spikes_duecker_output_new.txt")

    # Load the old "ground-truth" dipole and spike data
    # ----------------------------------------------------------------------------------
    # The below single-trial dipole output data file was generated by running
    # ```
    # python ./hnn_core/tests/script_duecker_simulate_save.py
    # ```
    # as of
    # https://github.com/katduecker/hnn-core/commit/5298d5c0c3e9e72f69404b9327dd1db4aa900ffd
    # Note: If you need to regenerate the "old" data, then where you run the script from
    # will determine where the output files are saved, so make sure to run the script
    # from the "top-level" repository directory (i.e. the one that contains the
    # `setup.py` file).
    dpl_old = loadtxt("dipole_duecker_output_old.txt")
    cell_response_old = read_spikes("spikes_duecker_output_old.txt")

    # Compare our dipole data EXACTLY (single-float precision)
    # ----------------------------------------------------------------------------------
    assert_array_equal(dpl_new_reloaded[:, 2], dpl_old[:, 2])  # L2
    assert_array_equal(dpl_new_reloaded[:, 3], dpl_old[:, 3])  # L5

    # Compare our spike times EXACTLY (single-float precision)
    # ----------------------------------------------------------------------------------
    assert_array_equal(
        cell_response_new_reloaded.spike_times,
        cell_response_old.spike_times,
    )
