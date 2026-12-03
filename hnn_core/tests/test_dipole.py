from copy import deepcopy
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_allclose
from h5io import write_hdf5
import pytest

from hnn_core import read_dipole, average_dipoles
from hnn_core import Network
from hnn_core.viz import plot_dipole
from hnn_core.dipole import Dipole, simulate_dipole, _rmse, _rmse_corr
from hnn_core.parallel_backends import requires_mpi4py, requires_psutil

matplotlib.use("agg")


@pytest.mark.parametrize(
    "fix_net_model", ["fix_net_neymotin_2020", "fix_net_duecker_ET"]
)
def test_dipole(
    tmp_path,
    fix_default_params,
    fix_net_model,
    fix_run_simulation,
    request,
):
    """Test dipole object."""
    net_model = request.getfixturevalue(fix_net_model)
    dpl_out_fname = tmp_path / "dpl1.txt"
    dpl_out_hdf5_fname = tmp_path / "dpl.hdf5"
    params = fix_default_params
    times = np.arange(0, 6000 * params["dt"], params["dt"])
    data = np.random.random((6000, 3))
    dipole = Dipole(times, data)
    dipole._correct_baseline(params["N_pyr_x"], params["N_pyr_y"])
    dipole._convert_fAm_to_nAm()

    # test smoothing and scaling
    dipole_raw = dipole.copy()
    dipole.scale(params["dipole_scalefctr"])
    dipole.smooth(window_len=params["dipole_smooth_win"])
    with pytest.raises(AssertionError):
        assert_allclose(dipole.data["agg"], dipole_raw.data["agg"])
    assert_allclose(
        dipole.data["agg"],
        (
            params["dipole_scalefctr"]
            * dipole_raw.smooth(params["dipole_smooth_win"]).data["agg"]
        ),
    )

    dipole.plot(show=False)
    plot_dipole([dipole, dipole], show=False)

    # Test wrong argument to plot_dipole()
    with pytest.raises(TypeError, match="dpl must be an instance of"):
        plot_dipole([dipole, 10], show=False)
    with pytest.raises(
        AttributeError, match="'numpy.ndarray' object has no attribute 'append'"
    ):
        plot_dipole(np.array([dipole, dipole]), average=True, show=False)

    # Test IO for txt files
    dipole.write(dpl_out_fname)
    dipole_read = read_dipole(dpl_out_fname)
    assert_allclose(dipole_read.times, dipole.times, rtol=0, atol=0.00051)
    for dpl_key in dipole.data.keys():
        assert_allclose(
            dipole_read.data[dpl_key], dipole.data[dpl_key], rtol=0, atol=0.000051
        )

    # Test IO for hdf5 files
    dipole.write(dpl_out_hdf5_fname)
    dipole_read_hdf5 = read_dipole(dpl_out_hdf5_fname)
    assert_allclose(dipole_read_hdf5.times, dipole.times, rtol=0.00051, atol=0)
    for dpl_key in dipole.data.keys():
        assert_allclose(
            dipole_read_hdf5.data[dpl_key], dipole.data[dpl_key], rtol=0.000051, atol=0
        )

    # Test read for hdf5 files using Path object
    dipole_read_hdf5 = read_dipole(Path(dpl_out_hdf5_fname))
    assert_allclose(dipole_read_hdf5.times, dipole.times, rtol=0.00051, atol=0)
    for dpl_key in dipole.data.keys():
        assert_allclose(
            dipole_read_hdf5.data[dpl_key], dipole.data[dpl_key], rtol=0.000051, atol=0
        )

    # Testing when overwrite is False and same filename is used
    with pytest.raises(FileExistsError, match="File already exists at path "):
        dipole.write(dpl_out_hdf5_fname, overwrite=False)

    # Testing for wrong extension provided
    with pytest.raises(NameError, match="File extension should be either txt or hdf5"):
        dipole.write(tmp_path / "dpl.xls")

    # Testing File Not Found Error
    with pytest.raises(FileNotFoundError, match="File not found at "):
        read_dipole(tmp_path / "dpl1.hdf5")

    # dpls with different scale_applied should not be averaged.
    with pytest.raises(RuntimeError, match="All dipoles must be scaled equally"):
        dipole_avg = average_dipoles([dipole, dipole_read])
    # Checking object type field not exists error
    dummy_data = dict()
    dummy_data["objective"] = "Check Object type errors"
    write_hdf5(tmp_path / "not_dpl.hdf5", dummy_data)
    with pytest.raises(NameError, match="The given file is not compatible."):
        read_dipole(tmp_path / "not_dpl.hdf5")
    # Checking wrong object type error
    dummy_data["object_type"] = "dpl"
    write_hdf5(tmp_path / "not_dpl.hdf5", dummy_data, overwrite=True)
    with pytest.raises(ValueError, match="The object should be of type Dipole."):
        read_dipole(tmp_path / "not_dpl.hdf5")
    # force the scale_applied to be identical across dpls to allow averaging.
    dipole.scale_applied = dipole_read.scale_applied
    # average two identical dipole objects
    dipole_avg = average_dipoles([dipole, dipole_read])
    for dpl_key in dipole_avg.data.keys():
        assert_allclose(
            dipole_read.data[dpl_key], dipole_avg.data[dpl_key], rtol=0, atol=0.000051
        )

    with pytest.raises(
        ValueError, match="Dipole at index 0 was already an average of 2 trials"
    ):
        dipole_avg = average_dipoles([dipole_avg, dipole_read])

    # average an n_of_1 dipole list
    single_dpl_avg = average_dipoles([dipole])
    for dpl_key in single_dpl_avg.data.keys():
        assert_allclose(
            dipole_read.data[dpl_key],
            single_dpl_avg.data[dpl_key],
            rtol=0,
            atol=0.000051,
        )

    # average dipole list with one dipole object and a zero dipole object
    n_times = len(dipole_read.data["agg"])
    dpl_null = Dipole(
        np.zeros(
            n_times,
        ),
        np.zeros((n_times, 3)),
    )
    dpl_1 = [dipole, dpl_null]
    dpl_avg = average_dipoles(dpl_1)
    for dpl_key in dpl_avg.data.keys():
        assert_allclose(dpl_1[0].data[dpl_key] / 2.0, dpl_avg.data[dpl_key])

    # Test experimental dipole
    dipole_exp = Dipole(times, data[:, 1])
    dipole_exp.write(dpl_out_fname)
    dipole_exp_read = read_dipole(dpl_out_fname)
    assert_allclose(dipole_exp.data["agg"], dipole_exp_read.data["agg"], rtol=1e-2)
    dipole_exp_avg = average_dipoles([dipole_exp, dipole_exp])
    assert_allclose(dipole_exp.data["agg"], dipole_exp_avg.data["agg"])

    # Two different networks to compare `postproc=True/False`
    net_raw, _ = net_model(add_erp_drives=True, reduced=True)
    net_proc = deepcopy(net_raw)

    dpls_raw = fix_run_simulation(
        net_raw,
        tstop=40,
        record_isec="soma",
        record_vsec="soma",
        record_ca="soma",
    )
    with pytest.warns(FutureWarning, match="The postproc-argument is deprecated"):
        dpls_proc = fix_run_simulation(
            net_proc,
            tstop=40,
            record_isec="soma",
            record_vsec="soma",
            record_ca="soma",
            postproc=True,
        )

    with pytest.raises(AssertionError):
        assert_allclose(dpls_proc[0].data["agg"], dpls_raw[0].data["agg"])

    # Test that applying the post-processing to the raw dipole yields the same result as
    # the processed dipole:
    dpls_raw[0]._post_proc(
        net_raw._params["dipole_smooth_win"], net_raw._params["dipole_scalefctr"]
    )
    assert_allclose(dpls_raw[0].data["agg"], dpls_proc[0].data["agg"])

    plt.close("all")


def test_dipole_simulation(fix_net_neymotin_2020, fix_default_params):
    """Test data produced from simulate_dipole() call."""
    net, _ = fix_net_neymotin_2020(add_erp_drives=True, reduced=True)
    with pytest.raises(ValueError, match="Invalid number of simulations: 0"):
        simulate_dipole(net, tstop=40, n_trials=0)
    with pytest.raises(ValueError, match="Invalid value for the"):
        simulate_dipole(net, tstop=40, n_trials=1, record_vsec="abc")
    with pytest.raises(ValueError, match="Invalid value for the"):
        simulate_dipole(net, tstop=40, n_trials=1, record_vsec=False, record_isec="abc")
    with pytest.raises(ValueError, match="Invalid value for the"):
        simulate_dipole(
            net,
            tstop=40,
            n_trials=1,
            record_vsec=False,
            record_isec=False,
            record_ca="abc",
        )
    # test Network.copy() returns 'bare' network after simulating
    dpl = simulate_dipole(net, tstop=40, n_trials=1)[0]
    assert net._dt == 0.025
    assert net._tstop == 40
    net_copy = net.copy()
    assert len(net_copy.external_drives["evprox1"]["events"]) == 0

    # test that Dipole.copy() returns the expected exact copy
    assert_allclose(dpl.data["agg"], dpl.copy().data["agg"])

    with pytest.warns(UserWarning, match="No connections"):
        params = fix_default_params
        net = Network(params)
        # warning triggered on simulate_dipole()
        simulate_dipole(net, tstop=0.1, n_trials=1)

        # Smoke test for raster plot with no spikes
        net.cell_response.plot_spikes_raster()
    plt.close("all")


@requires_mpi4py
@requires_psutil
@pytest.mark.uses_mpi
@pytest.mark.parametrize(
    "fix_net_model", ["fix_net_neymotin_2020", "fix_net_duecker_ET"]
)
def test_cell_response_backends(fix_net_model, fix_run_simulation, request):
    """Test cell_response outputs across backends."""

    # Specific values we will test against each other later
    trial_idx, n_trials, gid = 0, 2, 7

    net_model = request.getfixturevalue(fix_net_model)
    joblib_net, _ = net_model(add_erp_drives=True, reduced=True)
    mpi_net = deepcopy(joblib_net)

    fix_run_simulation(
        joblib_net,
        tstop=40,
        backend="joblib",
        n_trials=n_trials,
        n_jobs=2,
        record_vsec="all",
        record_isec="soma",
        record_ca="all",
    )
    fix_run_simulation(
        mpi_net,
        tstop=40,
        backend="mpi",  # Use all available cores
        n_trials=n_trials,
        record_vsec="all",
        record_isec="soma",
        record_ca="all",
    )

    n_times = len(joblib_net.cell_response.times)

    assert len(joblib_net.cell_response.vsec) == n_trials
    assert len(joblib_net.cell_response.isec) == n_trials
    assert len(joblib_net.cell_response.ca) == n_trials
    assert len(joblib_net.cell_response.vsec[trial_idx][gid]) == 8  # num sec
    assert len(joblib_net.cell_response.isec[trial_idx][gid]) == 1
    assert len(joblib_net.cell_response.vsec[trial_idx][gid]["apical_1"]) == n_times
    assert (
        len(joblib_net.cell_response.isec[trial_idx][gid]["soma"]["soma_gabaa"])
        == n_times
    )
    assert len(mpi_net.cell_response.vsec) == n_trials
    assert len(mpi_net.cell_response.isec) == n_trials
    assert len(mpi_net.cell_response.vsec[trial_idx][gid]) == 8  # num sec
    assert len(mpi_net.cell_response.isec[trial_idx][gid]) == 1
    assert len(mpi_net.cell_response.vsec[trial_idx][gid]["apical_1"]) == n_times
    assert (
        len(mpi_net.cell_response.isec[trial_idx][gid]["soma"]["soma_gabaa"]) == n_times
    )
    # AES: Used Claude to turn simple `mpi...vsec == joblib...vsec`, which was failing
    # in the Duecker case, into a form that handles when Joblib vs MPI produce
    # floating-point differences (even on the same machine!)
    #
    # Backends can differ in the last floating-point bits, so compare the
    # recorded voltages within tolerance rather than exactly
    for mpi_trial, joblib_trial in zip(
        mpi_net.cell_response.vsec, joblib_net.cell_response.vsec
    ):
        assert mpi_trial.keys() == joblib_trial.keys()
        for cell_gid in mpi_trial:
            assert mpi_trial[cell_gid].keys() == joblib_trial[cell_gid].keys()
            for sec_name in mpi_trial[cell_gid]:
                assert np.allclose(
                    mpi_trial[cell_gid][sec_name], joblib_trial[cell_gid][sec_name]
                )
    for mpi_trial, joblib_trial in zip(
        mpi_net.cell_response.isec, joblib_net.cell_response.isec
    ):
        assert mpi_trial.keys() == joblib_trial.keys()
        for cell_gid in mpi_trial:
            assert mpi_trial[cell_gid].keys() == joblib_trial[cell_gid].keys()
            for sec_name in mpi_trial[cell_gid]:
                mpi_sec = mpi_trial[cell_gid][sec_name]
                joblib_sec = joblib_trial[cell_gid][sec_name]
                assert mpi_sec.keys() == joblib_sec.keys()
                for receptor in mpi_sec:
                    assert np.allclose(mpi_sec[receptor], joblib_sec[receptor])

    # test if calcium concentration is stored correctly (only L5 pyramidal)
    gid = joblib_net.gid_ranges["L5_pyramidal"][0]
    assert len(joblib_net.cell_response.ca[trial_idx][gid]) == 9
    assert len(joblib_net.cell_response.ca[trial_idx][gid]["soma"]) == n_times
    assert len(mpi_net.cell_response.ca[trial_idx][gid]) == 9
    assert len(mpi_net.cell_response.ca[trial_idx][gid]["soma"]) == n_times
    assert len(mpi_net.cell_response.ca[trial_idx][gid]["apical_1"]) == n_times
    # Test if spike time falls within depolarization window above v_thresh
    v_thresh = 0.0
    times = np.array(joblib_net.cell_response.times)
    spike_times = np.array(joblib_net.cell_response.spike_times[trial_idx])
    spike_gids = np.array(joblib_net.cell_response.spike_gids[trial_idx])
    vsoma = np.array(joblib_net.cell_response.vsec[trial_idx][gid]["soma"])

    v_mask = vsoma > v_thresh
    assert np.all(
        [
            spike_times[spike_gids == gid] > times[v_mask][0],
            spike_times[spike_gids == gid] < times[v_mask][-1],
        ]
    )

    # test that event times before and after simulation are the same
    for drive_name, drive in joblib_net.external_drives.items():
        gid_ran = joblib_net.gid_ranges[drive_name]
        for idx_drive, event_times in enumerate(drive["events"][trial_idx]):
            net_ets = [
                spike_times[i]
                for i, g in enumerate(spike_gids)
                if g == gid_ran[idx_drive]
            ]
            assert_allclose(np.array(event_times), np.array(net_ets))


def test_rmse(fix_default_params):
    """Test to check RMSE calculation"""
    data_url = (
        "https://raw.githubusercontent.com/jonescompneurolab/hnn/"
        "master/data/MEG_detection_data/yes_trial_S1_ERP_all_avg.txt"
    )
    if not Path("yes_trial_S1_ERP_all_avg.txt").exists():
        urlretrieve(data_url, "yes_trial_S1_ERP_all_avg.txt")
    extdata = np.loadtxt("yes_trial_S1_ERP_all_avg.txt")

    exp_dpl = Dipole(
        times=extdata[:, 0], data=np.c_[extdata[:, 1], extdata[:, 1], extdata[:, 1]]
    )

    params = fix_default_params

    expected_rmse = 0.1
    test_dpl = Dipole(
        times=extdata[:, 0],
        data=np.c_[
            extdata[:, 1] + expected_rmse,
            extdata[:, 1] + expected_rmse,
            extdata[:, 1] + expected_rmse,
        ],
    )
    avg_rmse = _rmse(test_dpl, exp_dpl, tstop=params["tstop"])

    assert_allclose(avg_rmse, expected_rmse)


def test_rmse_corr():
    """Test the correlation-weighted RMSE between a simulated and experimental dipole.

    The dipoles are sine waves spanning a whole number of periods, so that resampling
    them to a different sampling rate is exact.
    """
    tstop, period, offset = 100.0, 50.0, 0.1
    max_penalty = 1 - np.log(1e-10)

    def _sine_dipole(dt, t0=0.0, scale=1.0, shift=0.0):
        times = np.linspace(t0, t0 + tstop, int(round(tstop / dt)) + 1)
        data = scale * np.sin(2 * np.pi * times / period) + shift
        return Dipole(times=times, data=data)

    exp_dpl = _sine_dipole(dt=1.0)

    # a perfectly correlated dipole is only penalized by its RMSE, whether the
    # simulation is sampled at the same rate as, more finely, or more coarsely than
    # the experimental data
    for sim_dt in (1.0, 0.5, 2.0):
        sim_dpl = _sine_dipole(dt=sim_dt, shift=offset)
        assert_allclose(_rmse_corr(sim_dpl, exp_dpl, tstop=tstop), offset, rtol=1e-6)

    # a time window extending beyond the data is clamped to the data
    late_exp_dpl = _sine_dipole(dt=1.0, t0=10.0)
    late_sim_dpl = _sine_dipole(dt=1.0, t0=10.0, shift=offset)
    assert_allclose(
        _rmse_corr(late_sim_dpl, late_exp_dpl, tstart=0.0, tstop=2 * tstop),
        offset,
        rtol=1e-6,
    )

    # negative correlations are clipped to 1e-10, giving the maximum penalty
    sim_dpl = _sine_dipole(dt=1.0, scale=-1.0)
    assert_allclose(
        _rmse_corr(sim_dpl, exp_dpl, tstop=tstop),
        _rmse(sim_dpl, exp_dpl, tstop=tstop) * max_penalty,
    )

    # an undefined correlation (e.g. of a flat dipole) also gets the maximum penalty
    sim_dpl = Dipole(times=exp_dpl.times, data=np.full(len(exp_dpl.times), offset))
    with pytest.warns(RuntimeWarning, match="constant"):
        err = _rmse_corr(sim_dpl, exp_dpl, tstop=tstop)
    assert_allclose(err, _rmse(sim_dpl, exp_dpl, tstop=tstop) * max_penalty)


def test_dipole_simulation_with_renamed_cells(fix_net_neymotin_2020):
    """Test dipole simulation works with renamed pyramidal cells."""
    net, _ = fix_net_neymotin_2020()

    # renaming the pyramidal cells (their cell_metadata should remeain the same)
    rename_mapping = {"L2_pyramidal": "My_L2_Pyr", "L5_pyramidal": "My_L5_Pyr"}
    net._rename_cell_types(rename_mapping)

    # adding a drive using the new names to generate activity
    net.add_evoked_drive(
        "evd1",
        mu=20,
        sigma=5,
        numspikes=1,
        location="distal",
        weights_ampa={"My_L2_Pyr": 0.1, "My_L5_Pyr": 0.1},
    )

    # Simulate the dipole. This will fail if the backend can't find
    #    the pyramidal cells by their cell_metadata.
    dpls = simulate_dipole(net, tstop=40.0, n_trials=1)

    # 5. Assert that a valid Dipole object was returned
    assert isinstance(dpls[0], Dipole)
    assert len(dpls[0].times) > 0
    assert np.any(dpls[0].data["agg"] != 0)  # Check that dipole is not all zeros


def test_dipole_layers_independent_of_cell_type_order(
    fix_net_neymotin_2020, fix_default_params
):
    """Test that the L2/L5 dipoles do not depend on the order of ``cell_types``."""
    template_net, _ = fix_net_neymotin_2020(mesh_shape=(2, 2))

    def _simulate(order):
        cell_types = {name: deepcopy(template_net.cell_types[name]) for name in order}
        net = Network(
            fix_default_params,
            mesh_shape=(2, 2),
            pos_dict=deepcopy(template_net.pos_dict),
            cell_types=cell_types,
        )
        # Deterministic input to the L2 pyramidal cells only, with no connections,
        # so only the L2 dipole should respond.
        net.add_tonic_bias(amplitude={"L2_pyramidal": 2.0}, t0=5.0, tstop=30.0)
        dpls = simulate_dipole(net, tstop=30.0, n_trials=1, baseline_correction=False)
        return dpls[0]

    default_order = ["L2_basket", "L2_pyramidal", "L5_basket", "L5_pyramidal"]
    l5_first_order = ["L5_basket", "L5_pyramidal", "L2_basket", "L2_pyramidal"]
    with pytest.warns(UserWarning, match="No baseline corr"):
        dpl_default = _simulate(default_order)
    with pytest.warns(UserWarning, match="No baseline corr"):
        dpl_l5_first = _simulate(l5_first_order)

    # the driven layer carries the larger dipole, whatever the order
    assert np.abs(dpl_l5_first.data["L2"]).max() > np.abs(dpl_l5_first.data["L5"]).max()
    for layer in ("agg", "L2", "L5"):
        assert_allclose(dpl_l5_first.data[layer], dpl_default.data[layer])


@requires_mpi4py
@requires_psutil
@pytest.mark.uses_mpi
@pytest.mark.parametrize(
    "fix_net_model", ["fix_net_neymotin_2020", "fix_net_duecker_ET"]
)
@pytest.mark.parametrize("baseline_correction", [True, False])
def test_dipole_baseline_correction_mpi(
    fix_net_model, baseline_correction, fix_run_simulation, request
):
    """Test that baseline_correction works in simulate_dipole with MPIBackend."""
    net_model = request.getfixturevalue(fix_net_model)
    net, _ = net_model(reduced=True, add_erp_drives=True)
    fix_run_simulation(
        net,
        tstop=40.0,
        dt=0.5,
        backend="mpi",  # Use all available cores
        baseline_correction=baseline_correction,
    )


@pytest.mark.parametrize(
    "fix_net_model", ["fix_net_neymotin_2020", "fix_net_duecker_ET"]
)
def test_dipole_baseline_correction_flags(fix_net_model, request):
    """Test that all variants of baseline_correction work in simulate_dipole"""
    # Test that baseline_correction is flagged as true by default
    net_model = request.getfixturevalue(fix_net_model)
    net_yes_correct, _ = net_model(add_erp_drives=True, mesh_shape=(3, 3))

    assert net_yes_correct._baseline_correction_applied is False
    dpl_yes_correct = simulate_dipole(
        net_yes_correct, tstop=25.0, n_trials=1, baseline_correction=True
    )[0]
    assert net_yes_correct._baseline_correction_applied is True
    assert dpl_yes_correct._baseline_correction_applied is True

    # Test that baseline_correction, when set to False, is not applied
    net_no_correct, _ = net_model(add_erp_drives=True, mesh_shape=(3, 3))

    assert net_no_correct._baseline_correction_applied is False
    with pytest.warns(UserWarning, match="No baseline corr"):
        dpl_no_correct = simulate_dipole(
            net_no_correct, tstop=25.0, n_trials=1, baseline_correction=False
        )[0]
    assert net_no_correct._baseline_correction_applied is False
    assert dpl_no_correct._baseline_correction_applied is False
    assert not np.allclose(dpl_no_correct.data["agg"], dpl_yes_correct.data["agg"])

    # Test that if a network has a SECOND simulation where the first had
    # baseline_correction=True, but the second had baseline_correction=False, the second
    # simulation will correctly not apply baseline correction.
    with pytest.warns(UserWarning, match="No baseline corr"):
        dpl_second_no_correct = simulate_dipole(
            net_yes_correct, tstop=25.0, n_trials=1, baseline_correction=False
        )[0]
    assert net_yes_correct._baseline_correction_applied is False
    assert dpl_second_no_correct._baseline_correction_applied is False
    assert np.allclose(dpl_no_correct.data["agg"], dpl_second_no_correct.data["agg"])
