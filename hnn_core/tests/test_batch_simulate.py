# Authors: Abdul Samad Siddiqui <abdulsamadsid1@gmail.com>
#          Nick Tolley <nicholas_tolley@brown.edu>
#          Ryan Thorpe <ryan_thorpe@brown.edu>
#          Mainak Jas <mjas@mgh.harvard.edu>

import os
from pathlib import Path
import time
import pytest
import numpy as np

import hnn_core
from hnn_core.batch_simulate import BatchSimulate
from hnn_core import Network, neymotin_2020_model

hnn_core_root = Path(hnn_core.__file__).parent
assets_path = Path(hnn_core_root, "tests", "assets")


@pytest.fixture(params=[True, False])
def batch_simulate_instance(tmp_path, request):
    """Fixture for creating a BatchSimulate instance with custom parameters."""

    def set_params(net, param_values):
        weights_ampa = {
            "L2_basket": param_values["weight_basket"],
            "L2_pyramidal": param_values["weight_pyr"],
            "L5_basket": param_values["weight_basket"],
            "L5_pyramidal": param_values["weight_pyr"],
        }

        synaptic_delays = {
            "L2_basket": 0.1,
            "L2_pyramidal": 0.1,
            "L5_basket": 1.0,
            "L5_pyramidal": 1.0,
        }

        mu = param_values["mu"]
        sigma = param_values["sigma"]
        net.add_evoked_drive(
            "evprox",
            mu=mu,
            sigma=sigma,
            numspikes=1,
            location="proximal",
            weights_ampa=weights_ampa,
            synaptic_delays=synaptic_delays,
        )

    net = neymotin_2020_model(mesh_shape=(3, 3))
    return BatchSimulate(
        net=net,
        set_params=set_params,
        tstop=40,
        save_folder=tmp_path,
        batch_size=3,
        n_trials=3,
        baseline_correction=request.param,
    )


@pytest.fixture
def param_grid():
    """Returns a dictionary representing a parameter grid for
    batch simulation."""
    return {
        "weight_basket": np.logspace(-4, -1, 2),
        "weight_pyr": np.logspace(-4, -1, 2),
        "mu": [40],
        "sigma": [5],
    }


def test_parameter_validation():
    boolean_params = [
        "save_outputs",
        "save_dpl",
        "save_spiking",
        "save_lfp",
        "save_voltages",
        "save_currents",
        "save_calcium",
        "clear_cache",
        "summary_func",
    ]

    for param in boolean_params:
        with pytest.raises(TypeError, match=f"{param} must be"):
            BatchSimulate(set_params=lambda x: x, **{param: "invalid"})

    with pytest.raises(TypeError, match="set_params must be"):
        BatchSimulate(set_params="invalid")

    with pytest.raises(TypeError, match="net must be"):
        BatchSimulate(net="invalid_network", set_params=lambda x: x)

    with pytest.raises(ValueError, match="'record_vsec' parameter"):
        BatchSimulate(set_params=lambda x: x, record_vsec="invalid")

    with pytest.raises(ValueError, match="'record_isec' parameter"):
        BatchSimulate(set_params=lambda x: x, record_isec="invalid")

    with pytest.raises(ValueError, match="'record_ca' parameter"):
        BatchSimulate(set_params=lambda x: x, record_ca="invalid")


def test_save_calcium(fix_net_calcium, tmp_path):
    """Test that calcium concentrations are recorded and saved when requested."""
    net, _ = fix_net_calcium(reduced=True)
    net.add_evoked_drive(
        "evprox",
        mu=5.0,
        sigma=1.0,
        numspikes=1,
        location="proximal",
        weights_ampa={"L5_pyramidal": 0.01},
    )

    def set_params(net, params):
        net.external_drives["evprox"]["dynamics"]["mu"] = params["mu"]

    batch_simulation = BatchSimulate(
        set_params=set_params,
        net=net,
        tstop=10.0,
        save_folder=tmp_path,
        save_outputs=True,
        save_calcium=True,
        record_ca="soma",
    )
    results = batch_simulation.run({"mu": [5.0]}, n_jobs=1, verbose=False)

    calcium = results["simulated_data"][0][0]["calcium"]
    assert len(calcium) == 1  # one trial
    recorded = {
        gid: sections for gid, sections in calcium[0].items() if len(sections) > 0
    }
    # the L5 pyramidal somata of the calcium model have a calcium concentration
    assert set(recorded) == set(net.gid_ranges["L5_pyramidal"])
    for sections in recorded.values():
        assert list(sections) == ["soma"]
        assert len(sections["soma"]) > 0

    # the calcium traces are also written to file
    loaded = batch_simulation.load_results(tmp_path / "sim_run_0-1.npz")
    assert loaded["calcium"][0][0].keys() == calcium[0].keys()


def test_generate_param_combinations(batch_simulate_instance, param_grid):
    """Test generating parameter combinations."""
    param_combinations = batch_simulate_instance._generate_param_combinations(
        param_grid
    )
    assert len(param_combinations) == (
        len(param_grid["weight_basket"])
        * len(param_grid["weight_pyr"])
        * len(param_grid["mu"])
        * len(param_grid["sigma"])
    )


def test_run_single_sim(batch_simulate_instance):
    """Test running a single simulation."""
    param_values = {"weight_basket": -3, "weight_pyr": -2, "mu": 40, "sigma": 20}
    result = batch_simulate_instance._run_single_sim(param_values)
    assert "net" in result
    assert "dpl" in result
    assert "param_values" in result
    assert result["param_values"] == param_values
    assert isinstance(result["net"], type(batch_simulate_instance.net))


def test_simulate_batch(batch_simulate_instance, param_grid):
    """Test simulating a batch of parameter sets."""
    param_combinations = batch_simulate_instance._generate_param_combinations(
        param_grid
    )[:1]
    results = batch_simulate_instance.simulate_batch(
        param_combinations, n_jobs=1, backend="threading"
    )
    assert len(results) == len(param_combinations)
    for result in results:
        assert "net" in result
        assert "dpl" in result
        assert "param_values" in result

    # Validation Tests
    invalid_param_combinations = "invalid"
    with pytest.raises(TypeError, match="param_combinations must be"):
        batch_simulate_instance.simulate_batch(invalid_param_combinations)

    with pytest.raises(TypeError, match="n_jobs must be"):
        batch_simulate_instance.simulate_batch(param_combinations, n_jobs="invalid")

    with pytest.raises(ValueError, match="Invalid value for the 'backend'"):
        batch_simulate_instance.simulate_batch(param_combinations, backend="invalid")


def test_run(batch_simulate_instance, param_grid):
    """Test the run method of the batch_simulate_instance."""
    results_without_cache = batch_simulate_instance.run(
        param_grid, n_jobs=2, return_output=True, combinations=False, backend="loky"
    )

    total_combinations = len(
        batch_simulate_instance._generate_param_combinations(
            param_grid, combinations=False
        )
    )

    assert results_without_cache is not None
    assert isinstance(results_without_cache, dict)
    assert "simulated_data" in results_without_cache
    assert len(results_without_cache["simulated_data"]) == total_combinations

    batch_simulate_instance.clear_cache = True
    results_with_cache = batch_simulate_instance.run(
        param_grid,
        n_jobs=2,
        return_output=True,
        combinations=False,
        backend="loky",
        verbose=False,
    )

    assert results_with_cache is not None
    assert isinstance(results_with_cache, dict)
    assert "summary_statistics" in results_with_cache

    # Validation Tests
    with pytest.raises(TypeError, match="param_grid must be"):
        batch_simulate_instance.run("invalid_param_grid")

    with pytest.raises(TypeError, match="n_jobs must be"):
        batch_simulate_instance.run(param_grid, n_jobs="invalid")

    with pytest.raises(ValueError, match="Invalid value for the 'backend'"):
        batch_simulate_instance.run(param_grid, backend="invalid_backend")

    with pytest.raises(TypeError, match="verbose must be"):
        batch_simulate_instance.run(param_grid, verbose="invalid")


def test_save_load_and_overwrite(batch_simulate_instance, param_grid, tmp_path):
    """Test the save method and its overwrite functionality."""
    param_combinations = batch_simulate_instance._generate_param_combinations(
        param_grid
    )[:3]
    results = batch_simulate_instance.simulate_batch(param_combinations, n_jobs=2)

    start_idx = 0
    end_idx = len(results)

    batch_simulate_instance._save(results, start_idx, end_idx)

    file_path = tmp_path / f"sim_run_{start_idx}-{end_idx}.npz"
    assert file_path.exists()

    loaded_data = np.load(file_path, allow_pickle=True)
    loaded_results = {key: loaded_data[key].tolist() for key in loaded_data.files}

    original_data = np.stack([result["dpl"][0].data["agg"] for result in results])
    loaded_data = np.stack([dpl[0].data["agg"] for dpl in loaded_results["dpl"]])

    assert (original_data == loaded_data).all()

    # Overwrite Test
    batch_simulate_instance.overwrite = False
    results[0]["dpl"][0].data["agg"][0] += 1

    with pytest.raises(FileExistsError):
        batch_simulate_instance._save(results, start_idx, end_idx)

    batch_simulate_instance.overwrite = True
    batch_simulate_instance._save(results, start_idx, end_idx)

    loaded_data = np.load(file_path, allow_pickle=True)
    loaded_results = {key: loaded_data[key].tolist() for key in loaded_data.files}

    original_data = np.stack([result["dpl"][0].data["agg"] for result in results])
    loaded_data = np.stack([dpl[0].data["agg"] for dpl in loaded_results["dpl"]])

    assert (original_data == loaded_data).all()

    # Validation Tests
    with pytest.raises(TypeError, match="results must be"):
        batch_simulate_instance._save("invalid_results", start_idx, end_idx)

    with pytest.raises(TypeError, match="start_idx must be"):
        batch_simulate_instance._save(results, "invalid_start_idx", end_idx)

    with pytest.raises(TypeError, match="end_idx must be"):
        batch_simulate_instance._save(results, start_idx, "invalid_end_idx")


def test_load_results(batch_simulate_instance, param_grid, tmp_path):
    """Test loading results from a single file."""
    param_combinations = batch_simulate_instance._generate_param_combinations(
        param_grid
    )[:3]
    results = batch_simulate_instance.simulate_batch(param_combinations, n_jobs=2)

    start_idx = 0
    end_idx = len(results)
    batch_simulate_instance._save(results, start_idx, end_idx)

    file_path = tmp_path / f"sim_run_{start_idx}-{end_idx}.npz"
    assert file_path.exists()

    # single result file
    loaded_results = batch_simulate_instance.load_results(file_path)
    assert "param_values" in loaded_results
    assert "dpl" in loaded_results
    assert len(loaded_results["dpl"]) == len(results)

    original_data = np.stack([result["dpl"][0].data["agg"] for result in results])
    loaded_data = np.stack([dpl[0].data["agg"] for dpl in loaded_results["dpl"]])
    assert np.array_equal(original_data, loaded_data)

    for key in ["spiking", "lfp", "voltages", "currents", "calcium"]:
        assert key not in loaded_results

    # all result files
    all_loaded_results = batch_simulate_instance.load_all_results()
    assert len(all_loaded_results) == 1

    all_loaded_data = np.stack(
        [dpl[0].data["agg"] for dpl in all_loaded_results[0]["dpl"]]
    )
    assert np.array_equal(original_data, all_loaded_data)

    # Validation Tests
    with pytest.raises(TypeError, match="results must be"):
        batch_simulate_instance._save("invalid_results", start_idx, end_idx)


# TODO AES: This randomly fails on CI approximately 5-10% of the time, but always passes
# locally. The failure on CI is probably due to CPU scheduling on CI servers that are
# running other jobs besides our own.  We need to find a way to test this more reliably,
# but ideally WITHOUT forcing many time-consuming simulations and then taking the median
# or something similar. Until then, we will mark this test as xfail only on GitHub
# Actions (which sets GITHUB_ACTIONS=true), but it should always truly pass locally.
@pytest.mark.xfail(
    os.environ.get("GITHUB_ACTIONS") == "true",
    strict=False,
    reason="Parallel execution may not always be faster for CI.",
)
def test_parallel_execution(batch_simulate_instance, param_grid):
    """Test parallel execution of simulations and ensure speedup."""

    param_combinations = batch_simulate_instance._generate_param_combinations(
        param_grid
    )

    start_time = time.perf_counter()
    _ = batch_simulate_instance.simulate_batch(
        param_combinations, n_jobs=1, backend="loky"
    )
    end_time = time.perf_counter()
    serial_time = end_time - start_time

    # Run the parallel execution once WITHOUT measuring the time, in order to "warm up"
    # the parallel pool. This is necessary because there is an approximate 0.5-1.5
    # second overhead for the first parallel `loky` run of a given parallel
    # configuration, but the serial case (above) does not have to pay this. Once the
    # parallel pool is warmed up, we can run the parallel execution again to get its
    # actual simulation execution time.
    #
    # On older hardware such as Github Actions' macos-intel runners, warming up the
    # parallel pool is still not enough to ensure that the parallel execution is faster,
    # so AES has also increased the compute work needed to be done (increasing the
    # length of the simulation to 30 ms) and also increasing the number of cores used to
    # 3 since we always have access to at least 3 in Github Actions runners.
    _ = batch_simulate_instance.simulate_batch(
        param_combinations, n_jobs=3, backend="loky"
    )
    start_time = time.perf_counter()
    _ = batch_simulate_instance.simulate_batch(
        param_combinations, n_jobs=3, backend="loky"
    )
    end_time = time.perf_counter()
    parallel_time = end_time - start_time

    assert serial_time > parallel_time, (
        "Parallel execution is not faster than serial execution!"
    )


def test_dask_backend(batch_simulate_instance, param_grid):
    """Test using the dask backend for parallel execution."""
    pytest.importorskip("dask.distributed")

    from dask.distributed import Client, LocalCluster

    param_combinations = batch_simulate_instance._generate_param_combinations(
        param_grid
    )

    cluster = LocalCluster(processes=True, n_workers=2, threads_per_worker=1)
    client = Client(cluster)

    results = batch_simulate_instance.simulate_batch(
        param_combinations, n_jobs=2, backend="dask"
    )

    # Verify results structure and completeness
    assert len(results) == len(param_combinations)
    for result in results:
        assert "net" in result
        assert isinstance(result["net"], Network)
        assert "dpl" in result
        assert len(result["dpl"][0].times) > 0
        assert "param_values" in result

    client.close()
    cluster.close()
