# Authors: George Dang <george_dang@brown.edu>
#          Rajat Partani <rajatpartani@gmail.com>

import json
from copy import deepcopy
from pathlib import Path
from time import sleep
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import pytest

import hnn_core
from hnn_core import (
    simulate_dipole,
    duecker_ET_model,
)
from hnn_core.cells_default import NEYMOTIN_V_INIT
from hnn_core.hnn_io import (
    write_network_configuration,
    _cell_response_to_dict,
    _rec_array_to_dict,
    _external_drive_to_dict,
    _str_to_node,
    _conn_to_dict,
    _order_drives,
    read_network_configuration,
)

hnn_core_root = Path(hnn_core.__file__).parent
assets_path = Path(hnn_core_root, "tests", "assets")


def test_eq(fix_net_neymotin_2020, fix_net_calcium):
    net_neymotin, _ = fix_net_neymotin_2020(featureful_reduced_network=True)
    net_calcium, _ = fix_net_calcium(add_drives_from_params=True, reduced=True)

    # Check eq of same network
    assert net_neymotin == net_neymotin
    # Check eq of different networks
    assert not net_neymotin == net_calcium

    # Check change in drives
    net1_clear_drive = net_neymotin.copy()
    net1_clear_drive.clear_drives()
    assert net1_clear_drive != net_neymotin

    # Hardwired change in drive attribute
    net1_hard_change_drive = net_neymotin.copy()
    net1_hard_change_drive.external_drives["type"] = ""
    assert net1_hard_change_drive != net_neymotin

    # Hardwired change in drive weights
    net1_hard_change_drive = net_neymotin.copy()
    (net1_hard_change_drive.external_drives["evdist1"]["weights_ampa"]["L2_basket"]) = 0
    assert net1_hard_change_drive != net_neymotin


@pytest.mark.parametrize("use_dataframe", [False, True])
def test_eq_conn(fix_net_neymotin_2020, use_dataframe):
    net1, _ = fix_net_neymotin_2020(
        featureful_reduced_network=True, use_dataframe=use_dataframe
    )

    # Check a change in connectivity
    net1_clear_conn = net1.copy()
    net1_clear_conn.clear_connectivity()
    assert net1_clear_conn != net1

    if use_dataframe == False:  # noqa: E712
        # Hardwired change in connectivity attribute
        net1_hard_change_conn = net1.copy()
        net1_hard_change_conn.connectivity[0]["gid_pairs"] = {}
        assert net1_hard_change_conn != net1

        # Hardwired change in connectivity nc_dict
        net1_hard_change_conn = net1.copy()
        net1_hard_change_conn.connectivity[0]["nc_dict"]["A_weight"] = 0
        assert net1_hard_change_conn != net1

        # Check edge case, same number of connections, different replicate in conn
        net1_alt_conn1 = net1.copy()
        net1_alt_conn2 = net1.copy()
        l_conn = net1_alt_conn1.connectivity
        l_conn_rep_start = [l_conn[0]] + l_conn
        l_conn_rep_end = l_conn + [l_conn[-1]]
        net1_alt_conn1.connectivity = l_conn_rep_start
        net1_alt_conn2.connectivity = l_conn_rep_end
        assert net1 != net1_alt_conn1
        assert net1_alt_conn1 == net1_alt_conn1
        assert net1_alt_conn1 != net1_alt_conn2
    else:
        # Remove all gid pairs belonging to the first connection.
        net1_hard_change_conn_df = net1.copy()
        first_conn_idx = net1_hard_change_conn_df.connectivity_df["conn_idx"].min()
        net1_hard_change_conn_df.connectivity_df = (
            net1_hard_change_conn_df.connectivity_df.loc[
                net1_hard_change_conn_df.connectivity_df["conn_idx"] != first_conn_idx
            ].copy()
        )
        assert net1_hard_change_conn_df != net1

        # Hardwired change in connectivity_df, mutating directly (nc_dict
        # mutations on the old list are not mirrored into connectivity_df)
        net1_hard_change_conn_df = net1.copy()
        first_conn_idx = net1_hard_change_conn_df.connectivity_df["conn_idx"].min()
        net1_hard_change_conn_df.connectivity_df.loc[
            net1_hard_change_conn_df.connectivity_df["conn_idx"] == first_conn_idx,
            "weight",
        ] = 0
        assert net1_hard_change_conn_df != net1

        # Check edge case, same number of connections, different replicate,
        # via connectivity_df instead of connectivity
        net1_alt_conn1_df = net1.copy()
        net1_alt_conn2_df = net1.copy()
        df = net1_alt_conn1_df.connectivity_df
        first_conn = df[df["conn_idx"] == df["conn_idx"].min()].copy()
        last_conn = df[df["conn_idx"] == df["conn_idx"].max()].copy()
        first_conn["conn_idx"] = df["conn_idx"].max() + 1
        last_conn["conn_idx"] = df["conn_idx"].max() + 1
        net1_alt_conn1_df.connectivity_df = pd.concat(
            [first_conn, df], ignore_index=True
        )
        net1_alt_conn2_df.connectivity_df = pd.concat(
            [df, last_conn], ignore_index=True
        )
        assert net1 != net1_alt_conn1_df
        assert net1_alt_conn1_df == net1_alt_conn1_df
        assert net1_alt_conn1_df != net1_alt_conn2_df


def test_write_configuration(tmp_path, fix_net_neymotin_2020):
    """Tests that a json file is written"""

    net, _ = fix_net_neymotin_2020(featureful_reduced_network=True)
    simulate_dipole(net, tstop=2, n_trials=1, dt=0.5)

    # Check no file is already written
    path_out = tmp_path / "net.json"
    assert not path_out.is_file()

    # Write network check
    net.write_configuration(path_out)
    assert path_out.is_file()

    # Overwrite network check
    last_mod_time1 = path_out.stat().st_mtime
    sleep(0.05)
    net.write_configuration(path_out)
    last_mod_time2 = path_out.stat().st_mtime
    assert last_mod_time1 < last_mod_time2

    # No overwrite check
    with pytest.raises(FileExistsError, match="File already exists at path "):
        net.write_configuration(path_out, overwrite=False)

    # Check no outputs were written
    with open(path_out) as file:
        read_in = json.load(file)

    assert not any([bool(val["times"]) for val in read_in["rec_arrays"].values()])
    assert not any([bool(val["voltages"]) for val in read_in["rec_arrays"].values()])
    assert not any([bool(val["events"]) for val in read_in["external_drives"].values()])
    assert read_in["cell_response"] == {}


def test_cell_response_to_dict(fix_net_neymotin_2020):
    """Tests _cell_response_to_dict function"""
    net, _ = fix_net_neymotin_2020(featureful_reduced_network=True)

    # When a simulation hasn't been run, return an empty dict
    result1 = _cell_response_to_dict(net, write_output=True)
    assert result1 == dict()

    # Check for cell response dictionary after a simulation
    simulate_dipole(net, tstop=2, n_trials=1, dt=0.5)
    assert net.cell_response is not None
    result2 = _cell_response_to_dict(net, write_output=True)
    assert bool(result2) and isinstance(result2, dict)

    # Check for empty dict if kw supplied
    result3 = _cell_response_to_dict(net, write_output=False)
    assert result3 == dict()


def test_rec_array_to_dict(fix_net_neymotin_2020):
    """Tests _rec_array_to_dict function"""
    net, _ = fix_net_neymotin_2020(featureful_reduced_network=True)

    # Check rec array times and voltages are in dict after simulation
    simulate_dipole(net, tstop=2, n_trials=1, dt=0.5)
    result = _rec_array_to_dict(net.rec_arrays["el1"], write_output=True)
    assert isinstance(result, dict)
    assert all(
        [
            key in result
            for key in [
                "positions",
                "conductivity",
                "method",
                "min_distance",
                "times",
                "voltages",
            ]
        ]
    )
    assert np.array_equal(result["times"], [0.0, 0.5, 1.0, 1.5, 2.0])
    assert result["voltages"].shape == (1, 1, 5)

    # Check values are empty if write_output keyword is false
    result2 = _rec_array_to_dict(net.rec_arrays["el1"], write_output=False)
    assert result2["times"].size == 0
    assert result2["voltages"].size == 0


def test_conn_to_dict(fix_net_neymotin_2020):
    """Tests _connectivity_to_list_of_dicts function"""
    net, _ = fix_net_neymotin_2020(featureful_reduced_network=True)

    # Previously, when we were using `neymotin_2020_model(add_drives_from_params=True)`,
    # the drives seem to have been added before the recurrent connections. Now, the
    # drives are added after the recurrent connections, so the index of the connection
    # we want to test has changed from connection at index 0 to at index 16.
    result = _conn_to_dict(net.connectivity[16])
    assert isinstance(result, dict)
    assert result == {
        "target_type": "L2_basket",
        "target_gids": [0, 1, 2],
        "num_targets": 3,
        "src_type": "evdist1",
        "src_gids": [24, 25, 26],
        "num_srcs": 3,
        "gid_pairs": {"24": [0], "25": [1], "26": [2]},
        "loc": "distal",
        "receptor": "ampa",
        "nc_dict": {
            "A_delay": 0.1,
            "A_weight": 0.006562,
            "lamtha": 3.0,
            "threshold": 0.0,
            "gain": 1.0,
        },
        "allow_autapses": 1,
        "probability": 1.0,
    }


def test_external_drive_to_dict(fix_net_neymotin_2020):
    """Tests _external_drive_to_dict function"""
    net, _ = fix_net_neymotin_2020(featureful_reduced_network=True)

    simulate_dipole(net, tstop=2, n_trials=1, dt=0.5)
    first_key = list(net.external_drives.keys())[0]
    result = _external_drive_to_dict(net.external_drives[first_key], write_output=True)
    assert isinstance(result, dict)
    assert all(
        [
            key in result
            for key in [
                "type",
                "location",
                "n_drive_cells",
                "event_seed",
                "conn_seed",
                "dynamics",
                "events",
                "weights_ampa",
                "weights_nmda",
                "synaptic_delays",
                "probability",
                "name",
                "target_types",
                "cell_specific",
            ]
        ]
    )
    assert len(result["events"][0]) == 21

    result2 = _external_drive_to_dict(
        net.external_drives[first_key], write_output=False
    )
    assert len(result2["events"]) == 0


def test_str_to_node():
    """Creates a tuple (str,int) from string with a comma"""
    result = _str_to_node("cell_name,0")
    assert isinstance(result, tuple)
    assert isinstance(result[0], str)
    assert isinstance(result[1], int)


def test_order_drives(fix_net_neymotin_2020):
    """Reorders drive dict by ascending range order"""
    net, _ = fix_net_neymotin_2020(featureful_reduced_network=True)
    drive_names = list(net.external_drives.keys())
    drive_names_alpha = sorted(drive_names)
    drives_reordered = {name: net.external_drives for name in drive_names_alpha}
    assert list(drives_reordered.keys()) == [
        "alpha_prox",
        "evdist1",
        "evprox1",
        "evprox2",
        "poisson",
    ]

    drives_by_range = _order_drives(net.gid_ranges, drives_reordered)
    assert list(drives_by_range.keys()) == [
        "evdist1",
        "evprox1",
        "evprox2",
        "alpha_prox",
        "poisson",
    ]


def test_read_configuration_json(fix_net_neymotin_2020, fix_load_featureful_tmp_path):
    """Read-in of a hierarchical JSON Network file"""
    net_call, _ = fix_net_neymotin_2020(featureful_reduced_network=True)
    net_load = read_network_configuration(fix_load_featureful_tmp_path)
    if net_load != net_call:
        print("\nNetwork mismatch detected!")
        for name in net_load.cell_types:
            cell_a = net_load.cell_types[name]["cell_object"]
            cell_b = net_call.cell_types[name]["cell_object"]

            for section_name in cell_a.sections:
                sec_a = cell_a.sections[section_name]
                sec_b = cell_b.sections.get(section_name)

                if sec_b is None:
                    print(f"\n{name}.{section_name}: missing from fixture")
                elif sec_a != sec_b:
                    print(f"\n{name}.{section_name}:")
                    for attr in vars(sec_a):
                        a = getattr(sec_a, attr, None)
                        b = getattr(sec_b, attr, None)
                        if a != b:
                            print(f"  {attr}:")
                            print(f"    Loaded JSON: {a!r}")
                            print(f"    Fixture:    {b!r}")
    assert net_call == net_load

    # Read without drives
    net_no_drives = read_network_configuration(
        fix_load_featureful_tmp_path, read_drives=False
    )
    # Check there are no external drives
    assert len(net_no_drives.external_drives) == 0
    # Check there are no external drive connections
    connection_src_types = [
        connection["src_type"] for connection in net_no_drives.connectivity
    ]
    assert not any(
        [
            src_type in net_load.external_drives.keys()
            for src_type in connection_src_types
        ]
    )

    # dataframe: same check
    connection_src_types_df = list(net_no_drives.connectivity_df["src_type"])
    assert not any(
        [
            src_type in net_load.external_drives.keys()
            for src_type in connection_src_types_df
        ]
    )

    # Read without external bias
    net_no_bias = read_network_configuration(
        fix_load_featureful_tmp_path, read_external_biases=False
    )

    assert len(net_no_bias.external_biases) == 0
    assert len(net_no_bias.external_drives) > 0


def test_read_incorrect_format(tmp_path):
    """Test that error raise when the json do not have a Network label."""

    # Checking object type field not exists error
    dummy_data = dict()

    dummy_data["object_type"] = "NotNetwork"
    file_path = tmp_path / "not_net.json"
    with open(file_path, "w") as file:
        json.dump(dummy_data, file)

    with pytest.raises(ValueError, match="The json should encode a Network object."):
        read_network_configuration(file_path)


def test_read_configuration_no_default_v0():
    """Test that the initial voltages of L5Pyr cells are set to correct defaults if read in from a config file with no default v0 (backwards compatibility)."""
    # Let's only use the L5_pyramidal cells since they have heterogeneous v0's

    # Current section initial voltages. The original location of these values can be
    # found at
    # https://github.com/jonescompneurolab/hnn-core/blob/8a0fffef8d8803e2404d7237f9adeabecd1285ed/hnn_core/network_builder.py#L668-L679
    expected_l5pyr_v0 = deepcopy(NEYMOTIN_V_INIT["L5_pyramidal"])

    net_no_v0 = read_network_configuration(
        Path(assets_path, "gamma_L5weak_L2weak_hierarchical.json")
    )
    l5pyr_no_v0 = net_no_v0.cell_types["L5_pyramidal"]["cell_object"]

    # Test initial voltages (v0) for L5Pyr cells read from the network configuration,
    # but before NEURON cell building
    for sec_name, sec in l5pyr_no_v0.sections.items():
        v0 = sec.v0
        expected_v0 = expected_l5pyr_v0[sec_name]
        assert np.isclose(v0, expected_v0), (
            f"HNN-Core L5Pyr {sec_name} v0={v0}, expected {expected_v0}"
        )

    # Test that Network can be simulated without error.
    _ = simulate_dipole(net_no_v0, tstop=2, n_trials=1, dt=0.5)


def test_read_model_variant_cell_types(tmp_path):
    """Test that cell types not matching the model variant raise an error."""
    net = duecker_ET_model(mesh_shape=(3, 3))
    file_path = tmp_path / "duecker_net.json"
    write_network_configuration(net, file_path)

    # the network written by duecker_ET_model reads back without error
    read_network_configuration(file_path)

    with open(file_path, "r") as file:
        net_data = json.load(file)

    def _write_and_read(net_data):
        modified_path = tmp_path / "modified_net.json"
        with open(modified_path, "w") as file:
            json.dump(net_data, file)
        read_network_configuration(modified_path)

    # Raise error if there is a discrepancy between expected cell types and actual cell types in model
    # e.g. here: neymotin_2020_model with human inhibitory interneurons instead of basket cells.
    neymotin_data = deepcopy(net_data)
    neymotin_data["cell_types"]["L2_basket"] = neymotin_data["cell_types"].pop(
        "L2_inhibitory"
    )
    neymotin_data["cell_types"]["L5_basket"] = neymotin_data["cell_types"].pop(
        "L5_inhibitory"
    )
    with pytest.raises(
        ValueError, match="likely trying to create a duecker_ET_model with"
    ):
        _write_and_read(neymotin_data)

    # a missing cell type is reported without the basket cell hint
    for cell_name in [
        "L2_pyramidal",
        "L5_pyramidal",
        "L2_inhibitory",
        "L5_inhibitory",
    ]:
        missing_data = deepcopy(net_data)
        del missing_data["cell_types"][cell_name]
        with pytest.raises(ValueError, match=f"no {cell_name} found."):
            _write_and_read(missing_data)


def test_network_serialization_metadata(fix_net_neymotin_2020, tmp_path):
    """Test saving and loading a network with the cell_metadata structure."""
    net_original, _ = fix_net_neymotin_2020(featureful_reduced_network=True)
    net_original.add_evoked_drive(
        "evd1",
        mu=5,
        sigma=1,
        numspikes=1,
        location="distal",
        weights_ampa={"L2_pyramidal": 0.1},
    )

    json_path = tmp_path / "net_metadata.json"

    net_original.write_configuration(json_path)

    net_loaded = read_network_configuration(json_path)

    assert net_loaded == net_original

    # checking the nested structure in the loaded network
    assert isinstance(net_loaded.cell_types["L2_pyramidal"], dict)
    assert "cell_object" in net_loaded.cell_types["L2_pyramidal"]
    assert "cell_metadata" in net_loaded.cell_types["L2_pyramidal"]
    assert net_loaded.cell_types["L2_pyramidal"]["cell_metadata"]["layer"] == "2"


def test_read_run_tutorial_json():
    """Test that the first tutorial Network for ERP can be loaded and ran without error."""
    net_url = (
        "https://raw.githubusercontent.com/jonescompneurolab/"
        "hnn-data/refs/heads/main/"
        "network-configurations/ERPYes100Trials.json"
    )
    net_fname = hnn_core_root / "param" / "ERPYes100Trials.json"
    if not net_fname.exists():
        urlretrieve(net_url, net_fname)

    # Test that Network can be created without error.
    net = read_network_configuration(net_fname)

    # Test that Network can be simulated without error.
    _ = simulate_dipole(net, tstop=2, n_trials=1, dt=0.5)
