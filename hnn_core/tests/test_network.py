# Authors: Mainak Jas <mainakjas@gmail.com>

from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest
import matplotlib.pyplot as plt

import hnn_core
from hnn_core import (
    CellResponse,
    Network,
    Params,
    calcium_model,
    duecker_ET_model,
    neymotin_2020_model,
    jones_2009_model,
    law_2021_model,
    read_params,
    simulate_dipole,
)
from hnn_core.cells_default import pyramidal
from hnn_core.network import (
    _check_global_synaptic_gains_uniformity,
    _create_cell_coords,
    _get_cell_index_by_synapse_type,
    pick_connection,
    pick_connection_from_dataframe,
)
from hnn_core.network_builder import NetworkBuilder
from hnn_core.network_models import add_erp_drives_to_jones_model
from hnn_core.viz import plot_dipole

hnn_core_root = Path(hnn_core.__file__).parent


def _build_base_network(use_dataframe=False):
    """Build the base network used by base_network / base_network parametrized"""
    params_fname = hnn_core_root / "param" / "default.json"
    params = read_params(params_fname)
    net = Network(params, legacy_mode=False, use_dataframe=use_dataframe)
    # add some basic local network connectivity
    # layer2 Pyr -> layer2 Pyr
    # layer5 Pyr -> layer5 Pyr
    for target_cell in ["L2_pyramidal", "L5_pyramidal"]:
        for receptor in ["nmda", "ampa"]:
            net.add_connection(
                target_cell,
                target_cell,
                loc="proximal",
                receptor=receptor,
                weight=5e-4,
                delay=net.delay,
                lamtha=3.0,
                allow_autapses=False,
            )
    # layer2 Basket -> layer2 Pyr
    # layer5 Basket -> layer5 Pyr
    for receptor in ["gabaa", "gabab"]:
        net.add_connection(
            src_gids="L2_basket",
            target_gids="L2_pyramidal",
            loc="soma",
            receptor=receptor,
            weight=5e-4,
            delay=net.delay,
            lamtha=50.0,
        )
        net.add_connection(
            src_gids="L5_basket",
            target_gids="L5_pyramidal",
            loc="soma",
            receptor=receptor,
            weight=5e-4,
            delay=net.delay,
            lamtha=70.0,
        )
    # layer2 Basket -> layer2 Basket (autapses allowed)
    net.add_connection(
        src_gids="L2_basket",
        target_gids="L2_basket",
        loc="soma",
        receptor="gabaa",
        weight=5e-4,
        delay=net.delay,
        lamtha=20.0,
    )

    # add arbitrary drives that contribute artificial cells to network
    net.add_evoked_drive(
        name="evdist1",
        mu=5.0,
        sigma=1.0,
        numspikes=1,
        location="distal",
        weights_ampa={"L2_basket": 0.1, "L2_pyramidal": 0.1},
    )
    net.add_evoked_drive(
        name="evprox1",
        mu=5.0,
        sigma=1.0,
        numspikes=1,
        location="proximal",
        weights_ampa={"L2_basket": 0.1, "L2_pyramidal": 0.1},
    )
    return net, params


@pytest.fixture(scope="class")
def base_network():
    """Base Network with connections and drives"""
    return _build_base_network(use_dataframe=False)


def test_create_cell_coords():
    layer_dict = _create_cell_coords(
        n_pyr_x=3, n_pyr_y=3, z_coord=1307.4, inplane_distance=1.0
    )
    assert set(layer_dict.keys()) == {
        "L5_bottom",
        "L2_bottom",
        "L5_mid",
        "L2_mid",
        "origin",
    }
    assert len(layer_dict["L2_bottom"]) == 9
    assert len(layer_dict["L5_bottom"]) == 9


@pytest.mark.parametrize("use_dataframe", [False, True])
@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2), (2, 3)])
def test_custom_network_coords(mesh_shape, fix_default_params, use_dataframe):
    params = fix_default_params

    # network with custom cell types and positions (an irregular one)
    custom_cell_types = {
        "L2_pyramidal": {
            "cell_object": pyramidal(cell_name="L2_pyramidal"),
            "cell_metadata": {
                "morpho_type": "pyramidal",
                "electro_type": "excitatory",
                "layer": "2",
                "zdist_origin": 1,
                "measure_dipole": True,
                "reference": "https://doi.org/10.7554/eLife.51214",
            },
        },
        "L5_pyramidal": {
            "cell_object": pyramidal(cell_name="L5_pyramidal"),
            "cell_metadata": {
                "morpho_type": "pyramidal",
                "electro_type": "excitatory",
                "layer": "5",
                "zdist_origin": 0,
                "measure_dipole": True,
                "reference": "https://doi.org/10.7554/eLife.51214",
            },
        },
    }
    custom_layer_dict = _create_cell_coords(
        n_pyr_x=mesh_shape[0],
        n_pyr_y=mesh_shape[1],
        z_coord=1307.4,
        inplane_distance=1.0,
    )
    custom_pos_dict = {
        "L2_pyramidal": custom_layer_dict["L2_bottom"],
        "L5_pyramidal": custom_layer_dict["L5_bottom"],
        "origin": custom_layer_dict["origin"],
    }
    if mesh_shape == (1, 1):
        with pytest.warns(
            UserWarning,
            match="Zero distance between cells of type 'L2_pyramidal' in the X",
        ):
            with pytest.warns(
                UserWarning,
                match="Zero distance between cells of type 'L2_pyramidal' in the Y",
            ):
                custom_net = Network(
                    params,
                    pos_dict=custom_pos_dict,
                    cell_types=custom_cell_types,
                    use_dataframe=use_dataframe,
                )
    else:
        custom_net = Network(
            params,
            pos_dict=custom_pos_dict,
            cell_types=custom_cell_types,
            use_dataframe=use_dataframe,
        )
    assert "L2_pyramidal" in custom_net.cell_types
    assert "L5_pyramidal" in custom_net.cell_types
    total_mesh_size = mesh_shape[0] * mesh_shape[1]
    assert len(custom_net.pos_dict["L2_pyramidal"]) == total_mesh_size
    assert custom_net.gid_ranges["L2_pyramidal"] == range(0, total_mesh_size)
    assert custom_net.gid_ranges["L5_pyramidal"] == range(
        total_mesh_size, 2 * total_mesh_size
    )

    # ALL types of drives to test interactions
    spike_data = {
        "drive_cell_1": [10.0, 20.0, 30.0],
        "drive_cell_2": [15.0, 25.0, 35.0],
    }
    weights_ampa = {"L2_pyramidal": 0.5, "L5_pyramidal": 0.5}
    custom_net.add_spike_train_drive(
        "test_drive",
        spike_data=spike_data,
        location="proximal",
        weights_ampa=weights_ampa,
        synaptic_delays=0.1,
        conn_seed=42,
    )

    # evoked drives
    custom_net.add_evoked_drive(
        "test_evprox",
        mu=40.0,
        sigma=5.0,
        numspikes=1,
        location="proximal",
        weights_ampa={"L2_pyramidal": 0.01, "L5_pyramidal": 0.01},
        synaptic_delays=0.1,
        event_seed=43,
    )

    custom_net.add_evoked_drive(
        "test_evdist",
        mu=60.0,
        sigma=5.0,
        numspikes=1,
        location="distal",
        weights_nmda={"L2_pyramidal": 0.01, "L5_pyramidal": 0.01},
        synaptic_delays=0.1,
        event_seed=44,
    )

    # poisson drive
    custom_net.add_poisson_drive(
        "test_poisson",
        tstart=0,
        tstop=40.0,
        rate_constant=10.0,
        location="proximal",
        weights_ampa={"L2_pyramidal": 0.001, "L5_pyramidal": 0.001},
        synaptic_delays=0.1,
        event_seed=45,
    )

    # bursty drive
    custom_net.add_bursty_drive(
        "test_bursty",
        tstart=0,
        tstop=40.0,
        location="proximal",
        burst_rate=1.0,
        burst_std=10.0,
        numspikes=2,
        spike_isi=10.0,
        weights_ampa={"L2_pyramidal": 0.001, "L5_pyramidal": 0.001},
        synaptic_delays=0.1,
        event_seed=46,
    )

    # drive properties and connectivity for custom
    assert "test_drive" in custom_net.external_drives
    drive = custom_net.external_drives["test_drive"]
    assert drive["type"] == "spike_train"
    assert drive["n_drive_cells"] == 2

    # checking if all new drives were added
    for drive_name in ["test_evprox", "test_evdist", "test_poisson", "test_bursty"]:
        assert drive_name in custom_net.external_drives

    # Pick_connection check in custom_net
    if use_dataframe == False:
        conn_indices = pick_connection(net=custom_net, src_gids="test_drive")
    else:
        conn_indices = pick_connection_from_dataframe(
            net=custom_net, src_gids="test_drive"
        )
    assert len(conn_indices) > 0

    # checking drives and check events
    custom_net._instantiate_drives(tstop=40.0)
    assert len(custom_net.external_drives["test_drive"]["events"]) > 0
    assert len(custom_net.external_drives["test_drive"]["events"][0]) == 2

    # seeing if custom network can run simulations
    dipole_custom = simulate_dipole(custom_net, tstop=50.0, dt=0.5, n_trials=1)
    assert dipole_custom is not None
    assert len(dipole_custom[0].times) > 0
    assert np.all(np.isfinite(dipole_custom[0].data["agg"]))


def test_custom_network_coords_degenerate_dimension(fix_default_params):
    """Test warning/fallback when pos_dict has no spread in X and/or Y"""
    params = fix_default_params

    custom_cell_types = {
        "L2_pyramidal": {
            "cell_object": pyramidal(cell_name="L2_pyramidal"),
            "cell_metadata": {
                "morpho_type": "pyramidal",
                "electro_type": "excitatory",
                "layer": "2",
                "zdist_origin": 1,
                "measure_dipole": True,
                "reference": "https://doi.org/10.7554/eLife.51214",
            },
        },
    }

    # Single cell: no spread in either X or Y -> both dimensions warn, and
    # in-plane distance falls back to the mean of the two overridden 1.0 values
    single_cell_pos_dict = {
        "L2_pyramidal": [(0.0, 0.0, 0.0)],
        "origin": (0.0, 0.0, 0.0),
    }
    with pytest.warns(
        UserWarning, match="Zero distance between cells of type 'L2_pyramidal' in the X"
    ):
        with pytest.warns(
            UserWarning,
            match="Zero distance between cells of type 'L2_pyramidal' in the Y",
        ):
            net = Network(
                params,
                pos_dict=single_cell_pos_dict,
                cell_types=custom_cell_types,
            )
    assert np.isclose(net._inplane_distance, 1.0)

    # Cells in a line along Y only: X has no spread, Y does -> only X warns,
    # and the resulting in-plane distance takes the Y spacing into account
    line_pos_dict = {
        "L2_pyramidal": [(0.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 6.0, 0.0)],
        "origin": (0.0, 0.0, 0.0),
    }
    with pytest.warns(
        UserWarning, match="Zero distance between cells of type 'L2_pyramidal' in the X"
    ):
        net_line = Network(
            params,
            pos_dict=line_pos_dict,
            cell_types=custom_cell_types,
        )
    # mean of overridden X diff (1.0) and actual Y diffs (3.0, 3.0)
    assert np.isclose(net_line._inplane_distance, np.mean([1.0, 3.0, 3.0]))

    # Well-formed grid: no warnings should be raised
    grid_pos_dict = {
        "L2_pyramidal": [
            (0.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            (0.0, 2.0, 0.0),
            (2.0, 2.0, 0.0),
        ],
        "origin": (0.0, 0.0, 0.0),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        net_grid = Network(
            params,
            pos_dict=grid_pos_dict,
            cell_types=custom_cell_types,
        )
    assert np.isclose(net_grid._inplane_distance, 2.0)


def test_custom_network_coords_validation(fix_default_params):
    """Test input validation of custom pos_dict/cell_types in Network"""
    params = fix_default_params

    custom_cell_types = {
        "L2_pyramidal": {
            "cell_object": pyramidal(cell_name="L2_pyramidal"),
            "cell_metadata": {
                "morpho_type": "pyramidal",
                "electro_type": "excitatory",
                "zdist_origin": 1,
                "layer": "2",
                "measure_dipole": True,
                "reference": "https://doi.org/10.7554/eLife.51214",
            },
        },
    }
    custom_layer_dict = _create_cell_coords(
        n_pyr_x=2, n_pyr_y=2, z_coord=1307.4, inplane_distance=1.0
    )
    custom_pos_dict = {
        "L2_pyramidal": custom_layer_dict["L2_bottom"],
        "origin": custom_layer_dict["origin"],
    }

    # cell_types provided without pos_dict
    with pytest.raises(ValueError, match="you must also provide a custom 'pos_dict'"):
        Network(params, cell_types=custom_cell_types)

    # pos_dict provided without cell_types
    with pytest.raises(ValueError, match="you must also provide custom 'cell_types'"):
        Network(params, pos_dict=custom_pos_dict)

    with pytest.raises(ValueError, match="Origin must be defined"):
        custom_pos_dict_no_origin = {
            "L2_pyramidal": custom_layer_dict["L2_bottom"],
        }
        Network(
            params, pos_dict=custom_pos_dict_no_origin, cell_types=custom_cell_types
        )

    # cell_types has a key not present in pos_dict
    cell_types_extra_key = deepcopy(custom_cell_types)
    cell_types_extra_key["L5_pyramidal"] = deepcopy(custom_cell_types["L2_pyramidal"])
    with pytest.raises(
        ValueError, match="All keys of 'pos_dict' must be present in 'cell_types'"
    ):
        Network(params, pos_dict=custom_pos_dict, cell_types=cell_types_extra_key)

    with pytest.raises(ValueError, match="zdist_origin must be defined"):
        cell_types_no_zdist = {
            "L2_pyramidal": {
                "cell_object": pyramidal(cell_name="L2_pyramidal"),
                "cell_metadata": {
                    "morpho_type": "pyramidal",
                    "electro_type": "excitatory",
                    "layer": "2",
                    "measure_dipole": True,
                    "reference": "https://doi.org/10.7554/eLife.51214",
                },
            },
        }
        Network(params, pos_dict=custom_pos_dict, cell_types=cell_types_no_zdist)

    # Test successful run
    Network(params, pos_dict=custom_pos_dict, cell_types=custom_cell_types)


# `neymotin_2020_model` is used explicitly here for testing params etc., so its fixture
# is not used here intentionally.
@pytest.mark.parametrize("use_dataframe", [False, True])
def test_network_models(
    use_dataframe, fix_net_law_2021, fix_net_calcium, fix_net_duecker_ET
):
    """Test model instantiations of the network object"""
    # Law 2021 model
    # ----------------------------------------------------------------------------------
    # Make sure critical biophysics for Law model are updated
    net_law, _ = fix_net_law_2021()
    # instantiate drive events for NetworkBuilder
    net_law._instantiate_drives(
        tstop=net_law._params["tstop"], n_trials=net_law._params["N_trials"]
    )

    for cell_name in ["L5_pyramidal", "L2_pyramidal"]:
        assert (
            net_law.cell_types[cell_name]["cell_object"].synapses["gabab"]["tau1"]
            == 45.0
        )
        assert (
            net_law.cell_types[cell_name]["cell_object"].synapses["gabab"]["tau2"]
            == 200.0
        )

    # Check add_default_erp() and input arguments to neymotin_2020_model
    # ----------------------------------------------------------------------------------
    params_fname = hnn_core_root / "param" / "default.json"
    net_default = neymotin_2020_model(use_dataframe=use_dataframe)
    net_params_str = neymotin_2020_model(
        use_dataframe=use_dataframe, params=str(params_fname)
    )
    assert net_default == net_params_str
    net_params_path = neymotin_2020_model(
        use_dataframe=use_dataframe, params=params_fname
    )
    assert net_default == net_params_path
    net_params_dict = neymotin_2020_model(
        use_dataframe=use_dataframe, params=read_params(params_fname)
    )
    assert net_default == net_params_dict
    net_params_none = neymotin_2020_model(use_dataframe=use_dataframe, params=None)
    assert net_default == net_params_none

    with pytest.warns(
        FutureWarning, match="add_erp_drives_to_jones_model is deprecated"
    ):
        with pytest.raises(TypeError, match="net must be"):
            add_erp_drives_to_jones_model(net="invalid_input")
        with pytest.raises(TypeError, match="tstart must be"):
            add_erp_drives_to_jones_model(net=net_default, tstart="invalid_input")
    n_conn = len(net_default.connectivity)
    # df testing
    n_conn_df = net_default.connectivity_df["conn_idx"].nunique()

    for cell_name in ["L5_pyramidal", "L2_pyramidal"]:
        assert len(net_default.pos_dict[cell_name]) == 100
    with pytest.warns(
        FutureWarning, match="add_erp_drives_to_jones_model is deprecated"
    ):
        add_erp_drives_to_jones_model(net_default)
    for drive_name in ["evdist1", "evprox1", "evprox2"]:
        assert drive_name in net_default.external_drives.keys()
    # 14 drive connections are added as follows: evdist1: 3 ampa + 3 nmda,
    # evprox1: 4 ampa, evprox2: 4 ampa
    if use_dataframe == False:
        assert len(net_default.connectivity) == n_conn + 14
    else:
        assert net_default.connectivity_df["conn_idx"].nunique() == n_conn_df + 14

    # Calcium model
    # ----------------------------------------------------------------------------------
    # Ensure distant dependent calcium gbar
    net_calcium, _ = fix_net_calcium()
    # instantiate drive events for NetworkBuilder
    net_calcium._instantiate_drives(
        tstop=net_calcium._params["tstop"], n_trials=net_calcium._params["N_trials"]
    )
    network_builder = NetworkBuilder(net_calcium)
    gid = net_calcium.gid_ranges["L5_pyramidal"][0]
    for section_name, section in network_builder._cells[gid]._nrn_sections.items():
        # Section endpoints where seg.x == 0.0 or 1.0 don't have 'ca' mech
        ca_gbar = [
            seg.__getattribute__("ca").gbar for seg in list(section.allseg())[1:-1]
        ]
        na_gbar = [
            seg.__getattribute__("hh2").gnabar for seg in list(section.allseg())[1:-1]
        ]
        k_gbar = [
            seg.__getattribute__("hh2").gkbar for seg in list(section.allseg())[1:-1]
        ]

        # Ensure positive distance dependent calcium gbar with plateau
        if section_name == "apical_tuft":
            assert np.all(np.diff(ca_gbar) == 0)
        else:
            assert np.all(np.diff(ca_gbar) > 0)

        # Ensure negative distance dependent sodium gbar with plateau
        if section_name == "apical_2":
            assert np.all(np.diff(na_gbar[0:3]) < 0)
            assert np.all(np.diff(na_gbar[3:]) == 0)
        elif section_name == "apical_tuft":
            assert np.all(np.diff(na_gbar) == 0)
        else:
            assert np.all(np.diff(na_gbar) < 0)

        # Ensure negative exponential distance dependent K gbar
        assert np.all(np.diff(k_gbar) < 0)
        assert np.all(np.diff(k_gbar, n=2) > 0)  # positive 2nd derivative

    # Duecker model biophysics
    # ----------------------------------------------------------------------------------
    net_duecker, _ = fix_net_duecker_ET()
    assert (
        net_duecker.cell_types["L5_inhibitory"]["cell_metadata"]["morpho_type"]
        == "interneuron"
    )
    for cell_name in ["L5_pyramidal", "L2_pyramidal"]:
        assert (
            net_duecker.cell_types[cell_name]["cell_object"].synapses["nmda"][
                "mechname"
            ]
            == "NMDA_gao2021"
        )
        assert (
            "gbar_SKv3_1_hay2011"
            in net_duecker.cell_types[cell_name]["cell_object"]
            .sections["basal_2"]
            .mechs["SKv3_1_hay2011"]
            .keys()
        )


def test_model_variant_read_from_params(fix_default_params):
    """Test that Duecker 'model_variant' survives read_params"""
    duecker_params_fname = hnn_core_root / "param" / "default_duecker_ET.json"
    params = read_params(duecker_params_fname)
    assert params["model_variant"] == "duecker_ET_model"

    # param files of models that predate 'model_variant' don't define it
    assert "model_variant" not in fix_default_params


def test_model_variant_survives_non_duecker_params(fix_default_params):
    """Test that 'model_variant' is kept for models that use the legacy defaults"""
    params_input = dict(fix_default_params)
    params_input["model_variant"] = "law_2021_model"
    params = Params(params_input)
    assert params["model_variant"] == "law_2021_model"

    # so the params are rejected by models other than the one they declare
    with pytest.raises(ValueError, match="used for neymotin_2020_model"):
        neymotin_2020_model(params=params, mesh_shape=(3, 3))


def test_model_variant_matches_network(fix_default_params):
    """Test that a mismatch between param file and network model is caught"""
    duecker_params_fname = hnn_core_root / "param" / "default_duecker_ET.json"
    duecker_params = read_params(duecker_params_fname)
    neymo_params = fix_default_params
    mesh_shape = (3, 3)

    # default call assigns model_variant correctly
    net_duecker = duecker_ET_model(mesh_shape=mesh_shape)
    assert net_duecker._model_variant == "duecker_ET_model"

    net_neymotin = neymotin_2020_model(mesh_shape=mesh_shape)
    assert net_neymotin._model_variant == "neymotin_2020_model"

    # duecker_ET_model parameters used for neymotin_2020_model
    with pytest.raises(ValueError, match="used for neymotin_2020_model"):
        neymotin_2020_model(params=duecker_params, mesh_shape=mesh_shape)

    # if user uses parameters that explicitly define model_variant as neymotin_2020_model
    params = neymo_params.copy()
    params["model_variant"] = "neymotin_2020_model"
    with pytest.raises(ValueError, match="used for duecker_ET_model"):
        duecker_ET_model(params=params, mesh_shape=mesh_shape)

    # a random model_variant name is rejected
    params = neymo_params.copy()
    params["model_variant"] = "model"
    with pytest.raises(ValueError, match="used for neymotin_2020_model"):
        neymotin_2020_model(params=params, mesh_shape=mesh_shape)

    # if user uses a json file that has the right model variant,
    # but cell types mismatch
    params = neymo_params.copy()
    params["model_variant"] = "duecker_ET_model"  # pretend it's a duecker_ET_model
    with pytest.raises(ValueError, match="used for neymotin_2020_model"):
        neymotin_2020_model(params=params, mesh_shape=mesh_shape)

    # if creating duecker_ET_model without model_variant
    params = duecker_params.copy()
    del params["model_variant"]
    with pytest.raises(ValueError, match="'model_variant' is required"):
        duecker_ET_model(params=params, mesh_shape=mesh_shape)

    # Using params that predate 'model_variant' (such as `param/default.json`) still
    # build the network in a way that contains its model_variant
    assert (
        neymotin_2020_model(params=neymo_params, mesh_shape=mesh_shape)._model_variant
        == "neymotin_2020_model"
    )
    assert (
        calcium_model(params=neymo_params, mesh_shape=mesh_shape)._model_variant
        == "calcium_model"
    )
    assert (
        law_2021_model(params=neymo_params, mesh_shape=mesh_shape)._model_variant
        == "law_2021_model"
    )


@pytest.mark.parametrize(
    "network_model, fix_net_model",
    [
        (neymotin_2020_model, "fix_net_neymotin_2020"),
        (law_2021_model, "fix_net_law_2021"),
        (calcium_model, "fix_net_calcium"),
        (duecker_ET_model, "fix_net_duecker_ET"),
    ],
)
def test_network_models_cell_params(
    network_model, fix_net_model, fix_default_params, request
):
    """Test that the network models check the cell types defined in params"""
    mesh_shape = (3, 3)
    net_model = request.getfixturevalue(fix_net_model)
    _, net_customizations = net_model(reduced=True)
    short_inh_name_suffix = net_customizations["short_inh_name_suffix"]

    if network_model == duecker_ET_model:
        duecker_params_fname = hnn_core_root / "param" / "default_duecker_ET.json"
        default_params = read_params(duecker_params_fname)
    else:
        default_params = fix_default_params

    # law_2021_model and calcium_model inherit the check from the
    # neymotin_2020_model network they are built on
    for cell_name in [
        "L2Pyr",
        "L5Pyr",
        f"L2{short_inh_name_suffix}",
        f"L5{short_inh_name_suffix}",
    ]:
        params = default_params.copy()
        for key in [key for key in params if cell_name in key]:
            del params[key]
        with pytest.raises(ValueError, match="No parameters found for"):
            network_model(params=params, mesh_shape=mesh_shape)


def test_duecker_ET_model_basket_swap_params():
    """Test that duecker_ET_model checks the cell types defined in params"""
    duecker_params_fname = hnn_core_root / "param" / "default_duecker_ET.json"
    duecker_params = read_params(duecker_params_fname)
    mesh_shape = (3, 3)

    # basket cells are replaced by interneurons in this network
    for cell_name in ["L2Basket", "L5Basket"]:
        params = duecker_params.copy()
        params[f"gbar_{cell_name}_L2Pyr_gabaa"] = 0.0
        with pytest.raises(ValueError, match="Parameters found for"):
            duecker_ET_model(params=params, mesh_shape=mesh_shape)


@pytest.mark.parametrize(
    "fix_net_model", ["fix_net_neymotin_2020", "fix_net_duecker_ET"]
)
@pytest.mark.parametrize("mesh_shape", [(1, 1), (3, 3), (10, 10)])
def test_network_cell_positions(fix_net_model, mesh_shape, request):
    """ "Test manipulation of cell positions in the network object"""
    net_model = request.getfixturevalue(fix_net_model)

    # Setup our network, default params, and expected post-change params
    # ----------------------------------------------------------------------------------
    net, _ = net_model(add_erp_drives=True, mesh_shape=mesh_shape)
    default_inplane_distance = 1.0  # default
    default_layer_separation = 1307.4  # default
    assert np.isclose(net._inplane_distance, default_inplane_distance)  # check default
    assert np.isclose(net._layer_separation, default_layer_separation)  # check default

    initial_origin = net.pos_dict["origin"]
    # capture pre-reset X/Y positions of both cell types and drives, so that we
    # can later confirm they are scaled
    initial_cell_xy = {
        cell_type: np.array(net.pos_dict[cell_type])[:, :2]
        for cell_type in net.cell_types
    }
    initial_drive_xy = {
        drive_name: np.array(net.pos_dict[drive_name])[:, :2]
        for drive_name in net.external_drives
    }

    # setup new main parameter values
    new_inplane_distance = 2.1
    new_layer_separation = 1138.0

    # precompute the XY scaling and our newly expected values
    xy_scaling = new_inplane_distance / default_inplane_distance
    expected_origin = (
        initial_origin[0] * xy_scaling,
        initial_origin[1] * xy_scaling,
        initial_origin[2],
    )

    # Apply changes, and test that everything comes out as expected
    # ----------------------------------------------------------------------------------
    # check that in-plane distance changes, but layer separation does NOT change
    net.update_cell_positions(inplane_distance=new_inplane_distance)
    assert np.isclose(net._inplane_distance, new_inplane_distance)
    assert np.isclose(net._layer_separation, default_layer_separation)

    # check that now, both have changed
    net.update_cell_positions(layer_separation=new_layer_separation)
    assert np.isclose(net._inplane_distance, new_inplane_distance)
    assert np.isclose(net._layer_separation, new_layer_separation)

    # check origin: X/Y scale by the same ratio as the cell grid, Z is unchanged
    assert np.allclose(net.pos_dict["origin"], expected_origin)

    # check that each cell type's X/Y positions scale by the same ratio as the
    # origin, and that Z follows its own zdist_origin metadata, not a single
    # shared value
    for cell_type in net.cell_types.keys():
        expected_cell_xy = initial_cell_xy[cell_type] * xy_scaling
        actual_cell_xy = np.array(net.pos_dict[cell_type])[:, :2]
        assert np.allclose(actual_cell_xy, expected_cell_xy)

        expected_cell_z = (
            net.cell_types[cell_type]["cell_metadata"]["zdist_origin"]
            * new_layer_separation
        )
        actual_cell_z = np.array(net.pos_dict[cell_type])[:, 2]
        assert np.allclose(actual_cell_z, expected_cell_z)

    # Check that drive cells' X/Y positions are likewise updated: since drives
    # always sit at the network origin, their new X/Y must match the new origin.
    #
    # As the network dimensions increase, so does the center-of-mass of the
    # grid points, which is where all hnn drives should be located. The lamtha-
    # dependent weights and delays of the drives are calculated with respect to
    # this origin.
    for drive_name in net.external_drives:
        actual_drive_cells_xy = np.array(net.pos_dict[drive_name])[:, :2]
        # every drive cell's X/Y must match the origin's X/Y exactly
        for drive_cell_xy in actual_drive_cells_xy:
            assert np.allclose(drive_cell_xy, expected_origin[:2])

        if not mesh_shape == (1, 1):
            # and confirm they actually moved from their pre-reset positions
            assert not np.allclose(actual_drive_cells_xy, initial_drive_xy[drive_name])

    # Input validation
    # ------------------------------------------------------------------------------
    with pytest.raises(ValueError, match="At least one of inplane_distance"):
        net.update_cell_positions()

    with pytest.raises(ValueError, match="In-plane distance must be positive"):
        net.update_cell_positions(inplane_distance=0.0)
    with pytest.raises(ValueError, match="Layer separation must be positive"):
        net.update_cell_positions(layer_separation=0.0)

    with pytest.raises(TypeError, match="inplane_distance must be an instance of"):
        net.update_cell_positions(inplane_distance=f"{new_inplane_distance}")
    with pytest.raises(TypeError, match="layer_separation must be an instance of"):
        net.update_cell_positions(layer_separation=[new_layer_separation])

    # A NaN or zero current in-plane distance means the network is in a bad
    # state and update_cell_positions should refuse to guess a scaling factor
    net_bad, _ = net_model(mesh_shape=mesh_shape)
    net_bad._inplane_distance = np.nan
    with pytest.raises(ValueError, match="Cannot reset cell positions"):
        net_bad.update_cell_positions(inplane_distance=new_inplane_distance)
    net_bad._inplane_distance = 0.0
    with pytest.raises(ValueError, match="Cannot reset cell positions"):
        net_bad.update_cell_positions(inplane_distance=new_inplane_distance)

    # Sequential relative resets must compose the same as a single direct
    # reset from the original network, since update_cell_positions always
    # scales relative to the *current* net._inplane_distance
    # ------------------------------------------------------------------------------
    net_direct, _ = net_model(add_erp_drives=True, mesh_shape=mesh_shape)
    net_direct.update_cell_positions(inplane_distance=8.0, layer_separation=3000.0)

    net_sequential, _ = net_model(add_erp_drives=True, mesh_shape=mesh_shape)
    net_sequential.update_cell_positions(inplane_distance=4.1, layer_separation=1531.0)
    net_sequential.update_cell_positions(inplane_distance=8.0, layer_separation=3000.0)

    # Check cell types
    for cell_type in net_direct.cell_types:
        assert_allclose(
            np.array(net_sequential.pos_dict[cell_type]),
            np.array(net_direct.pos_dict[cell_type]),
        )
    # Check origin
    assert_allclose(
        np.array(net_sequential.pos_dict["origin"]),
        np.array(net_direct.pos_dict["origin"]),
    )
    # Check drives
    for drive_name in net_direct.external_drives:
        assert_allclose(
            np.array(net_sequential.pos_dict[drive_name]),
            np.array(net_direct.pos_dict[drive_name]),
        )


@pytest.mark.parametrize(
    "model_name", ["neymotin_2020_model", "duecker_ET_model", "custom_pos_dict"]
)
@pytest.mark.parametrize("mesh_shape", [(3, 3), (10, 10)])
def test_network_reset_to_original_cell_positions(
    model_name, mesh_shape, fix_default_params
):
    """Test that Network._reset_to_original_cell_positions restores positions.

    ``neymotin_2020_model`` exercises the default-network branch of the Network
    constructor (hard-coded in-plane distance and layer separation), while
    ``duecker_ET_model`` and the hand-built network exercise the custom
    ``pos_dict``/``cell_types`` branch, where those quantities are instead derived
    from the provided positions.
    """
    # Setup
    # ----------------------------------------------------------------------------------
    if model_name == "neymotin_2020_model":
        # default-network branch, with drives created at construction time
        net = neymotin_2020_model(add_erp_drives=True, mesh_shape=mesh_shape)
        expected_inplane_distance = 1.0
        expected_layer_separation = 1307.4
    elif model_name == "duecker_ET_model":
        # custom pos_dict branch; this model has no drives of its own, so add a
        # simple proximal evoked drive targeting every one of its cell types
        net = duecker_ET_model(mesh_shape=mesh_shape)
        net.add_evoked_drive(
            "evprox_test",
            mu=20.0,
            sigma=3.0,
            numspikes=1,
            location="proximal",
            weights_ampa={cell_type: 0.01 for cell_type in net.cell_types},
            synaptic_delays={cell_type: 0.1 for cell_type in net.cell_types},
        )
        expected_inplane_distance = 1.0
        expected_layer_separation = 1307.4
    else:
        # custom pos_dict branch, with a non-default grid, so that the values which
        # get restored are demonstrably the *derived* ones and not the hard-coded
        # Network defaults
        expected_inplane_distance = 2.5
        expected_layer_separation = 900.0
        layer_dict = _create_cell_coords(
            n_pyr_x=mesh_shape[0],
            n_pyr_y=mesh_shape[1],
            z_coord=expected_layer_separation,
            inplane_distance=expected_inplane_distance,
        )
        custom_cell_types = {
            "L2_pyramidal": {
                "cell_object": pyramidal(cell_name="L2_pyramidal"),
                "cell_metadata": {
                    "morpho_type": "pyramidal",
                    "electro_type": "excitatory",
                    "zdist_origin": 1,
                    "layer": "2",
                    "measure_dipole": True,
                    "reference": "https://doi.org/10.7554/eLife.51214",
                },
            },
        }
        custom_pos_dict = {
            "L2_pyramidal": layer_dict["L2_bottom"],
            "origin": layer_dict["origin"],
        }
        net = Network(
            fix_default_params,
            pos_dict=custom_pos_dict,
            cell_types=custom_cell_types,
        )
        net.add_evoked_drive(
            "evprox_test",
            mu=20.0,
            sigma=3.0,
            numspikes=1,
            location="proximal",
            weights_ampa={cell_type: 0.01 for cell_type in net.cell_types},
            synaptic_delays={cell_type: 0.1 for cell_type in net.cell_types},
        )

    # The snapshot taken at construction time must match the network's live state
    assert np.isclose(net._original_inplane_distance, expected_inplane_distance)
    assert np.isclose(net._original_layer_separation, expected_layer_separation)
    assert np.isclose(net._inplane_distance, expected_inplane_distance)
    assert np.isclose(net._layer_separation, expected_layer_separation)

    original_pos_dict = deepcopy(net.pos_dict)

    # A single update-then-reset round trip restores everything
    # ----------------------------------------------------------------------------------
    net.update_cell_positions(
        inplane_distance=expected_inplane_distance * 3.7,
        layer_separation=expected_layer_separation * 0.6,
    )
    assert not np.isclose(net._inplane_distance, expected_inplane_distance)
    assert not np.isclose(net._layer_separation, expected_layer_separation)

    net._reset_to_original_cell_positions()
    assert np.isclose(net._inplane_distance, expected_inplane_distance)
    assert np.isclose(net._layer_separation, expected_layer_separation)
    assert set(net.pos_dict.keys()) == set(original_pos_dict.keys())
    for key in original_pos_dict:
        assert_allclose(np.array(net.pos_dict[key]), np.array(original_pos_dict[key]))

    # Repeated resets are idempotent, and resetting works after several updates
    # ----------------------------------------------------------------------------------
    net._reset_to_original_cell_positions()
    assert set(net.pos_dict.keys()) == set(original_pos_dict.keys())
    for key in original_pos_dict:
        assert_allclose(np.array(net.pos_dict[key]), np.array(original_pos_dict[key]))

    net.update_cell_positions(inplane_distance=7.0)
    net.update_cell_positions(layer_separation=2000.0)
    net.update_cell_positions(inplane_distance=0.5, layer_separation=42.0)
    net._reset_to_original_cell_positions()
    assert np.isclose(net._inplane_distance, expected_inplane_distance)
    assert np.isclose(net._layer_separation, expected_layer_separation)
    assert set(net.pos_dict.keys()) == set(original_pos_dict.keys())
    for key in original_pos_dict:
        assert_allclose(np.array(net.pos_dict[key]), np.array(original_pos_dict[key]))

    # Test that drives are repositioned correctly by _reset_to_original_cell_positions.
    # ----------------------------------------------------------------------------------
    assert len(net.external_drives) > 0

    original_origin = deepcopy(net.pos_dict["origin"])
    original_drive_pos = {
        drive_name: deepcopy(net.pos_dict[drive_name])
        for drive_name in net.external_drives
    }

    net.update_cell_positions(inplane_distance=5.0, layer_separation=500.0)
    # drives sit at the origin, so they must have moved along with it
    for drive_name in net.external_drives:
        assert not np.allclose(
            np.array(net.pos_dict[drive_name]), np.array(original_drive_pos[drive_name])
        )

    net._reset_to_original_cell_positions()
    assert_allclose(np.array(net.pos_dict["origin"]), np.array(original_origin))
    for drive_name in net.external_drives:
        assert_allclose(
            np.array(net.pos_dict[drive_name]),
            np.array(original_drive_pos[drive_name]),
        )
        # every drive cell must sit exactly at the restored origin
        for drive_cell_pos in net.pos_dict[drive_name]:
            assert_allclose(np.array(drive_cell_pos), np.array(original_origin))

    # A drive added *after* construction is not in the original snapshot, but must
    # still be present and repositioned to the restored origin after a reset
    net.update_cell_positions(inplane_distance=9.0)
    net.add_evoked_drive(
        "evprox_late",
        mu=20.0,
        sigma=3.0,
        numspikes=1,
        location="proximal",
        weights_ampa={cell_type: 0.01 for cell_type in net.cell_types},
        synaptic_delays={cell_type: 0.1 for cell_type in net.cell_types},
    )
    net._reset_to_original_cell_positions()
    assert "evprox_late" in net.pos_dict
    assert (
        len(net.pos_dict["evprox_late"])
        == net.external_drives["evprox_late"]["n_drive_cells"]
    )
    for drive_cell_pos in net.pos_dict["evprox_late"]:
        assert_allclose(np.array(drive_cell_pos), np.array(original_origin))


@pytest.mark.parametrize(
    "fix_net_model,use_dataframe",
    [
        ("fix_net_neymotin_2020", False),
        ("fix_net_neymotin_2020", True),
        ("fix_net_duecker_ET", False),
    ],
)
def test_network_drives(fix_default_params, fix_net_model, request, use_dataframe):
    """Test manipulation of drives in the network object."""
    with pytest.raises(TypeError, match="params must be an instance of dict"):
        Network("hello")

    params = fix_default_params
    net_model = request.getfixturevalue(fix_net_model)
    net, net_customizations = net_model(
        **({"use_dataframe": True} if use_dataframe else {})
    )
    inh_name_suffix = net_customizations["inh_name_suffix"]
    short_inh_name_suffix = net_customizations["short_inh_name_suffix"]

    # add all drives explicitly and ensure that the expected number of drive
    # cells get instantiated for each case
    n_drive_cells_list = list()

    # use erp drive sequence
    n_drive_cells = "n_cells"
    n_drive_cells_list.append(n_drive_cells)
    drive_weights = dict()
    drive_weights["evdist1"] = {
        f"L2_{inh_name_suffix}": 0.01,
        "L2_pyramidal": 0.02,
        "L5_pyramidal": 0.03,
    }
    drive_delays = dict()
    drive_delays["evdist1"] = {
        f"L2_{inh_name_suffix}": 0.1,
        "L2_pyramidal": 0.2,
        "L5_pyramidal": 0.3,
    }
    net.add_evoked_drive(
        name="evdist1",
        mu=63.53,
        sigma=3.85,
        numspikes=1,
        location="distal",
        n_drive_cells=n_drive_cells,
        cell_specific=True,
        weights_ampa=drive_weights["evdist1"],
        weights_nmda=drive_weights["evdist1"],
        synaptic_delays=drive_delays["evdist1"],
        event_seed=274,
    )

    n_drive_cells = "n_cells"
    n_drive_cells_list.append(n_drive_cells)
    drive_weights["evprox1"] = {
        f"L2_{inh_name_suffix}": 0.04,
        "L2_pyramidal": 0.05,
        f"L5_{inh_name_suffix}": 0.06,
        "L5_pyramidal": 0.07,
    }
    drive_delays["evprox1"] = {
        f"L2_{inh_name_suffix}": 0.4,
        "L2_pyramidal": 0.5,
        f"L5_{inh_name_suffix}": 0.6,
        "L5_pyramidal": 0.7,
    }
    net.add_evoked_drive(
        name="evprox1",
        mu=26.61,
        sigma=2.47,
        numspikes=1,
        location="proximal",
        n_drive_cells=n_drive_cells,
        cell_specific=True,
        weights_ampa=drive_weights["evprox1"],
        weights_nmda=drive_weights["evprox1"],
        synaptic_delays=drive_delays["evprox1"],
        event_seed=544,
    )

    n_drive_cells = "n_cells"
    n_drive_cells_list.append(n_drive_cells)
    drive_weights["evprox2"] = {
        f"L2_{inh_name_suffix}": 0.08,
        "L2_pyramidal": 0.09,
        f"L5_{inh_name_suffix}": 0.1,
        "L5_pyramidal": 0.11,
    }
    drive_delays["evprox2"] = {
        f"L2_{inh_name_suffix}": 0.8,
        "L2_pyramidal": 0.9,
        f"L5_{inh_name_suffix}": 1.0,
        "L5_pyramidal": 1.1,
    }
    net.add_evoked_drive(
        name="evprox2",
        mu=137.12,
        sigma=8.33,
        numspikes=1,
        location="proximal",
        n_drive_cells=n_drive_cells,
        cell_specific=True,
        weights_ampa=drive_weights["evprox2"],
        weights_nmda=drive_weights["evprox2"],
        synaptic_delays=drive_delays["evprox2"],
        event_seed=814,
    )

    # add an bursty drive as well
    n_drive_cells = 10
    n_drive_cells_list.append(n_drive_cells)
    drive_weights["bursty1"] = {
        f"L2_{inh_name_suffix}": 0.12,
        "L2_pyramidal": 0.13,
        f"L5_{inh_name_suffix}": 0.14,
        "L5_pyramidal": 0.15,
    }
    drive_delays["bursty1"] = {
        f"L2_{inh_name_suffix}": 1.2,
        "L2_pyramidal": 1.3,
        f"L5_{inh_name_suffix}": 1.4,
        "L5_pyramidal": 1.5,
    }
    net.add_bursty_drive(
        name="bursty1",
        tstart=10.0,
        tstart_std=0.5,
        tstop=40,
        location="proximal",
        burst_rate=100.0,
        burst_std=0.0,
        numspikes=2,
        spike_isi=1.0,
        n_drive_cells=n_drive_cells,
        cell_specific=False,
        weights_ampa=drive_weights["bursty1"],
        weights_nmda=drive_weights["bursty1"],
        synaptic_delays=drive_delays["bursty1"],
        event_seed=4,
    )

    # add poisson drive as well
    n_drive_cells = "n_cells"
    n_drive_cells_list.append(n_drive_cells)
    drive_weights["poisson1"] = {
        f"L2_{inh_name_suffix}": 0.16,
        "L2_pyramidal": 0.17,
        "L5_pyramidal": 0.18,
    }
    drive_delays["poisson1"] = {
        f"L2_{inh_name_suffix}": 1.6,
        "L2_pyramidal": 1.7,
        "L5_pyramidal": 1.8,
    }
    net.add_poisson_drive(
        name="poisson1",
        tstart=10.0,
        tstop=40.0,
        rate_constant=50.0,
        location="distal",
        n_drive_cells=n_drive_cells,
        cell_specific=True,
        weights_ampa=drive_weights["poisson1"],
        weights_nmda=drive_weights["poisson1"],
        synaptic_delays=drive_delays["poisson1"],
        event_seed=4,
    )

    # instantiate drive events for NetworkBuilder
    net._instantiate_drives(tstop=params["tstop"], n_trials=params["N_trials"])
    network_builder = NetworkBuilder(net)  # needed to instantiate cells

    # Assert that params are conserved across Network initialization, but only for
    # Neymotin (params are different for Duecker model)
    if net._model_variant != "duecker_ET_model":
        for p in params:
            assert len(params) == len(net._params)
            assert params[p] == net._params[p]
    print(network_builder)
    print(network_builder._cells[:2])

    # Assert that proper number/types of gids are created for Network drives
    dns_from_gids = [
        name for name in net.gid_ranges.keys() if name not in net.cell_types
    ]
    assert (
        sorted(dns_from_gids)
        == sorted(net.external_drives.keys())
        == sorted(drive_weights.keys())
    )
    for dn in dns_from_gids:
        n_drive_cells = net.external_drives[dn]["n_drive_cells"]
        assert len(net.gid_ranges[dn]) == n_drive_cells

    # Source gids should be assigned in order according to net.cell_types
    # For a cell-specific drive, connections are made between disjoint sets of
    # source gids by target type
    drive_src_list = list()
    for target_type in net.cell_types:
        if use_dataframe == False:
            conn_idxs = pick_connection(
                net, src_gids="evprox1", target_gids=target_type
            )
            src_set = set()
            for conn_idx in conn_idxs:
                src_set.update(net.connectivity[conn_idx]["src_gids"])
        else:
            conn_idxs = pick_connection_from_dataframe(
                net, src_gids="evprox1", target_gids=target_type
            )
            src_set = set(
                net.connectivity_df.loc[
                    net.connectivity_df["conn_idx"].isin(conn_idxs), "src_gid"
                ]
            )
        drive_src_list.extend(sorted(src_set))
    assert np.array_equal(drive_src_list, sorted(drive_src_list))

    # Check drive dict structure for each external drive
    for drive_idx, drive in enumerate(net.external_drives.values()):
        # Check that connectivity sources correspond to gid_ranges
        if use_dataframe == False:
            conn_idxs = pick_connection(net, src_gids=drive["name"])
            this_src_gids = set(
                [
                    gid
                    for conn_idx in conn_idxs
                    for gid in net.connectivity[conn_idx]["src_gids"]
                ]
            )  # NB set: globals
        else:
            conn_idxs = pick_connection_from_dataframe(net, src_gids=drive["name"])
            this_src_gids = set(
                net.connectivity_df.loc[
                    net.connectivity_df["conn_idx"].isin(conn_idxs), "src_gid"
                ]
            )
        assert sorted(this_src_gids) == list(net.gid_ranges[drive["name"]])
        # Check type-specific dynamics and events
        n_drive_cells = drive["n_drive_cells"]
        if n_drive_cells_list[drive_idx] != "n_cells":
            assert n_drive_cells_list[drive_idx] == n_drive_cells
        assert len(drive["events"]) == 1  # single trial simulated
        if drive["type"] == "evoked":
            for kw in ["mu", "sigma", "numspikes"]:
                assert kw in drive["dynamics"].keys()
            assert len(drive["events"][0]) == n_drive_cells
            # this also implicitly tests that events are always a list
            assert len(drive["events"][0][0]) == drive["dynamics"]["numspikes"]
        elif drive["type"] == "poisson":
            for kw in ["tstart", "tstop", "rate_constant"]:
                assert kw in drive["dynamics"].keys()
            assert len(drive["events"][0]) == n_drive_cells
        elif drive["type"] == "bursty":
            for kw in [
                "tstart",
                "tstart_std",
                "tstop",
                "burst_rate",
                "burst_std",
                "numspikes",
            ]:
                assert kw in drive["dynamics"].keys()
            assert len(drive["events"][0]) == n_drive_cells
            n_events = (
                drive["dynamics"]["numspikes"]  # 2
                * (
                    1
                    + (drive["dynamics"]["tstop"] - drive["dynamics"]["tstart"] - 1)
                    // (1000.0 / drive["dynamics"]["burst_rate"])
                )
            )
            assert len(drive["events"][0][0]) == n_events  # 4

    # make sure the PRNGs are consistent.
    target_times = {
        "evdist1": [66.30498327062551, 66.33129889343446],
        "evprox1": [23.80641637082997, 30.857310915553647],
        "evprox2": [141.76252038319825, 137.73942375578602],
    }
    for drive_name in target_times:
        for idx in [0, -1]:  # first and last
            assert_allclose(
                net.external_drives[drive_name]["events"][0][idx],
                target_times[drive_name][idx],
                rtol=1e-12,
            )

    # check select excitatory (AMPA+NMDA) synaptic weights and delays
    for drive_name in drive_weights:
        for target_type in drive_weights[drive_name]:
            if use_dataframe == False:
                conn_idxs = pick_connection(
                    net, src_gids=drive_name, target_gids=target_type
                )
                for conn_idx in conn_idxs:
                    drive_conn = net.connectivity[conn_idx]
                    # weights
                    assert_allclose(
                        drive_conn["nc_dict"]["A_weight"],
                        drive_weights[drive_name][target_type],
                        rtol=1e-12,
                    )
                    # delays
                    assert_allclose(
                        drive_conn["nc_dict"]["A_delay"],
                        drive_delays[drive_name][target_type],
                        rtol=1e-12,
                    )
            else:
                conn_idxs = pick_connection_from_dataframe(
                    net, src_gids=drive_name, target_gids=target_type
                )
                for conn_idx in conn_idxs:
                    drive_conn = net.connectivity_df[
                        net.connectivity_df["conn_idx"] == conn_idx
                    ]
                    # weights
                    assert_allclose(
                        drive_conn["weight"],
                        drive_weights[drive_name][target_type],
                        rtol=1e-12,
                    )
                    # delays
                    assert_allclose(
                        drive_conn["delay"],
                        drive_delays[drive_name][target_type],
                        rtol=1e-12,
                    )

    # array of simulation times is created in Network.__init__, but passed
    # to CellResponse-constructor for storage (Network is agnostic of time)
    with pytest.raises(TypeError, match="'times' is an np.ndarray of simulation times"):
        _ = CellResponse(
            cell_type_names=[
                f"L2_{inh_name_suffix}",
                "L2_pyramidal",
                f"L5_{inh_name_suffix}",
                "L5_pyramidal",
            ],
            cell_type_metadata=None,
            times="blah",
        )

    # Check that all external drives are initialized with the expected amount
    # of artificial cells assuming legacy_mode=False (i.e., dependent on
    # drive targets).
    prox_targets = (
        len(net.gid_ranges[f"L2_{inh_name_suffix}"])
        + len(net.gid_ranges["L2_pyramidal"])
        + len(net.gid_ranges[f"L5_{inh_name_suffix}"])
        + len(net.gid_ranges["L5_pyramidal"])
    )
    dist_targets = (
        len(net.gid_ranges[f"L2_{inh_name_suffix}"])
        + len(net.gid_ranges["L2_pyramidal"])
        + len(net.gid_ranges["L5_pyramidal"])
    )
    n_evoked_sources = dist_targets + (2 * prox_targets)
    n_pois_sources = dist_targets
    n_bursty_sources = net.external_drives["bursty1"]["n_drive_cells"]
    # test that expected number of external driving events are created
    assert len(network_builder._drive_cells) == (
        n_evoked_sources + n_pois_sources + n_bursty_sources
    )
    assert (
        len(network_builder._gid_list)
        == len(network_builder._drive_cells) + net._n_cells
    )
    # first 'evoked drive' comes after real cells and bursty drive cells
    assert (
        network_builder._drive_cells[n_bursty_sources].gid
        == net._n_cells + n_bursty_sources
    )

    # check that Network drive connectivity transfers to NetworkBuilder
    n_pyr = len(net.gid_ranges["L2_pyramidal"])
    n_inh = len(net.gid_ranges[f"L2_{inh_name_suffix}"])

    # Check bursty drives which use cell_specific=False
    assert "bursty1_L2Pyr_ampa" in network_builder.ncs
    n_bursty1_sources = net.external_drives["bursty1"]["n_drive_cells"]
    n_connections = n_bursty1_sources * 3 * n_pyr  # 3 synapses / cell
    assert len(network_builder.ncs["bursty1_L2Pyr_ampa"]) == n_connections
    nc = network_builder.ncs["bursty1_L2Pyr_ampa"][0]
    assert nc.threshold == params["threshold"]

    # Check evoked drives which use cell_specific=True
    assert f"evdist1_L2{short_inh_name_suffix}_nmda" in network_builder.ncs
    n_connections = n_inh  # 1 synapse / cell
    assert (
        len(network_builder.ncs[f"evdist1_L2{short_inh_name_suffix}_nmda"])
        == n_connections
    )
    nc = network_builder.ncs[f"evdist1_L2{short_inh_name_suffix}_nmda"][0]
    assert nc.threshold == params["threshold"]


@pytest.mark.parametrize("use_dataframe", [False, True])
def test_network_drives_legacy(fix_default_params, use_dataframe):
    """Test manipulation of drives in the network object under legacy mode."""
    params = fix_default_params
    # add rhythmic inputs (i.e., a type of common input)
    params.update(
        {
            "input_dist_A_weight_L2Pyr_ampa": 1.4e-5,
            "input_dist_A_weight_L5Pyr_ampa": 2.4e-5,
            "t0_input_dist": 50,
            "input_prox_A_weight_L2Pyr_ampa": 3.4e-5,
            "input_prox_A_weight_L5Pyr_ampa": 4.4e-5,
            "t0_input_prox": 50,
        }
    )

    # Test deprecation warning of legacy mode
    with pytest.warns(FutureWarning, match="Legacy mode"):
        _ = neymotin_2020_model(legacy_mode=True)
        _ = law_2021_model(legacy_mode=True)
        _ = calcium_model(legacy_mode=True)
        _ = Network(params, legacy_mode=True)

    net = neymotin_2020_model(
        params,
        legacy_mode=True,
        add_drives_from_params=True,
        use_dataframe=use_dataframe,
    )

    # instantiate drive events for NetworkBuilder
    net._instantiate_drives(tstop=params["tstop"], n_trials=params["N_trials"])
    network_builder = NetworkBuilder(net)  # needed to instantiate cells

    # Assert that params are conserved across Network initialization
    for p in params:
        assert params[p] == net._params[p]
    assert len(params) == len(net._params)
    print(network_builder)
    print(network_builder._cells[:2])

    # Assert that proper number/types of gids are created for Network drives
    dns_from_gids = [
        name for name in net.gid_ranges.keys() if name not in net.cell_types
    ]
    assert sorted(dns_from_gids) == sorted(net.external_drives.keys())
    for dn in dns_from_gids:
        n_drive_cells = net.external_drives[dn]["n_drive_cells"]
        assert len(net.gid_ranges[dn]) == n_drive_cells

    # Check drive dict structure for each external drive
    for drive in net.external_drives.values():
        # Check that connectivity sources correspond to gid_ranges
        if use_dataframe == False:
            conn_idxs = pick_connection(net, src_gids=drive["name"])
            this_src_gids = set(
                [
                    gid
                    for conn_idx in conn_idxs
                    for gid in net.connectivity[conn_idx]["src_gids"]
                ]
            )  # NB set: globals
        else:
            conn_idxs = pick_connection_from_dataframe(net, src_gids=drive["name"])
            this_src_gids = set(
                net.connectivity_df.loc[
                    net.connectivity_df["conn_idx"].isin(conn_idxs), "src_gid"
                ]
            )  # NB set: globals
        assert sorted(this_src_gids) == list(net.gid_ranges[drive["name"]])
        # Check type-specific dynamics and events
        n_drive_cells = drive["n_drive_cells"]
        assert len(drive["events"]) == 1  # single trial simulated
        if drive["type"] == "evoked":
            for kw in ["mu", "sigma", "numspikes"]:
                assert kw in drive["dynamics"].keys()
            assert len(drive["events"][0]) == n_drive_cells
            # this also implicitly tests that events are always a list
            assert len(drive["events"][0][0]) == drive["dynamics"]["numspikes"]
        elif drive["type"] == "gaussian":
            for kw in ["mu", "sigma", "numspikes"]:
                assert kw in drive["dynamics"].keys()
            assert len(drive["events"][0]) == n_drive_cells
        elif drive["type"] == "poisson":
            for kw in ["tstart", "tstop", "rate_constant"]:
                assert kw in drive["dynamics"].keys()
            assert len(drive["events"][0]) == n_drive_cells
        elif drive["type"] == "bursty":
            for kw in [
                "tstart",
                "tstart_std",
                "tstop",
                "burst_rate",
                "burst_std",
                "numspikes",
            ]:
                assert kw in drive["dynamics"].keys()
            assert len(drive["events"][0]) == n_drive_cells
            n_events = (
                drive["dynamics"]["numspikes"]  # 2
                * (
                    1
                    + (drive["dynamics"]["tstop"] - drive["dynamics"]["tstart"] - 1)
                    // (1000.0 / drive["dynamics"]["burst_rate"])
                )
            )
            assert len(drive["events"][0][0]) == n_events  # 4

    # make sure the PRNGs are consistent.
    target_times = {
        "evdist1": [66.30498327062551, 61.54362532343694],
        "evprox1": [23.80641637082997, 30.857310915553647],
        "evprox2": [141.76252038319825, 137.73942375578602],
    }
    for drive_name in target_times:
        for idx in [0, -1]:  # first and last
            assert_allclose(
                net.external_drives[drive_name]["events"][0][idx],
                target_times[drive_name][idx],
                rtol=1e-12,
            )

    # check select AMPA weights
    target_weights = {
        "evdist1": {"L2_basket": 0.006562, "L5_pyramidal": 0.142300},
        "evprox1": {"L2_basket": 0.08831, "L5_pyramidal": 0.00865},
        "evprox2": {"L2_basket": 0.000003, "L5_pyramidal": 0.684013},
        "bursty1": {"L2_pyramidal": 0.000034, "L5_pyramidal": 0.000044},
        "bursty2": {"L2_pyramidal": 0.000014, "L5_pyramidal": 0.000024},
    }
    for drive_name in target_weights:
        for target_type in target_weights[drive_name]:
            if use_dataframe == False:
                conn_idxs = pick_connection(
                    net, src_gids=drive_name, target_gids=target_type, receptor="ampa"
                )
                for conn_idx in conn_idxs:
                    drive_conn = net.connectivity[conn_idx]
                    assert_allclose(
                        drive_conn["nc_dict"]["A_weight"],
                        target_weights[drive_name][target_type],
                        rtol=1e-12,
                    )
            else:
                conn_idxs = pick_connection_from_dataframe(
                    net, src_gids=drive_name, target_gids=target_type, receptor="ampa"
                )
                for conn_idx in conn_idxs:
                    drive_conn = net.connectivity_df[
                        net.connectivity_df["conn_idx"] == conn_idx
                    ]
                    assert_allclose(
                        drive_conn["weight"],
                        target_weights[drive_name][target_type],
                        rtol=1e-12,
                    )

    # check select synaptic delays
    target_delays = {
        "evdist1": {"L2_basket": 0.1, "L5_pyramidal": 0.1},
        "evprox1": {"L2_basket": 0.1, "L5_pyramidal": 1.0},
        "evprox2": {"L2_basket": 0.1, "L5_pyramidal": 1.0},
    }
    for drive_name in target_delays:
        for target_type in target_delays[drive_name]:
            if use_dataframe == False:
                conn_idxs = pick_connection(
                    net, src_gids=drive_name, target_gids=target_type, receptor="ampa"
                )
                for conn_idx in conn_idxs:
                    drive_conn = net.connectivity[conn_idx]
                    assert_allclose(
                        drive_conn["nc_dict"]["A_delay"],
                        target_delays[drive_name][target_type],
                        rtol=1e-12,
                    )
            else:
                conn_idxs = pick_connection_from_dataframe(
                    net, src_gids=drive_name, target_gids=target_type, receptor="ampa"
                )
                for conn_idx in conn_idxs:
                    drive_conn = net.connectivity_df[
                        net.connectivity_df["conn_idx"] == conn_idx
                    ]
                    assert_allclose(
                        drive_conn["delay"],
                        target_delays[drive_name][target_type],
                        rtol=1e-12,
                    )
    # array of simulation times is created in Network.__init__, but passed
    # to CellResponse-constructor for storage (Network is agnostic of time)
    with pytest.raises(TypeError, match="'times' is an np.ndarray of simulation times"):
        _ = CellResponse(
            cell_type_names=["L2_basket", "L2_pyramidal", "L5_basket", "L5_pyramidal"],
            cell_type_metadata=None,
            times="blah",
        )

    # Assert that all external drives are initialized
    # Assumes legacy mode where cell-specific drives create artificial cells
    # for all network cells regardless of connectivity
    n_evoked_sources = 3 * net._n_cells
    n_pois_sources = net._n_cells
    n_gaus_sources = net._n_cells
    n_bursty_sources = (
        net.external_drives["bursty1"]["n_drive_cells"]
        + net.external_drives["bursty2"]["n_drive_cells"]
    )
    # test that expected number of external driving events are created
    assert len(network_builder._drive_cells) == (
        n_evoked_sources + n_pois_sources + n_gaus_sources + n_bursty_sources
    )


@pytest.mark.parametrize("use_dataframe", [False, True])
def test_network_connectivity(use_dataframe):
    net, params = _build_base_network(use_dataframe=use_dataframe)

    # instantiate drive events and artificial cells for NetworkBuilder
    net._instantiate_drives(tstop=10.0, n_trials=1)
    network_builder = NetworkBuilder(net)

    # start by checking that Network connectivity transfers to NetworkBuilder
    n_pyr = len(net.gid_ranges["L2_pyramidal"])
    n_basket = len(net.gid_ranges["L2_basket"])

    # Check basket-basket connection where allow_autapses=False
    assert "L2Pyr_L2Pyr_nmda" in network_builder.ncs
    n_connections = 3 * (n_pyr**2 - n_pyr)  # 3 synapses / cell
    assert len(network_builder.ncs["L2Pyr_L2Pyr_nmda"]) == n_connections
    nc = network_builder.ncs["L2Pyr_L2Pyr_nmda"][0]
    assert nc.threshold == params["threshold"]

    # Check basket-basket connection where allow_autapses=True
    assert "L2Basket_L2Basket_gabaa" in network_builder.ncs
    n_connections = n_basket**2  # 1 synapse / cell
    assert len(network_builder.ncs["L2Basket_L2Basket_gabaa"]) == n_connections
    nc = network_builder.ncs["L2Basket_L2Basket_gabaa"][0]
    assert nc.threshold == params["threshold"]

    # get initial number of connections targeting a single section
    n_conn_prox = len(network_builder.ncs["L2Pyr_L2Pyr_ampa"])
    n_conn_trunk = len(network_builder.ncs["L2Pyr_L2Pyr_nmda"])

    # add connections targeting single section and rebuild
    kwargs_default = dict(
        src_gids=[35, 36],
        target_gids=[35, 36],
        loc="proximal",
        receptor="ampa",
        weight=5e-4,
        delay=1.0,
        lamtha=1e9,
        probability=1.0,
    )
    net.add_connection(**kwargs_default)  # smoke test
    kwargs_trunk = kwargs_default.copy()
    kwargs_trunk["loc"] = "apical_tuft"
    kwargs_trunk["receptor"] = "nmda"
    net.add_connection(**kwargs_trunk)
    network_builder = NetworkBuilder(net)

    # Check proximal targeted connection count increased by right number
    # (2*2 connections between cells, 3 sections in proximal target)
    assert len(network_builder.ncs["L2Pyr_L2Pyr_ampa"]) == n_conn_prox + 4 * 3
    nc = network_builder.ncs["L2Pyr_L2Pyr_ampa"][-1]
    assert_allclose(nc.weight[0], kwargs_default["weight"])

    # Check apical_tuft targeted connection count increased by right number
    # (2*2 connections between cells, 1 section i.e. apical_tuft)
    assert len(network_builder.ncs["L2Pyr_L2Pyr_nmda"]) == n_conn_trunk + 4
    nc = network_builder.ncs["L2Pyr_L2Pyr_nmda"][-1]
    assert_allclose(nc.weight[0], kwargs_trunk["weight"])
    # Check that exactly 4 apical_tuft connections appended
    for idx in range(1, 5):
        assert (
            network_builder.ncs["L2Pyr_L2Pyr_nmda"][-idx].postseg().__str__()
            == "L2Pyr_apical_tuft(0.5)"
        )
    assert (
        network_builder.ncs["L2Pyr_L2Pyr_nmda"][-5].postseg().__str__()
        == "L2Pyr_basal_3(0.5)"
    )

    kwargs_good = [
        ("src_gids", 0),
        ("src_gids", "L2_pyramidal"),
        ("src_gids", range(2)),
        ("target_gids", 35),
        ("target_gids", range(2)),
        ("target_gids", "L2_pyramidal"),
        ("target_gids", [[35, 36], [37, 38]]),
        ("probability", 0.5),
        ("loc", "apical_trunk"),
    ]
    for arg, item in kwargs_good:
        kwargs = kwargs_default.copy()
        kwargs[arg] = item
        net.add_connection(**kwargs)

    kwargs_bad = [
        ("src_gids", 0.0),
        ("src_gids", [0.0]),
        ("target_gids", 35.0),
        ("target_gids", [35.0]),
        ("target_gids", [[35], [36.0]]),
        ("loc", 1.0),
        ("receptor", 1.0),
        ("weight", "1.0"),
        ("delay", "1.0"),
        ("lamtha", "1.0"),
        ("probability", "0.5"),
        ("allow_autapses", 1.0),
    ]
    for arg, item in kwargs_bad:
        match = "must be an instance of"
        with pytest.raises(TypeError, match=match):
            kwargs = kwargs_default.copy()
            kwargs[arg] = item
            net.add_connection(**kwargs)

    kwargs_bad = [
        ("src_gids", -1),
        ("src_gids", [-1]),
        ("target_gids", -1),
        ("target_gids", [-1]),
        ("target_gids", [[35], [-1]]),
        ("target_gids", [[35]]),
        ("src_gids", [0, 100]),
        ("target_gids", [0, 100]),
    ]
    for arg, item in kwargs_bad:
        with pytest.raises(AssertionError):
            kwargs = kwargs_default.copy()
            kwargs[arg] = item
            net.add_connection(**kwargs)

    for arg in ["src_gids", "target_gids", "loc", "receptor"]:
        string_arg = "invalid_string"
        match = f"Invalid value for the '{arg}' parameter"
        with pytest.raises(ValueError, match=match):
            kwargs = kwargs_default.copy()
            kwargs[arg] = string_arg
            net.add_connection(**kwargs)

    # Check probability=0.5 produces half as many connections as default
    net.add_connection(**kwargs_default)
    kwargs = kwargs_default.copy()
    kwargs["probability"] = 0.5
    net.add_connection(**kwargs)

    if use_dataframe == False:
        n_connections = np.sum(
            [len(t_gids) for t_gids in net.connectivity[-2]["gid_pairs"].values()]
        )
        n_connections_new = np.sum(
            [len(t_gids) for t_gids in net.connectivity[-1]["gid_pairs"].values()]
        )
        assert n_connections_new == np.round(n_connections * 0.5).astype(int)
        assert net.connectivity[-1]["probability"] == 0.5
    else:
        last_counter = net.connectivity_df["conn_idx"].max()
        n_connections_df = len(
            net.connectivity_df[net.connectivity_df["conn_idx"] == last_counter - 1]
        )
        n_connections_new_df = len(
            net.connectivity_df[net.connectivity_df["conn_idx"] == last_counter]
        )
        assert n_connections_new_df == np.round(n_connections_df * 0.5).astype(int)
        assert (
            net.connectivity_df.loc[
                net.connectivity_df["conn_idx"] == last_counter, "probability"
            ]
            == 0.5
        ).all()

    with pytest.raises(ValueError, match="probability must be"):
        kwargs = kwargs_default.copy()
        kwargs["probability"] = -1.0
        net.add_connection(**kwargs)

    # Make sure warning raised if section targeted doesn't contain synapse
    match = "Invalid value for"
    with pytest.raises(ValueError, match=match):
        kwargs = kwargs_default.copy()
        kwargs["target_gids"] = "L5_pyramidal"
        kwargs["loc"] = "soma"
        kwargs["receptor"] = "ampa"
        net.add_connection(**kwargs)

    # Test removing connections from net.connectivity / net.connectivity_df
    # Needs to be updated if number of drives change in preceding tests
    net.clear_connectivity()
    if use_dataframe == False:
        assert len(net.connectivity) == 4  # 2 drives x 2 target cell types
    else:
        assert net.connectivity_df["conn_idx"].nunique() == 4
    net.clear_drives()
    if use_dataframe == False:
        assert len(net.connectivity) == 0
    else:
        assert len(net.connectivity_df) == 0

    with pytest.warns(UserWarning, match="No connections"):
        simulate_dipole(net, tstop=40, dt=0.5)


@pytest.mark.parametrize(
    "fix_net_model", ["fix_net_neymotin_2020", "fix_net_duecker_ET"]
)
def test_add_cell_type(fix_net_model, fix_default_params, request):
    """Test adding a new cell type."""
    net_model = request.getfixturevalue(fix_net_model)
    net, net_customizations = net_model()
    inh_name_suffix = net_customizations["inh_name_suffix"]
    short_inh_name_suffix = net_customizations["short_inh_name_suffix"]
    params = fix_default_params
    # instantiate drive events for NetworkBuilder
    net._instantiate_drives(tstop=params["tstop"], n_trials=params["N_trials"])

    n_total_cells = net._n_cells
    pos = [(0, idx, 0) for idx in range(10)]
    tau1 = 0.6

    new_cell = net.cell_types[f"L2_{inh_name_suffix}"].copy()
    net._add_cell_type("new_type", pos=pos, cell_template=new_cell)
    assert "new_type" in net.cell_types.keys()
    net.cell_types["new_type"]["cell_object"].synapses["gabaa"]["tau1"] = tau1

    n_new_type = len(net.gid_ranges["new_type"])
    assert n_new_type == len(pos)
    net.add_connection(
        f"L2_{inh_name_suffix}",
        "new_type",
        loc="proximal",
        receptor="gabaa",
        weight=8e-3,
        delay=1,
        lamtha=2,
    )

    network_builder = NetworkBuilder(net)
    assert net._n_cells == n_total_cells + len(pos)
    n_inh = len(net.gid_ranges[f"L2_{inh_name_suffix}"])
    n_connections = n_inh * n_new_type
    assert (
        len(network_builder.ncs[f"L2{short_inh_name_suffix}_new_type_gabaa"])
        == n_connections
    )
    nc = network_builder.ncs[f"L2{short_inh_name_suffix}_new_type_gabaa"][0]
    assert nc.syn().tau1 == tau1


@pytest.mark.parametrize(
    "fix_net_model", ["fix_net_neymotin_2020", "fix_net_duecker_ET"]
)
def test_tonic_biases_non_gid(fix_net_model, request):
    """Test that tonic biases work and simulate correctly (excluding gid argument)."""
    net_model = request.getfixturevalue(fix_net_model)
    net, net_customizations = net_model()
    inh_name_suffix = net_customizations["inh_name_suffix"]
    tonic_bias_1 = {"L2_pyramidal": 1.0}
    net.add_tonic_bias(amplitude=tonic_bias_1, t0=0.0, tstop=4.0)
    assert net.external_biases["tonic"]["L2_pyramidal"] is not None

    # Reset biases to create them anew
    net.external_biases = dict()
    tonic_bias_2 = {"L2_pyramidal": 1.0, f"L5_{inh_name_suffix}": 0.5}

    net.add_tonic_bias(amplitude=tonic_bias_2, bias_name="tonic_2", t0=100)
    assert "tonic_2" in net.external_biases
    assert np.isclose(net.external_biases["tonic_2"]["L2_pyramidal"]["t0"], 100)

    # Taken from first example of `Network.add_tonic_bias` docstring
    net, net_customizations = net_model()
    inh_name_suffix = net_customizations["inh_name_suffix"]
    net.add_tonic_bias(amplitude={"L2_pyramidal": 1.0, "L5_pyramidal": 2.0})
    assert np.isclose(net.external_biases["tonic"]["L2_pyramidal"]["amplitude"], 1.0)
    assert np.isclose(net.external_biases["tonic"]["L5_pyramidal"]["amplitude"], 2.0)
    assert net.external_biases["tonic"]["L2_pyramidal"]["gid"] == list(
        net.gid_ranges["L2_pyramidal"]
    )
    assert net.external_biases["tonic"]["L5_pyramidal"]["gid"] == list(
        net.gid_ranges["L5_pyramidal"]
    )

    # Reset and test that the deprecated `cell_type` argument still works
    net.external_biases = dict()
    with pytest.warns(FutureWarning, match=r"cell_type argument will be"):
        net.add_tonic_bias(amplitude=1.0, cell_type="L2_pyramidal")
    assert np.isclose(net.external_biases["tonic"]["L2_pyramidal"]["amplitude"], 1.0)
    assert net.external_biases["tonic"]["L2_pyramidal"]["gid"] == list(
        net.gid_ranges["L2_pyramidal"]
    )

    # Reset and test that remaining non-gid arguments work as expected
    net, net_customizations = net_model()
    inh_name_suffix = net_customizations["inh_name_suffix"]
    net.add_tonic_bias(
        amplitude={f"L2_{inh_name_suffix}": 1.0, "L5_pyramidal": 2.0},
        bias_name="tonic_soma",
        section="soma",
        t0=0.0,
        tstop=10.0,
    )
    assert "tonic_soma" in net.external_biases
    assert np.isclose(
        net.external_biases["tonic_soma"][f"L2_{inh_name_suffix}"]["amplitude"], 1.0
    )
    assert np.isclose(
        net.external_biases["tonic_soma"]["L5_pyramidal"]["amplitude"], 2.0
    )
    assert net.external_biases["tonic_soma"][f"L2_{inh_name_suffix}"]["gid"] == list(
        net.gid_ranges[f"L2_{inh_name_suffix}"]
    )
    assert net.external_biases["tonic_soma"]["L5_pyramidal"]["gid"] == list(
        net.gid_ranges["L5_pyramidal"]
    )
    assert (
        net.external_biases["tonic_soma"][f"L2_{inh_name_suffix}"]["section"] == "soma"
    )
    assert net.external_biases["tonic_soma"]["L5_pyramidal"]["section"] == "soma"
    assert np.isclose(
        net.external_biases["tonic_soma"][f"L2_{inh_name_suffix}"]["t0"], 0.0
    )
    assert np.isclose(net.external_biases["tonic_soma"]["L5_pyramidal"]["t0"], 0.0)
    assert np.isclose(
        net.external_biases["tonic_soma"][f"L2_{inh_name_suffix}"]["tstop"], 10.0
    )
    assert np.isclose(net.external_biases["tonic_soma"]["L5_pyramidal"]["tstop"], 10.0)


@pytest.mark.parametrize("use_dataframe", [False, True])
def test_tonic_biases_legacy_params_api(fix_default_params, use_dataframe):
    """Test that the legacy 'params' API for tonic biases is still functional."""
    params = fix_default_params
    net = Network(params, use_dataframe=use_dataframe)
    # add arbitrary local network connectivity to avoid simulation warning
    net.add_connection(
        src_gids="L2_pyramidal",
        target_gids="L2_basket",
        loc="soma",
        receptor="ampa",
        weight=1e-3,
        delay=1.0,
        lamtha=3.0,
    )
    with pytest.raises(ValueError, match="parameter may be missing"):
        params["Itonic_T_L2Pyr_soma"] = 5.0
        net = Network(params, add_drives_from_params=True, use_dataframe=use_dataframe)

    params.update(
        {
            "N_pyr_x": 3,
            "N_pyr_y": 3,
            "N_trials": 1,
            "dipole_smooth_win": 5,
            "t_evprox_1": 5,
            "t_evdist_1": 10,
            "t_evprox_2": 20,
            # tonic inputs
            "Itonic_A_L2Pyr_soma": 1.0,
            "Itonic_t0_L2Pyr_soma": 5.0,
            "Itonic_T_L2Pyr_soma": 15.0,
        }
    )
    # old API
    net = Network(params, add_drives_from_params=True, use_dataframe=use_dataframe)
    assert "tonic" in net.external_biases
    assert "L2_pyramidal" in net.external_biases["tonic"]

    # new API
    net = Network(params, use_dataframe=use_dataframe)
    good_amplitude = {"L2_pyramidal": 1.0, "L5_basket": 0.5}
    net.add_tonic_bias(amplitude=good_amplitude)

    assert "tonic" in net.external_biases
    assert "L5_pyramidal" not in net.external_biases["tonic"]
    assert np.isclose(net.external_biases["tonic"]["L2_pyramidal"]["t0"], 0)
    with pytest.raises(
        ValueError,
        match=r"Bias named tonic already defined for",
    ):
        net.add_tonic_bias(amplitude=good_amplitude)


@pytest.mark.parametrize(
    "fix_net_model,use_dataframe",
    [
        ("fix_net_neymotin_2020", False),
        ("fix_net_neymotin_2020", True),
        ("fix_net_duecker_ET", False),
    ],
)
def test_tonic_biases_gid_routing(fix_net_model, request, use_dataframe):
    """Test routing and simulation of gids to cell types when biasing multiple cell types."""
    net_model = request.getfixturevalue(fix_net_model)

    def _test_and_simulate_gid_case(
        gid_inputs,
        amplitude_inputs,
        expected_spiking_gid_list: list,
        cell_types,
    ):
        """Helper function to test that gid and amplitude variants route and simulate correctly."""
        for gid_input, amplitude_input in zip(gid_inputs, amplitude_inputs):
            net, _ = net_model(**({"use_dataframe": True} if use_dataframe else {}))
            net.clear_connectivity()

            net.add_tonic_bias(
                gid=gid_input,
                bias_name="tonic_soma",
                amplitude=amplitude_input,
                t0=10,
                tstop=15,
            )
            # Needed for the multiple cell type case
            all_biased_gids = []
            for cell_type in cell_types:
                all_biased_gids.extend(
                    net.external_biases["tonic_soma"][cell_type]["gid"]
                )
            # Check if input GID(s) stored correctly -- these should always be lists
            assert all_biased_gids == expected_spiking_gid_list
            # Simulate
            dpl = simulate_dipole(net, tstop=40, dt=0.5)
            # Check that only the target gid spiked
            only_spiking_gids = np.unique(
                np.array(net.cell_response.spike_gids, dtype=int)
            )
            assert set(only_spiking_gids) == set(expected_spiking_gid_list)
            del net, dpl, only_spiking_gids

    # Test that in an empty network, adding a bias for a single GID both creates the
    # bias correctly and, when simulated, only that GID spikes.
    # ----------------------------------------------------------------------------------
    # We will test for all styles of `gid` input that produce this same routing
    net, _ = net_model(**({"use_dataframe": True} if use_dataframe else {}))
    target_gid = 35
    cell_type = "L2_pyramidal"
    # Pre-check that GID is Correct type
    assert target_gid in net.gid_ranges[cell_type]

    gid_inputs = [
        target_gid,  # single gid
        [target_gid],  # single gid in a list
        {cell_type: target_gid},  # single gid in a dict
        {cell_type: [target_gid]},  # single gid in a list in a dict
    ]
    amplitude_inputs = [
        3,  # single amplitude
        {cell_type: 3},  # single amplitude in a dict
    ]
    _test_and_simulate_gid_case(
        gid_inputs=gid_inputs,
        amplitude_inputs=amplitude_inputs,
        expected_spiking_gid_list=[target_gid],
        cell_types=[cell_type],
    )

    # Test that in an empty network, adding a bias for a list of GIDs both creates the
    # bias correctly and, when simulated, only those GIDs spikes.
    # ----------------------------------------------------------------------------------
    net, _ = net_model(**({"use_dataframe": True} if use_dataframe else {}))
    net.clear_connectivity()
    target_gids = [56, 67]
    cell_type = "L2_pyramidal"
    # Pre-check that GID is Correct type
    for target_gid in target_gids:
        assert target_gid in net.gid_ranges[cell_type]

    gid_inputs = [
        target_gids,  # gid list
        {cell_type: target_gids},  # gid list in a dict
    ]
    amplitude_inputs = [
        3,  # single amplitude
        {cell_type: 3},  # single amplitude in a dict
    ]
    _test_and_simulate_gid_case(
        gid_inputs=gid_inputs,
        amplitude_inputs=amplitude_inputs,
        expected_spiking_gid_list=target_gids,
        cell_types=[cell_type],
    )

    # Test that in an empty network, adding a bias for a list of GIDs of multiple cell
    # types creates the bias correctly and, when simulated, only those GIDs spikes.
    # ----------------------------------------------------------------------------------
    net, _ = net_model(**({"use_dataframe": True} if use_dataframe else {}))
    net.clear_connectivity()
    target_gids = [56, 67, 173]
    cell_types = ["L2_pyramidal", "L5_pyramidal"]

    # Pre-check that GID is Correct type
    for target_gid in [target_gids[0], target_gids[1]]:
        assert target_gid in net.gid_ranges["L2_pyramidal"]
    for target_gid in [target_gids[2]]:
        assert target_gid in net.gid_ranges["L5_pyramidal"]

    gid_inputs = [
        target_gids,  # gid list
        {  # gid lists in a dict
            "L2_pyramidal": [target_gids[0], target_gids[1]],
            "L5_pyramidal": [target_gids[2]],
        },
        {  # gid lists and single gid in a dict
            "L2_pyramidal": [target_gids[0], target_gids[1]],
            "L5_pyramidal": target_gids[2],
        },
    ]
    amplitude_inputs = [
        3,  # single amplitude
        {"L2_pyramidal": 3, "L5_pyramidal": 3},  # amplitudes in a dict
    ]
    _test_and_simulate_gid_case(
        gid_inputs=gid_inputs,
        amplitude_inputs=amplitude_inputs,
        expected_spiking_gid_list=target_gids,
        cell_types=cell_types,
    )

    # Test that in an empty network, adding a bias for a list of some GIDs of one cell
    # type and ALL GIDs of another cell type creates the bias correctly and, when
    # simulated, only those GIDs spikes.
    # ----------------------------------------------------------------------------------
    net, _ = net_model(**({"use_dataframe": True} if use_dataframe else {}))
    net.clear_connectivity()
    target_gids = [56, 67]
    target_gids.extend(list(net.gid_ranges["L5_pyramidal"]))
    cell_types = ["L2_pyramidal", "L5_pyramidal"]

    # Pre-check that GID is Correct type
    for target_gid in [target_gids[0], target_gids[1]]:
        assert target_gid in net.gid_ranges["L2_pyramidal"]
    for target_gid in target_gids[2:]:
        assert target_gid in net.gid_ranges["L5_pyramidal"]

    gid_inputs = [
        target_gids,  # gid list
        {  # gid lists in a dict
            "L2_pyramidal": [target_gids[0], target_gids[1]],
            "L5_pyramidal": target_gids[2:],
        },
        {  # gid lists and "all"
            "L2_pyramidal": [target_gids[0], target_gids[1]],
            "L5_pyramidal": "all",
        },
    ]
    amplitude_inputs = [
        3,  # single amplitude
        {"L2_pyramidal": 3, "L5_pyramidal": 3},  # amplitudes in a dict
    ]
    _test_and_simulate_gid_case(
        gid_inputs=gid_inputs,
        amplitude_inputs=amplitude_inputs,
        expected_spiking_gid_list=target_gids,
        cell_types=cell_types,
    )

    # If no target gid given, bias applied to all cells of a particular cell type. For
    # this test, remove all connections and ensure that ONLY cells of that particular
    # type spike. Do this for both the deprecated arg cell_type (backwards
    # compatibility), amplitude by itself, and our new gid argument.
    # ----------------------------------------------------------------------------------
    for cell_type in net.cell_types.keys():
        net, _ = net_model(**({"use_dataframe": True} if use_dataframe else {}))
        kwargs_inputs = [
            {
                "amplitude": 3,
                "cell_type": cell_type,
                "bias_name": "tonic_soma",
                "t0": 10,
                "tstop": 15,
            },
            {
                "amplitude": 3,
                "gid": list(net.gid_ranges[cell_type]),
                "bias_name": "tonic_soma",
                "t0": 10,
                "tstop": 15,
            },
            {
                "amplitude": 3,
                "gid": {cell_type: "all"},
                "bias_name": "tonic_soma",
                "t0": 10,
                "tstop": 15,
            },
            {
                "amplitude": {cell_type: 3},
                "bias_name": "tonic_soma",
                "t0": 10,
                "tstop": 15,
            },
            {
                "amplitude": {cell_type: 3},
                "gid": list(net.gid_ranges[cell_type]),
                "bias_name": "tonic_soma",
                "t0": 10,
                "tstop": 15,
            },
            {
                "amplitude": {cell_type: 3},
                "gid": {cell_type: "all"},
                "bias_name": "tonic_soma",
                "t0": 10,
                "tstop": 15,
            },
        ]

        for kwargs in kwargs_inputs:
            net, _ = net_model(**({"use_dataframe": True} if use_dataframe else {}))
            net.clear_connectivity()
            net.add_tonic_bias(**kwargs)
            # Check that the bias is applied to all gids of that cell type
            assert net.external_biases["tonic_soma"][cell_type]["gid"] == list(
                net.gid_ranges[cell_type]
            )
            # Simulate
            dpl = simulate_dipole(net, tstop=40, dt=0.5)
            # Check that only this cell type spiked
            assert (
                np.unique(np.array(net.cell_response.spike_gids))
                == net.gid_ranges[cell_type]
            ).all()
            del net, dpl


def test_tonic_biases_docstring_examples():
    """Test each example call given in the Network.add_tonic_bias docstring."""
    # Example 1: dict amplitude, no gid -- applies to all cells of both types
    net = neymotin_2020_model()
    net.add_tonic_bias(amplitude={"L2_pyramidal": 1.0, "L5_pyramidal": 2.0})
    assert net.external_biases["tonic"]["L2_pyramidal"]["amplitude"] == 1.0
    assert net.external_biases["tonic"]["L5_pyramidal"]["amplitude"] == 2.0
    assert net.external_biases["tonic"]["L2_pyramidal"]["gid"] == list(
        net.gid_ranges["L2_pyramidal"]
    )
    assert net.external_biases["tonic"]["L5_pyramidal"]["gid"] == list(
        net.gid_ranges["L5_pyramidal"]
    )

    # Example 2: float amplitude, single gid (int)
    net = neymotin_2020_model()
    single_gid = list(net.gid_ranges["L2_pyramidal"])[0]
    net.add_tonic_bias(amplitude=1.0, gid=single_gid)
    assert net.external_biases["tonic"]["L2_pyramidal"]["amplitude"] == 1.0
    assert net.external_biases["tonic"]["L2_pyramidal"]["gid"] == [single_gid]

    # Example 3: float amplitude, gid as a flat list spanning multiple cell types
    net = neymotin_2020_model()
    l2_gids = list(net.gid_ranges["L2_pyramidal"])[:2]
    l5_gid = list(net.gid_ranges["L5_pyramidal"])[0]
    net.add_tonic_bias(amplitude=1.0, gid=l2_gids + [l5_gid])
    assert net.external_biases["tonic"]["L2_pyramidal"]["amplitude"] == 1.0
    assert net.external_biases["tonic"]["L5_pyramidal"]["amplitude"] == 1.0
    assert net.external_biases["tonic"]["L2_pyramidal"]["gid"] == sorted(l2_gids)
    assert net.external_biases["tonic"]["L5_pyramidal"]["gid"] == [l5_gid]

    # Example 4: float amplitude, gid as a {cell_type: gid(s)} dictionary
    net = neymotin_2020_model()
    l2_gids = list(net.gid_ranges["L2_pyramidal"])[:2]
    l5_gid = list(net.gid_ranges["L5_pyramidal"])[0]
    net.add_tonic_bias(
        amplitude=1.0,
        gid={"L2_pyramidal": l2_gids, "L5_pyramidal": l5_gid},
    )
    assert net.external_biases["tonic"]["L2_pyramidal"]["amplitude"] == 1.0
    assert net.external_biases["tonic"]["L5_pyramidal"]["amplitude"] == 1.0
    assert net.external_biases["tonic"]["L2_pyramidal"]["gid"] == l2_gids
    assert net.external_biases["tonic"]["L5_pyramidal"]["gid"] == [l5_gid]

    # Example 5: dict amplitude, gid as a matching {cell_type: gid(s)} dictionary
    net = neymotin_2020_model()
    l2_gids = list(net.gid_ranges["L2_pyramidal"])[:2]
    l5_gid = list(net.gid_ranges["L5_pyramidal"])[0]
    net.add_tonic_bias(
        amplitude={"L2_pyramidal": 1.0, "L5_pyramidal": 2.0},
        gid={"L2_pyramidal": l2_gids, "L5_pyramidal": l5_gid},
    )
    assert net.external_biases["tonic"]["L2_pyramidal"]["amplitude"] == 1.0
    assert net.external_biases["tonic"]["L5_pyramidal"]["amplitude"] == 2.0
    assert net.external_biases["tonic"]["L2_pyramidal"]["gid"] == l2_gids
    assert net.external_biases["tonic"]["L5_pyramidal"]["gid"] == [l5_gid]

    # Example 6: dict amplitude, gid dictionary using the string 'all' for one
    # cell type and an explicit gid for the other
    net = neymotin_2020_model()
    l5_gid = list(net.gid_ranges["L5_pyramidal"])[0]
    net.add_tonic_bias(
        amplitude={"L2_pyramidal": 1.0, "L5_pyramidal": 2.0},
        gid={"L2_pyramidal": "all", "L5_pyramidal": l5_gid},
    )
    assert net.external_biases["tonic"]["L2_pyramidal"]["amplitude"] == 1.0
    assert net.external_biases["tonic"]["L5_pyramidal"]["amplitude"] == 2.0
    assert net.external_biases["tonic"]["L2_pyramidal"]["gid"] == list(
        net.gid_ranges["L2_pyramidal"]
    )
    assert net.external_biases["tonic"]["L5_pyramidal"]["gid"] == [l5_gid]


def test_tonic_biases_validation():
    """Test that erroneous inputs to tonic biases are caught."""
    net = neymotin_2020_model()
    good_amplitude = {"L2_pyramidal": 0.5, "L5_pyramidal": 1.0}

    # Test that the rules about input LOGIC and types are enforced
    # ----------------------------------------------------------------------------------
    # This section is intended to check that our validation that arguments are formatted
    # correctly, typed correctly, and that the logical relationships BETWEEN arguments
    # are enforced (in all their many variants). The next section will check that the
    # values of arguments are valid with respect to the network.
    #
    # Check amplitude argument
    with pytest.raises(
        TypeError, match="amplitude must be an instance of int, float, or dict"
    ):
        net.add_tonic_bias(amplitude="foo", gid=35)

    # Check time arguments
    with pytest.raises(ValueError, match="Duration of tonic input cannot be negative"):
        net.add_tonic_bias(amplitude=good_amplitude, t0=5.0, tstop=4.0)
    with pytest.raises(ValueError, match="End time of tonic input cannot be negative"):
        net.add_tonic_bias(amplitude=good_amplitude, t0=5.0, tstop=-1.0)

    # Check gid argument for logic and type rules
    # If amplitude is a float, either gid or cell_type (deprecated) are now required
    with pytest.raises(ValueError, match="`gid` must be specified"):
        net.add_tonic_bias(amplitude=0.1, t0=5.0, tstop=6.0)
    with pytest.raises(
        TypeError, match="gid must be an instance of int, list, or dict"
    ):
        net.add_tonic_bias(amplitude={"L2_pyramidal": 0.5}, gid="foo")

    # When 'gid' is a single int, an 'amplitude' dict may only have one entry.
    with pytest.raises(
        ValueError,
        match="When `amplitude` is a dictionary and `gid` is an int, "
        "the dictionary must contain only one key-value pair",
    ):
        net.add_tonic_bias(amplitude=good_amplitude, gid=35)
    # When both 'amplitude' and 'gid' are dicts, their keys must match.
    with pytest.raises(ValueError, match="the keys of both dictionaries must match"):
        net.add_tonic_bias(amplitude={"L2_pyramidal": 0.5}, gid={"L5_pyramidal": [170]})

    # A gid dict value that is a string must be exactly 'all'.
    with pytest.raises(ValueError, match="the only valid option is 'all'"):
        net.add_tonic_bias(amplitude={"L2_pyramidal": 0.5}, gid={"L2_pyramidal": "foo"})

    # A gid dict value must be an int, list, or the string 'all'.
    with pytest.raises(
        TypeError, match=r"gid.values\(\) must be an instance of int, list, or str"
    ):
        net.add_tonic_bias(amplitude={"L2_pyramidal": 0.5}, gid={"L2_pyramidal": 1.5})

    # An empty 'gid' list raises an error that no biases can be defined.
    with pytest.raises(
        ValueError,
        match="The provided 'gid' argument is empty, therefore no biases",
    ):
        net.add_tonic_bias(amplitude={"L2_pyramidal": 0.5}, gid=[])

    # An empty gid list for a cell type in a 'gid' dict warns that no biases have been
    # defined for that cell type.
    with pytest.raises(
        ValueError,
        match=(
            "The provided 'gid' argument for cell type 'L2_pyramidal' is empty, "
            "therefore no biases"
        ),
    ):
        net.add_tonic_bias(amplitude={"L2_pyramidal": 0.5}, gid={"L2_pyramidal": []})

    # Related tests for the deprecated cell_type argument
    # -----------------------------------
    with pytest.raises(
        ValueError,
        match=("When using the deprecated 'cell_type' argument, the 'gid'"),
    ):
        with pytest.warns(FutureWarning, match="cell_type argument will be"):
            net.add_tonic_bias(
                cell_type="L2_pyramidal",
                gid=35,
                bias_name="tonic_soma",
                amplitude=3,
                t0=10,
                tstop=15,
            )

    with pytest.raises(
        TypeError, match="amplitude must be an instance of float or int"
    ):
        with pytest.warns(FutureWarning, match="cell_type argument will be"):
            net.add_tonic_bias(
                cell_type="L5_pyramidal",
                amplitude={"L2_pyramidal": 0.1},
                t0=5.0,
                tstop=6.0,
            )

    with pytest.raises(ValueError, match="Duration of tonic input cannot be negative"):
        with pytest.warns(FutureWarning, match="cell_type argument will be"):
            net.add_tonic_bias(cell_type="L2_pyramidal", amplitude=1, t0=5.0, tstop=4.0)

    with pytest.raises(ValueError, match="End time of tonic input cannot be negative"):
        with pytest.warns(FutureWarning, match="cell_type argument will be"):
            net.add_tonic_bias(
                cell_type="L2_pyramidal", amplitude=1.0, t0=5.0, tstop=-1.0
            )

    # Test that the checks of input VALUES are enforced
    # ----------------------------------------------------------------------------------
    # This section is intended to check that the values of arguments are valid with
    # respect to the network.
    #
    # Test that the checks of bias_name are enforced
    net_repeat = neymotin_2020_model()
    net_repeat.add_tonic_bias(amplitude={"L2_pyramidal": 0.5}, bias_name="tonic")
    with pytest.raises(
        ValueError, match="Bias named tonic already defined for L2_pyramidal"
    ):
        net_repeat.add_tonic_bias(amplitude={"L2_pyramidal": 0.5}, bias_name="tonic")

    # Test that the checks of section are enforced
    with pytest.raises(ValueError, match="section 'apical_4' does not exist. Section"):
        net.add_tonic_bias(amplitude={"L2_pyramidal": 0.5}, section="apical_4")

    # Test that the checks of cell type names are enforced
    with pytest.raises(ValueError, match=r"Provided cell type must be one of"):
        net.add_tonic_bias(amplitude={"name_nonexistent": 1.0}, t0=0.0, tstop=4.0)

    with pytest.raises(ValueError, match=r"Provided cell type must be one of"):
        with pytest.warns(FutureWarning, match=r"cell_type argument will be"):
            net.add_tonic_bias(
                cell_type="name_nonexistent", amplitude=1.0, t0=0.0, tstop=4.0
            )
    with pytest.raises(ValueError, match=r"Provided cell type must be one of"):
        net.add_tonic_bias(
            amplitude=1.0, gid={"name_nonexistent": [26]}, t0=0.0, tstop=4.0
        )

    # Test that the checks of gid input are enforced
    # -----------------------------------------
    # In the default network, gids 35, 36 are L2_pyramidal and gid 170 is L5_pyramidal.
    #
    # A gid outside the network's gid ranges is rejected.
    with pytest.raises(
        ValueError, match="Invalid gid '999', not found in Network.gid_ranges"
    ):
        net.add_tonic_bias(amplitude={"L2_pyramidal": 0.5}, gid={"L2_pyramidal": 999})

    # An int gid whose cell type is absent from the 'amplitude' dict is rejected.
    with pytest.raises(
        ValueError,
        match=(
            "GID '170' is of cell type 'L5_pyramidal', but this cell type is not "
            "present in the 'amplitude' dictionary."
        ),
    ):
        net.add_tonic_bias(amplitude={"L2_pyramidal": 0.5}, gid=170)

    # A gid must belong to the cell type it is keyed under in the 'gid' dict; gid 170
    # is L5_pyramidal, not L2_pyramidal.
    with pytest.raises(
        ValueError,
        match=(
            "GID '170' belongs to cell type 'L5_pyramidal' instead of the "
            "argument-provided cell type for this gid: 'L2_pyramidal'."
        ),
    ):
        net.add_tonic_bias(amplitude=0.5, gid={"L2_pyramidal": 170})

    # An 'amplitude' dict cannot name a cell type that no provided gid belongs to;
    # here gids 35 and 36 are both L2_pyramidal, but 'amplitude' also names
    # L5_pyramidal.
    with pytest.raises(
        ValueError,
        match="'amplitude' dictionary contains cell types that are not present",
    ):
        net.add_tonic_bias(amplitude=good_amplitude, gid=[35, 36])


def test_network_mesh(fix_default_params):
    """Test mesh for defining cell positions biases."""
    params = fix_default_params

    # Test custom mesh_shape
    mesh_shape = (2, 3)
    net = Network(params, mesh_shape=mesh_shape)
    assert net._N_pyr_x == mesh_shape[0]
    assert net._N_pyr_y == mesh_shape[1]
    assert net.gid_ranges["L2_basket"] == range(0, 3)
    assert len(net.pos_dict["L2_pyramidal"]) == (mesh_shape[0] * mesh_shape[1])
    del net

    # Test default mesh_shape loaded
    net = Network(params)
    assert net._N_pyr_x == 10
    assert net._N_pyr_y == 10
    assert net.gid_ranges["L2_basket"] == range(0, 35)
    del net

    with pytest.raises(ValueError, match="mesh_shape must be"):
        net = Network(params, mesh_shape=(-2, 3))

    with pytest.raises(TypeError, match="mesh_shape\\[0\\] must be"):
        net = Network(params, mesh_shape=(2.0, 3))

    with pytest.raises(TypeError, match="mesh_shape must be"):
        net = Network(params, mesh_shape="abc")  # noqa: F841


@pytest.mark.parametrize(
    "fix_net_model",
    [
        "fix_net_neymotin_2020",
        "fix_net_duecker_ET",
        "fix_net_law_2021",
        "fix_net_calcium",
    ],
)
def test_network_models_mesh(fix_net_model, request):
    mesh_shape = (2, 3)

    net_model = request.getfixturevalue(fix_net_model)
    net, _ = net_model(mesh_shape=mesh_shape)
    dp = simulate_dipole(net, tstop=40.0, dt=0.5)
    assert dp is not None
    assert len(dp[0].times) > 0
    assert np.all(np.isfinite(dp[0].data["agg"]))
    assert net._N_pyr_x == mesh_shape[0]
    assert net._N_pyr_y == mesh_shape[1]
    assert len(net.pos_dict["L2_pyramidal"]) == mesh_shape[0] * mesh_shape[1]
    assert len(net.pos_dict["L5_pyramidal"]) == mesh_shape[0] * mesh_shape[1]
    del net, dp


@pytest.mark.parametrize(
    "fix_net_model,use_dataframe",
    [
        ("fix_net_neymotin_2020", False),
        ("fix_net_neymotin_2020", True),
        ("fix_net_duecker_ET", False),
    ],
)
def test_set_global_synaptic_gains(fix_net_model, request, use_dataframe):
    """Test synaptic gains setter"""
    net_model = request.getfixturevalue(fix_net_model)
    net, net_customizations = net_model(
        **({"use_dataframe": True} if use_dataframe else {})
    )
    inh_name_suffix = net_customizations["inh_name_suffix"]
    short_inh_name_suffix = net_customizations["short_inh_name_suffix"]
    nb_base = NetworkBuilder(net)

    e_cell_names = ["L2_pyramidal", "L5_pyramidal"]
    i_cell_names = [f"L2_{inh_name_suffix}", f"L5_{inh_name_suffix}"]

    # Type check on gains
    arg_names = ["e_e", "e_i", "i_e", "i_i"]
    for arg in arg_names:
        with pytest.raises(TypeError, match="must be an instance of int or"):
            net.set_global_synaptic_gains(**{arg: "abc"})

        with pytest.raises(ValueError, match="must be non-negative"):
            net.set_global_synaptic_gains(**{arg: -1})

    with pytest.raises(TypeError, match="must be an instance of bool"):
        net.set_global_synaptic_gains(copy="True")

    # Single argument check with copy
    net_updated = net.set_global_synaptic_gains(e_e=2.0, copy=True)
    if use_dataframe == False:
        for conn in net_updated.connectivity:
            if conn["src_type"] in e_cell_names and conn["target_type"] in e_cell_names:
                assert conn["nc_dict"]["gain"] == 2.0
            else:
                assert conn["nc_dict"]["gain"] == 1.0
    else:
        conn_idxs = pick_connection_from_dataframe(
            net_updated, src_gids=list(net_updated.cell_types)
        )
        for conn_idx in conn_idxs:
            conn = net_updated.connectivity_df[
                net_updated.connectivity_df["conn_idx"] == conn_idx
            ]
            if (
                conn["src_type"].iloc[0] in e_cell_names
                and conn["target_type"].iloc[0] in e_cell_names
            ):
                assert (conn["gain"] == 2.0).all()
            else:
                assert (conn["gain"] == 1.0).all()

    # Ensure that the original network gains did not change
    if use_dataframe == False:
        for conn in net.connectivity:
            assert conn["nc_dict"]["gain"] == 1.0
    else:
        conn_idxs = pick_connection_from_dataframe(net, src_gids=list(net.cell_types))
        for conn_idx in conn_idxs:
            conn = net.connectivity_df[net.connectivity_df["conn_idx"] == conn_idx]
            assert (conn["gain"] == 1.0).all()

    # Single argument with inplace change
    net.set_global_synaptic_gains(i_e=0.5, copy=False)
    if use_dataframe == False:
        for conn in net.connectivity:
            if conn["src_type"] in i_cell_names and conn["target_type"] in e_cell_names:
                assert conn["nc_dict"]["gain"] == 0.5
            else:
                assert conn["nc_dict"]["gain"] == 1.0
    else:
        conn_idxs = pick_connection_from_dataframe(net, src_gids=list(net.cell_types))
        for conn_idx in conn_idxs:
            conn = net.connectivity_df[net.connectivity_df["conn_idx"] == conn_idx]
            if (
                conn["src_type"].iloc[0] in i_cell_names
                and conn["target_type"].iloc[0] in e_cell_names
            ):
                assert (conn["gain"] == 0.5).all()
            else:
                assert (conn["gain"] == 1.0).all()

    # Two argument check
    net.set_global_synaptic_gains(i_e=0.5, i_i=0.25, copy=False)
    if use_dataframe == False:
        for conn in net.connectivity:
            if conn["src_type"] in i_cell_names and conn["target_type"] in e_cell_names:
                assert conn["nc_dict"]["gain"] == 0.5
            elif (
                conn["src_type"] in i_cell_names and conn["target_type"] in i_cell_names
            ):
                assert conn["nc_dict"]["gain"] == 0.25
            else:
                assert conn["nc_dict"]["gain"] == 1.0
    else:
        conn_idxs = pick_connection_from_dataframe(net, src_gids=list(net.cell_types))
        for conn_idx in conn_idxs:
            conn = net.connectivity_df[net.connectivity_df["conn_idx"] == conn_idx]
            if (
                conn["src_type"].iloc[0] in i_cell_names
                and conn["target_type"].iloc[0] in e_cell_names
            ):
                assert (conn["gain"] == 0.5).all()
            elif (
                conn["src_type"].iloc[0] in i_cell_names
                and conn["target_type"].iloc[0] in i_cell_names
            ):
                assert (conn["gain"] == 0.25).all()
            else:
                assert (conn["gain"] == 1.0).all()

    # Check weights are altered
    def _get_weight(nb, conn_name, idx=0):
        return nb.ncs[conn_name][idx].weight[0]

    nb_updated = NetworkBuilder(net)
    # i_e check
    assert (
        _get_weight(nb_updated, f"L2{short_inh_name_suffix}_L2Pyr_gabaa")
        / _get_weight(nb_base, f"L2{short_inh_name_suffix}_L2Pyr_gabaa")
    ) == 0.5
    # i_i check
    assert (
        _get_weight(
            nb_updated, f"L2{short_inh_name_suffix}_L2{short_inh_name_suffix}_gabaa"
        )
        / _get_weight(
            nb_base, f"L2{short_inh_name_suffix}_L2{short_inh_name_suffix}_gabaa"
        )
    ) == 0.25
    # Unaltered check
    assert (
        _get_weight(nb_updated, f"L2Pyr_L5{short_inh_name_suffix}_ampa")
        / _get_weight(nb_base, f"L2Pyr_L5{short_inh_name_suffix}_ampa")
    ) == 1

    # Verify network can be simulated with very heterogeneous gains
    if use_dataframe == False:
        net.connectivity[1]["nc_dict"]["gain"] = 0.37
    else:
        net.connectivity_df.loc[net.connectivity_df["conn_idx"] == 1, "gain"] = 0.37
    dpls = simulate_dipole(net, tstop=40.0, dt=0.5, n_trials=1)
    assert len(dpls[0].times) > 0


class TestPickConnection:
    """Tests for the pick_connection function."""

    @pytest.mark.parametrize("arg_name", ["src_gids", "target_gids", "loc", "receptor"])
    def test_1argument_none(self, base_network, arg_name):
        """Tests passing None as an argument value."""
        net, _ = deepcopy(base_network)
        kwargs = {"net": net, f"{arg_name}": None}
        indices = pick_connection(**kwargs)
        assert len(indices) == 0

    @pytest.mark.parametrize("use_dataframe", [False, True])
    @pytest.mark.parametrize("arg_name", ["src_gids", "target_gids"])
    def test_1argument_gids_range(self, arg_name, use_dataframe):
        """Tests passing range as an argument value."""
        net, _ = _build_base_network(use_dataframe=use_dataframe)
        test_range = range(2)
        kwargs = {"net": net, f"{arg_name}": test_range}

        if use_dataframe == False:
            indices = pick_connection(**kwargs)
            for conn_idx in indices:
                assert set(test_range).issubset(net.connectivity[conn_idx][arg_name])
        else:
            df_col = {"src_gids": "src_gid", "target_gids": "target_gid"}[arg_name]
            indices_df = pick_connection_from_dataframe(**kwargs)
            gids_by_conn = net.connectivity_df.groupby("conn_idx")[df_col].apply(set)
            for conn_idx in indices_df:
                assert set(test_range).issubset(gids_by_conn[conn_idx])

    @pytest.mark.parametrize("use_dataframe", [False, True])
    @pytest.mark.parametrize(
        "arg_name,value",
        [
            ("src_gids", "L2_pyramidal"),
            ("target_gids", "L2_pyramidal"),
            ("loc", "soma"),
            ("receptor", "gabaa"),
        ],
    )
    def test_1argument_str(self, arg_name, value, use_dataframe):
        """Tests passing string as an argument value."""
        net, _ = _build_base_network(use_dataframe=use_dataframe)
        kwargs = {"net": net, f"{arg_name}": value}

        if use_dataframe == False:
            indices = pick_connection(**kwargs)
            for conn_idx in indices:
                if arg_name in ("src_gids", "target_gids"):
                    # arg specifies a subset of item gids (within gid_ranges)
                    assert net.connectivity[conn_idx][arg_name].issubset(
                        net.gid_ranges[value]
                    )
                else:
                    # arg and item specify equivalent string descriptors
                    assert net.connectivity[conn_idx][arg_name] == value
        else:
            df_col = {
                "src_gids": "src_gid",
                "target_gids": "target_gid",
                "loc": "template_loc",
                "receptor": "receptor",
            }[arg_name]
            indices_df = pick_connection_from_dataframe(**kwargs)
            # group once instead of re-filtering the whole dataframe per conn_idx
            grouped = net.connectivity_df.groupby("conn_idx")
            for conn_idx in indices_df:
                conn_rows = grouped.get_group(conn_idx)
                if arg_name in ("src_gids", "target_gids"):
                    assert set(conn_rows[df_col]).issubset(net.gid_ranges[value])
                else:
                    assert (conn_rows[df_col] == value).all()

    @pytest.mark.parametrize("use_dataframe", [False, True])
    @pytest.mark.parametrize(
        "arg_name,value",
        [
            ("src_gids", 0),
            ("target_gids", 35),
        ],
    )
    def test_1argument_gids_int(self, arg_name, value, use_dataframe):
        """Tests that connections are not missing when passing one gid."""
        net, _ = _build_base_network(use_dataframe=use_dataframe)
        kwargs = {"net": net, f"{arg_name}": value}

        if use_dataframe == False:
            indices = pick_connection(**kwargs)
            for conn_idx in range(len(net.connectivity)):
                if conn_idx in indices:
                    assert value in net.connectivity[conn_idx][arg_name]
                else:
                    assert value not in net.connectivity[conn_idx][arg_name]
        else:
            df_col = {"src_gids": "src_gid", "target_gids": "target_gid"}[arg_name]
            indices_df = pick_connection_from_dataframe(**kwargs)
            gids_by_conn = net.connectivity_df.groupby("conn_idx")[df_col].apply(set)
            for conn_idx, gids in gids_by_conn.items():
                if conn_idx in indices_df:
                    assert value in gids
                else:
                    assert value not in gids

    @pytest.mark.parametrize("use_dataframe", [False, True])
    @pytest.mark.parametrize(
        "arg_name,value",
        [
            ("src_gids", ["L2_basket", "L5_basket"]),
            ("target_gids", ["L2_pyramidal", "L5_pyramidal"]),
        ],
    )
    def test_1argument_list_of_cell_types_str(self, arg_name, value, use_dataframe):
        """Tests passing a list of valid strings"""
        net, _ = _build_base_network(use_dataframe=use_dataframe)
        kwargs = {"net": net, f"{arg_name}": value}
        true_gid_set = set(
            list(net.gid_ranges[value[0]]) + list(net.gid_ranges[value[1]])
        )

        if use_dataframe == False:
            indices = pick_connection(**kwargs)
            pick_gid_list = []
            for idx in indices:
                pick_gid_list.extend(net.connectivity[idx][arg_name])
            assert true_gid_set == set(pick_gid_list)
        else:
            # a single isin() mask covers all matched conn_idx at once -- no
            # need to loop and re-filter per conn_idx.
            df_col = {"src_gids": "src_gid", "target_gids": "target_gid"}[arg_name]
            indices_df = pick_connection_from_dataframe(**kwargs)
            pick_gid_list_df = net.connectivity_df.loc[
                net.connectivity_df["conn_idx"].isin(indices_df), df_col
            ].tolist()
            assert true_gid_set == set(pick_gid_list_df)

    @pytest.mark.parametrize("use_dataframe", [False, True])
    @pytest.mark.parametrize(
        "arg_name,value",
        [
            ("src_gids", [0, 5]),
            ("target_gids", [35, 34]),
        ],
    )
    def test_1argument_list_of_gids_int(self, arg_name, value, use_dataframe):
        """Tests passing a list of valid ints."""
        net, _ = _build_base_network(use_dataframe=use_dataframe)
        kwargs = {"net": net, f"{arg_name}": value}

        if use_dataframe == False:
            indices = pick_connection(**kwargs)
            true_idx_list = []
            for idx, conn in enumerate(net.connectivity):
                if any([val in conn[arg_name] for val in value]):
                    true_idx_list.append(idx)
            assert indices == true_idx_list
        else:
            df_col = {"src_gids": "src_gid", "target_gids": "target_gid"}[arg_name]
            indices_df = pick_connection_from_dataframe(**kwargs)
            gids_by_conn = net.connectivity_df.groupby("conn_idx")[df_col].apply(set)
            true_idx_list_df = [
                idx
                for idx, gids in gids_by_conn.items()
                if any(val in gids for val in value)
            ]
            assert indices_df == true_idx_list_df

    @pytest.mark.parametrize(
        "src_gids,target_gids,loc,receptor",
        [
            ("evdist1", None, "proximal", None),
            ("evprox1", None, "distal", None),
            (None, None, "distal", "gabab"),
            ("L2_pyramidal", None, None, "gabab"),
            ("L2_basket", "L2_basket", "proximal", "nmda"),
            ("L2_pyramidal", "L2_basket", "distal", "gabab"),
        ],
    )
    def test_no_match(self, base_network, src_gids, target_gids, loc, receptor):
        """Tests no matches returned for non-configured connections."""
        net, _ = deepcopy(base_network)
        indices = pick_connection(
            net, src_gids=src_gids, target_gids=target_gids, loc=loc, receptor=receptor
        )
        assert len(indices) == 0

    @pytest.mark.parametrize(
        "src_gids,target_gids,loc,receptor",
        [
            (0.0, None, None, None),
            ([0.0], None, None, None),
            (None, 35.0, None, None),
            (None, [35.0], None, None),
            (None, [35, [36.0]], None, None),
            (None, None, 1.0, None),
            (None, None, None, 1.0),
        ],
    )
    def test_type_error(self, base_network, src_gids, target_gids, loc, receptor):
        """Tests TypeError when passing floats."""
        net, _ = deepcopy(base_network)
        match = "must be an instance of"
        with pytest.raises(TypeError, match=match):
            pick_connection(
                net,
                src_gids=src_gids,
                target_gids=target_gids,
                loc=loc,
                receptor=receptor,
            )

    @pytest.mark.parametrize(
        "src_gids,target_gids",
        [
            (-1, None),
            ([-1], None),
            (None, -1),
            (None, [-1]),
            ([35, -1], None),
            (None, [35, -1]),
        ],
    )
    def test_invalid_gids_int(self, base_network, src_gids, target_gids):
        """Tests AssertionError when passing negative ints."""
        net, _ = deepcopy(base_network)
        match = "not in net.gid_ranges"
        with pytest.raises(AssertionError, match=match):
            pick_connection(net, src_gids=src_gids, target_gids=target_gids)

    @pytest.mark.parametrize("arg_name", ["src_gids", "target_gids", "loc", "receptor"])
    def test_invalid_str(self, base_network, arg_name):
        """Tests ValueError raises when passing unrecognized string."""
        net, _ = deepcopy(base_network)
        match = f"Invalid value for the '{arg_name}' parameter"
        with pytest.raises(ValueError, match=match):
            kwargs = {"net": net, f"{arg_name}": "invalid_string"}
            pick_connection(**kwargs)

    @pytest.mark.parametrize(
        "src_gids,target_gids,expected",
        [
            ("evdist1", "L5_pyramidal", 2),
            ("evprox1", "L2_basket", 2),
            ("L2_basket", "L2_basket", 0),
        ],
    )
    @pytest.mark.parametrize("use_dataframe", [False, True])
    def test_only_drives_specified(
        self, src_gids, target_gids, expected, use_dataframe
    ):
        """Tests searching a Network with only drive connections added.

        Only searches for drive connectivity should have results.
        """
        params = read_params(hnn_core_root / "param" / "default.json")
        net = Network(params, add_drives_from_params=True, use_dataframe=use_dataframe)
        if use_dataframe == False:
            indices = pick_connection(net, src_gids=src_gids, target_gids=target_gids)
        else:
            indices = pick_connection_from_dataframe(
                net, src_gids=src_gids, target_gids=target_gids
            )
        assert len(indices) == expected


@pytest.mark.parametrize("use_dataframe", [False, True])
def test_rename_cell_types(use_dataframe, fix_load_featureful_tmp_path):
    """Tests renaming cell function"""
    net1, params = _build_base_network(use_dataframe=use_dataframe)

    # Add MORE arbitrary drives to force spiking
    net1.add_evoked_drive(
        name="evdist2",
        mu=5.0,
        sigma=1.0,
        numspikes=1,
        location="distal",
        weights_ampa={"L5_pyramidal": 0.1},
    )
    net1.add_evoked_drive(
        name="evprox2",
        mu=5.0,
        sigma=1.0,
        numspikes=1,
        location="proximal",
        weights_ampa={"L5_basket": 0.1, "L5_pyramidal": 0.1},
    )

    #
    # Make a new network, rename all the cell type names, then test it
    #
    net2 = net1.copy()
    if use_dataframe == False:
        assert net2.connectivity
    else:
        assert not net2.connectivity_df.empty
    # adding a list of new_names
    cell_type_rename_mapping = {
        cell_name: f"{cell_name}_test" for cell_name in net1.cell_types
    }
    net2._rename_cell_types(cell_type_rename_mapping)

    for original_name in cell_type_rename_mapping.keys():
        assert original_name not in net2.cell_types.keys()
        assert original_name not in net2.pos_dict.keys()
        # We should refrain from checking that original names are not in net2,
        # since the original cell_type names are valid substrings of the new
        # cell_type names.
    for new_name in cell_type_rename_mapping.values():
        assert new_name in net2.cell_types.keys()
        assert new_name in net2.pos_dict.keys()
        assert new_name in net2.__repr__()

    # Tests for non-existent original_name error
    invalid_key = "original_name"
    invalid_original_mapping = {invalid_key: "L2_basket"}
    with pytest.raises(ValueError, match=f"'{invalid_key}' is not in cell_types!"):
        net2._rename_cell_types(invalid_original_mapping)

    # Test for already existing new_name error
    invalid_value = "L2_basket_test"
    invalid_new_mapping = {invalid_value: invalid_value}
    with pytest.raises(
        ValueError, match=f"'{invalid_value}' is already in cell_types!"
    ):
        net2._rename_cell_types(invalid_new_mapping)

    #
    # Make another new network, but rename all the celltypes back to their old
    # names, then test that everything works the same
    #
    net3 = net2.copy()
    reverse_mapping = {f"{cell_name}_test": cell_name for cell_name in net1.cell_types}
    net3._rename_cell_types(reverse_mapping)

    for new_name in reverse_mapping.keys():
        assert new_name not in net3.cell_types.keys()
        assert new_name not in net3.pos_dict.keys()
        assert new_name not in net3.__repr__()
    for original_name in reverse_mapping.values():
        assert original_name in net3.cell_types.keys()
        assert original_name in net3.pos_dict.keys()

    assert net3 == net1

    #
    # Test that the networks actually run
    #
    dpls1 = simulate_dipole(net1, tstop=40.0, dt=0.5, n_trials=1)
    plot_dipole(dpls1, show=False)
    net1.cell_response.plot_spikes_raster(show=False)
    net1.cell_response.plot_spikes_hist(show=False)

    dpls2 = simulate_dipole(net2, tstop=40.0, dt=0.5, n_trials=1)
    plot_dipole(dpls2, show=False)
    # Currently, `CellResponse` plotters only auto-display cell-types if they
    # are the canonical four; if we are using different cell-type names, like
    # here, we have to pass in their new names manually.
    net2.cell_response.plot_spikes_raster(
        show=False, cell_types=list(cell_type_rename_mapping.values())
    )
    # Unlike `plot_spikes_raster()`, if we use different cell-type names,
    # `plot_spikes_hist()` does work.
    net2.cell_response.plot_spikes_hist(show=False)

    dpls3 = simulate_dipole(net3, tstop=40.0, dt=0.5, n_trials=1)
    plot_dipole(dpls3, show=False)
    net3.cell_response.plot_spikes_raster(show=False)
    net3.cell_response.plot_spikes_hist(show=False)

    # Test the other main network we use for testing
    net4 = hnn_core.hnn_io.read_network_configuration(fix_load_featureful_tmp_path)

    net4._rename_cell_types(cell_type_rename_mapping)
    dpls4 = simulate_dipole(net4, tstop=40.0, dt=0.5, n_trials=1)
    plot_dipole(dpls4, show=False)
    net4.cell_response.plot_spikes_raster(
        show=False, cell_types=list(cell_type_rename_mapping.values())
    )
    net4.cell_response.plot_spikes_hist(show=False)


@pytest.mark.parametrize(
    "fix_net_model", ["fix_net_neymotin_2020", "fix_net_duecker_ET"]
)
def test_spike_train_drive_formats_and_simulation(fix_net_model, request):
    """Test spike train drive formats are accepted, processed correctly, and simulated."""
    # Create networks
    net_model = request.getfixturevalue(fix_net_model)
    net_dict, _ = net_model()
    net_tuple, _ = net_model()

    # File format will be tested in a temporary directory
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Create dictionary format (Format 1)
        dict_format = {
            "L2_pyramidal": [10.0, 30.0, 20.0],  # test unsorted spikes too
            "L5_pyramidal": [15.0, 25.0, 35.0],
        }

        # Create tuple format (Format 2)
        tuple_format = [
            (10.0, 0),
            (15.0, 1),
            (20.0, 0),
            (25.0, 1),
            (30.0, 0),
            (35.0, 1),
        ]

        # Create test spike files for file format (Format 3)
        # Create a CellResponse object with test data
        cell_types = ["L2_pyramidal", "L5_pyramidal"]
        spike_times = [[10.0, 15.0, 20.0, 25.0, 30.0, 35.0]]
        spike_gids = [[1, 2, 1, 2, 1, 2]]
        spike_types = [
            [
                cell_types[0],
                cell_types[1],
                cell_types[0],
                cell_types[1],
                cell_types[0],
                cell_types[1],
            ]
        ]

        cell_response = CellResponse(
            spike_times=spike_times,
            spike_gids=spike_gids,
            spike_types=spike_types,
            cell_type_names=cell_types,
            cell_type_metadata=None,
        )

        # Write spike data to file
        spike_file_pattern = str(Path(tmp_dir) / "spk_%d.txt")
        cell_response.write(spike_file_pattern)
        file_format = str(Path(tmp_dir) / "spk_*.txt")

        # Add drives to networks with different formats
        net_dict.add_spike_train_drive(
            name="drive_dict",
            spike_data=dict_format,
            location="distal",
            weights_ampa={"L5_pyramidal": 0.1, "L2_pyramidal": 0.05},
            synaptic_delays=1.0,
            conn_seed=42,
        )

        net_tuple.add_spike_train_drive(
            name="drive_tuple",
            spike_data=tuple_format,
            location="distal",
            weights_ampa={"L5_pyramidal": 0.1, "L2_pyramidal": 0.05},
            synaptic_delays=1.0,
            conn_seed=42,
        )

        # Create network for file format testing
        net_file, _ = net_model()
        net_file.add_spike_train_drive(
            name="drive_file",
            spike_data=file_format,
            location="distal",
            weights_ampa={"L5_pyramidal": 0.1, "L2_pyramidal": 0.05},
            synaptic_delays=1.0,
            conn_seed=42,
        )

        # Check all drives were created with correct structure
        for net, drive_name, format_name in [
            (net_dict, "drive_dict", "dictionary"),
            (net_tuple, "drive_tuple", "tuple list"),
            (net_file, "drive_file", "file path"),
        ]:
            # Check drive exists
            assert drive_name in net.external_drives

            # Check drive properties
            drive = net.external_drives[drive_name]
            assert drive["type"] == "spike_train"
            assert drive["n_drive_cells"] == 2

            # Check standardized data structure
            assert "times" in drive["dynamics"]
            assert "gids" in drive["dynamics"]
            assert len(drive["dynamics"]["times"]) == 6

            # Simulate networks
            dpls = simulate_dipole(net, tstop=50.0, dt=0.5, n_trials=1)

            # Verify simulations completed successfully
            assert len(dpls[0].times) > 0

            # Verify spikes were generated
            assert len(net.cell_response.spike_times[0]) > 0

            # Create plots to verify simulation worked correctly
            fig, axes = plt.subplots(2, 1, figsize=(8, 6), constrained_layout=True)
            dpls[0].plot(ax=axes[0], show=False)
            axes[0].set_title(f"Dipole with {format_name} format spike drive")
            net.cell_response.plot_spikes_raster(ax=axes[1], show=False)
            axes[1].set_title(f"Spike raster with {format_name} format spike drive")
            plt.close(fig)


@pytest.mark.parametrize(
    "fix_net_model", ["fix_net_neymotin_2020", "fix_net_duecker_ET"]
)
def test_offline_spike_replay(fix_net_model, request):
    """Test a workflow of offline spike recording and replay between networks."""
    # Create first network (source)
    net_model = request.getfixturevalue(fix_net_model)
    net_A, _ = net_model()

    # Add drive to first network
    net_A.add_evoked_drive(
        name="evdist1",
        mu=50.0,
        sigma=2.0,
        numspikes=1,
        location="distal",
        weights_ampa={"L5_pyramidal": 0.2, "L2_pyramidal": 0.1},
        weights_nmda=None,
        conn_seed=42,
    )

    # Simulate first network
    dpls_A = simulate_dipole(net_A, tstop=100.0, dt=0.5, n_trials=1)

    # Extract spike data from first network
    spike_data = {}
    if net_A.cell_response and net_A.cell_response.spike_times:
        trial_idx = 0
        spike_times = net_A.cell_response.spike_times[trial_idx]
        spike_gids = net_A.cell_response.spike_gids[trial_idx]
        spike_types = net_A.cell_response.spike_types[trial_idx]

        # Filter for pyramidal cells (since we're using these in net_B)
        pyr_mask = np.array(
            [t in ["L2_pyramidal", "L5_pyramidal"] for t in spike_types]
        )
        filtered_times = np.array(spike_times)[pyr_mask]
        filtered_gids = np.array(spike_gids)[pyr_mask]
        filtered_types = np.array(spike_types)[pyr_mask]

        for i in range(len(filtered_times)):
            gid = filtered_gids[i]
            cell_type = filtered_types[i]
            time = filtered_times[i]
            src_id = f"NetA_{cell_type}_GID{gid}"

            if src_id not in spike_data:
                spike_data[src_id] = []

            spike_data[src_id].append(time)

    # Verify we have spikes to replay
    assert len(spike_data) >= 1, "No spikes recorded from source network"
    total_spikes = sum(len(spikes) for spikes in spike_data.values())
    assert total_spikes >= 2, f"Not enough spikes recorded ({total_spikes})"

    # Create second network (target)
    net_B, _ = net_model()

    # Feed spike data to second network
    net_B.add_spike_train_drive(
        name="drive_from_NetA",
        spike_data=spike_data,
        location="distal",
        weights_ampa={"L5_pyramidal": 0.1, "L2_pyramidal": 0.05},
        synaptic_delays=1.0,
        conn_seed=42,
    )

    # Simulate second network
    dpls_B = simulate_dipole(net_B, tstop=150.0, dt=0.5, n_trials=1)

    # Verify both simulations completed successfully
    assert len(dpls_A[0].times) > 0
    assert len(dpls_B[0].times) > 0

    # Verify both networks generated spikes
    assert len(net_A.cell_response.spike_times[0]) > 0
    assert len(net_B.cell_response.spike_times[0]) > 0

    # Create plots to verify correct simulation
    fig, axes = plt.subplots(4, 1, figsize=(10, 12), constrained_layout=True)

    # Source network visualization
    dpls_A[0].plot(ax=axes[0], show=False)
    axes[0].set_title("Source Network: Dipole")

    net_A.cell_response.plot_spikes_raster(ax=axes[1], show=False)
    axes[1].set_title("Source Network: Spike Raster")

    # Target network visualization
    dpls_B[0].plot(ax=axes[2], show=False)
    axes[2].set_title("Target Network: Dipole")

    net_B.cell_response.plot_spikes_raster(ax=axes[3], show=False)
    axes[3].set_title("Target Network: Spike Raster")

    plt.close(fig)


@pytest.mark.parametrize(
    "fix_net_model", ["fix_net_neymotin_2020", "fix_net_duecker_ET"]
)
def test_filter_cell_types(fix_net_model, request):
    """Test filtering of cell types based on cell_metadata."""
    net_model = request.getfixturevalue(fix_net_model)
    net, net_customizations = net_model()
    inh_name_suffix = net_customizations["inh_name_suffix"]

    # Test filtering by a single attribute: layer
    filtered_types = net.filter_cell_types(layer="5")
    assert sorted(filtered_types) == [f"L5_{inh_name_suffix}", "L5_pyramidal"]

    # Test filtering by multiple attributes: layer and electro_type
    filtered_types = net.filter_cell_types(layer="2", electro_type="excitatory")
    assert filtered_types == ["L2_pyramidal"]

    # Test a filter that should return an empty list
    filtered_types = net.filter_cell_types(
        layer="5", electro_type="inhibitory", measure_dipole=True
    )
    assert filtered_types == []

    # Test filtering with a non-existent cell_metadata key
    filtered_types = net.filter_cell_types(non_existent_key="some_value")
    assert filtered_types == []


@pytest.mark.parametrize("use_dataframe", [False, True])
def test_update_weights_metadata(fix_net_neymotin_2020, use_dataframe):
    """Test update_weights with new cell_metadata logic."""
    net, _ = fix_net_neymotin_2020(use_dataframe=use_dataframe)
    e_cell_names = net.filter_cell_types(electro_type="excitatory")
    i_cell_names = net.filter_cell_types(electro_type="inhibitory")

    # Test updating excitatory to inhibitory connections
    net.set_global_synaptic_gains(e_i=2.0)

    if use_dataframe == False:
        for conn in net.connectivity:
            is_e_to_i = (
                conn["src_type"] in e_cell_names and conn["target_type"] in i_cell_names
            )
            if is_e_to_i:
                # Assert that the gain was updated only for E->I connections
                assert conn["nc_dict"]["gain"] == 2.0
            else:
                # Assert that all other gains remain unchanged
                assert conn["nc_dict"]["gain"] == 1.0
    else:
        grouped = net.connectivity_df.groupby("conn_idx")
        src_types = grouped["src_type"].first()
        target_types = grouped["target_type"].first()
        gains = grouped["gain"].apply(set)
        for conn_idx in src_types.index:
            is_e_to_i = (
                src_types[conn_idx] in e_cell_names
                and target_types[conn_idx] in i_cell_names
            )
            expected_gain = 2.0 if is_e_to_i else 1.0
            assert gains[conn_idx] == {expected_gain}


def test_get_global_synaptic_gains(fix_net_neymotin_2020):
    """Test synaptic gains getter."""
    net, _ = fix_net_neymotin_2020()
    assert net.get_global_synaptic_gains() == {
        "e_e": 1.0,
        "e_i": 1.0,
        "i_e": 1.0,
        "i_i": 1.0,
    }
    new_gains = {"e_e": 0.5, "e_i": 1.5, "i_e": 0.75, "i_i": 1.0}
    net.set_global_synaptic_gains(**new_gains)
    assert net.get_global_synaptic_gains() == new_gains


@pytest.mark.parametrize(
    "fix_net_model,use_dataframe",
    [
        ("fix_net_neymotin_2020", False),
        ("fix_net_neymotin_2020", True),
        ("fix_net_duecker_ET", False),
    ],
)
def test_add_connection_threshold_and_gain(fix_net_model, request, use_dataframe):
    """Test adding connections with custom threshold and gain parameters."""
    net_model = request.getfixturevalue(fix_net_model)
    net, net_customizations = net_model(
        **({"use_dataframe": True} if use_dataframe else {})
    )
    inh_name_suffix = net_customizations["inh_name_suffix"]

    # Add connection with custom threshold
    custom_threshold = 15.0
    net.add_connection(
        src_gids="L2_pyramidal",
        target_gids=f"L2_{inh_name_suffix}",
        loc="soma",
        receptor="ampa",
        weight=1e-3,
        delay=1.0,
        lamtha=3.0,
        threshold=custom_threshold,
    )

    # Check that the threshold was set correctly
    if not use_dataframe:
        conn_idx = pick_connection(
            net,
            src_gids="L2_pyramidal",
            target_gids=f"L2_{inh_name_suffix}",
            receptor="ampa",
        )[-1]
        assert net.connectivity[conn_idx]["nc_dict"]["threshold"] == custom_threshold

    else:
        conn_idx = pick_connection_from_dataframe(
            net, src_gids="L2_pyramidal", target_gids="L2_basket", receptor="ampa"
        )[-1]
        drive_conn = net.connectivity_df[net.connectivity_df["conn_idx"] == conn_idx]
        assert (drive_conn["threshold"] == custom_threshold).all()

    # Add connection with custom gain
    custom_gain = 2.5
    net.add_connection(
        src_gids="L5_pyramidal",
        target_gids=f"L5_{inh_name_suffix}",
        loc="soma",
        receptor="ampa",
        weight=1e-3,
        delay=1.0,
        lamtha=3.0,
        gain=custom_gain,
    )
    # Check that the gain was set correctly
    if not use_dataframe:
        conn_idx = pick_connection(
            net,
            src_gids="L5_pyramidal",
            target_gids=f"L5_{inh_name_suffix}",
            receptor="ampa",
        )[-1]
        assert net.connectivity[conn_idx]["nc_dict"]["gain"] == custom_gain

    else:
        conn_idx = pick_connection_from_dataframe(
            net, src_gids="L5_pyramidal", target_gids="L5_basket", receptor="ampa"
        )[-1]
        drive_conn = net.connectivity_df[net.connectivity_df["conn_idx"] == conn_idx]
        assert (drive_conn["gain"] == custom_gain).all()

    # Add connection with both custom threshold and gain
    net.add_connection(
        src_gids=f"L2_{inh_name_suffix}",
        target_gids="L2_pyramidal",
        loc="soma",
        receptor="gabaa",
        weight=1e-3,
        delay=1.0,
        lamtha=3.0,
        threshold=custom_threshold,
        gain=custom_gain,
    )

    # Check that both were set correctly
    if not use_dataframe:
        conn_idx = pick_connection(
            net,
            src_gids=f"L2_{inh_name_suffix}",
            target_gids="L2_pyramidal",
            receptor="gabaa",
        )[-1]
        assert net.connectivity[conn_idx]["nc_dict"]["threshold"] == custom_threshold
        assert net.connectivity[conn_idx]["nc_dict"]["gain"] == custom_gain

    else:
        conn_idx = pick_connection_from_dataframe(
            net, src_gids="L2_basket", target_gids="L2_pyramidal", receptor="gabaa"
        )[-1]
        drive_conn = net.connectivity_df[net.connectivity_df["conn_idx"] == conn_idx]
        assert (drive_conn["threshold"] == custom_threshold).all()
        assert (drive_conn["gain"] == custom_gain).all()

    # Test that default threshold is inherited from network when threshold=None
    net.add_connection(
        src_gids=f"L5_{inh_name_suffix}",
        target_gids="L5_pyramidal",
        loc="soma",
        receptor="gabaa",
        weight=1e-3,
        delay=1.0,
        lamtha=3.0,
        threshold=None,  # Should use net.threshold
        gain=1.5,
    )

    if not use_dataframe:
        conn_idx = pick_connection(
            net,
            src_gids=f"L5_{inh_name_suffix}",
            target_gids="L5_pyramidal",
            receptor="gabaa",
        )[-1]
        assert net.connectivity[conn_idx]["nc_dict"]["threshold"] == net.threshold
        assert net.connectivity[conn_idx]["nc_dict"]["gain"] == 1.5

    else:
        conn_idx = pick_connection_from_dataframe(
            net, src_gids="L5_basket", target_gids="L5_pyramidal", receptor="gabaa"
        )[-1]
        drive_conn = net.connectivity_df[net.connectivity_df["conn_idx"] == conn_idx]
        assert (drive_conn["threshold"] == net.threshold).all()
        assert (drive_conn["gain"] == 1.5).all()


def test_get_cell_index_by_synapse_type():
    """Test _get_cell_index_by_synapse_type helper function."""
    net = neymotin_2020_model()

    e_gids, i_gids = _get_cell_index_by_synapse_type(net)

    # Check that excitatory cells are correctly identified
    expected_e_gids = list(net.gid_ranges["L2_pyramidal"]) + list(
        net.gid_ranges["L5_pyramidal"]
    )
    assert sorted(e_gids) == sorted(expected_e_gids)

    # Check that inhibitory cells are correctly identified
    expected_i_gids = list(net.gid_ranges["L2_basket"]) + list(
        net.gid_ranges["L5_basket"]
    )
    assert sorted(i_gids) == sorted(expected_i_gids)

    # Ensure no overlap between excitatory and inhibitory
    assert len(set(e_gids).intersection(set(i_gids))) == 0


@pytest.mark.parametrize("use_dataframe", [False, True])
def test_check_global_synaptic_gains_uniformity(use_dataframe):
    """Test _check_global_synaptic_gains_uniformity function."""
    net = neymotin_2020_model(use_dataframe=use_dataframe)

    # Set some global gains
    net.set_global_synaptic_gains(e_e=0.5)

    # With uniform gains (default), should return True (no warning)
    result = _check_global_synaptic_gains_uniformity(net)
    assert result is True

    # Make gains non-uniform by setting different gains for different connections
    # Get two e_e connections
    if use_dataframe == False:
        l2p_l2p_conns = pick_connection(
            net, src_gids="L2_pyramidal", target_gids="L2_pyramidal"
        )
        net.connectivity[l2p_l2p_conns[0]]["nc_dict"]["gain"] = 1.0
        net.connectivity[l2p_l2p_conns[1]]["nc_dict"]["gain"] = 2.0
    else:
        l2p_l2p_conns = pick_connection_from_dataframe(
            net, src_gids="L2_pyramidal", target_gids="L2_pyramidal"
        )
        net.connectivity_df.loc[
            net.connectivity_df["conn_idx"] == l2p_l2p_conns[0], "gain"
        ] = 1.0
        net.connectivity_df.loc[
            net.connectivity_df["conn_idx"] == l2p_l2p_conns[1], "gain"
        ] = 2.0

    # Capture stdout to check for warning message
    with io.StringIO() as buf, redirect_stdout(buf):
        result = _check_global_synaptic_gains_uniformity(net)
        stdout = buf.getvalue()

    # With NON-uniform gains, check should return False
    assert result is False
    assert "WARNING" in stdout
    assert "custom synaptic gain values" in stdout


def test_verbose():
    """Test that verbose flag controls print statements."""

    net = neymotin_2020_model(mesh_shape=(3, 3))

    with io.StringIO() as buf, redirect_stdout(buf):
        simulate_dipole(net, dt=0.5, tstop=40.0, verbose=True)
        assert "Trial 1" in buf.getvalue()

    with io.StringIO() as buf, redirect_stdout(buf):
        simulate_dipole(net, dt=0.5, tstop=40.0, verbose=False)
        assert buf.getvalue() == ""


def test_deprecated_jones_2009_model():
    with pytest.warns(FutureWarning, match="default model with `jones_2009_model`"):
        net = jones_2009_model(add_drives_from_params=True, mesh_shape=(3, 3))

    simulate_dipole(net, dt=0.5, tstop=40.0, verbose=True)
