"""Network class."""

# Authors: Mainak Jas <mjas@mgh.harvard.edu>
#          Sam Neymotin <samnemo@gmail.com>
#          Blake Caldwell <blake_caldwell@brown.edu>
#          Christopher Bailey <cjb@cfin.au.dk>
#          Nick Tolley <nicholas_tolley@brown.edu>
#          Ryan Thorpe <ryan_thorpe@brown.edu>

import itertools as it
from copy import deepcopy
from collections import OrderedDict, defaultdict
from typing import Dict
import numpy as np
import warnings

from .cell_response import read_spikes
from .drives import _drive_cell_event_times
from .drives import _get_target_properties, _add_drives_from_params
from .drives import _check_drive_parameter_values, _check_poisson_rates
from .cells_default import pyramidal, basket
from .params import _long_name
from .viz import plot_cells
from .externals.mne import _validate_type, _check_option
from .extracellular import ExtracellularArray
from .check import _check_gids, _gid_to_type, _string_input_to_list
from .hnn_io import write_network_configuration, network_to_dict
from .externals.mne import copy_doc
from .utils import _replace_dict_identifier
import pandas as pd
import inspect


def _create_cell_coords(n_pyr_x, n_pyr_y, z_coord, inplane_distance):
    """Creates coordinate grid and place cells in it.

    Parameters
    ----------
    n_pyr_x : int
        The number of Pyramidal cells in x direction.
    n_pyr_y : int
        The number of Pyramidal cells in y direction.
    z_coord : float
        Expressed as a positive DEPTH of L2 relative to L5 pyramidal cell
        somas, where L5 is defined to lie at z==0. Interlaminar weight/delay
        calculations (lamtha) are not affected. The basket cells are
        arbitrarily placed slightly above (L5) and slightly below (L2) their
        respective pyramidal cell layers.
    inplane_distance : float
        The grid spacing of pyramidal cells (in um). Note that basket cells are
        placed in an uneven formation. Each one of them lies on a grid point
        together with a pyramidal cell, though (overlapping).

    Returns
    -------
    layer_dict : dict of list of tuple (x, y, z)
        Dictionary containing coordinate positions of 'layers'. After calling
        '_create_cell_coords', user can create their 'Network.pos_dict' by mapping
        'origin' and their celltypes onto the different layers in 'layer_dict'. Keys are
        'L2_bottom', 'L2_mid', 'L5_bottom', 'L5_mid', and 'origin'.

    Notes
    -----
    Common positions are all located at origin.
    Sort of a hack because of redundancy.
    """

    def _calc_pyramidal_coord(xxrange, yyrange, z_coord):
        list_coords = [pos for pos in it.product(xxrange, yyrange, [z_coord])]
        return list_coords

    def _calc_basket_coord(n_x, n_y, z_coord, inplane_distance, weight):
        xzero = np.arange(0, n_x, 3) * inplane_distance
        xone = np.arange(1, n_x, 3) * inplane_distance
        # split even and odd y vals
        yeven = np.arange(0, n_y, 2) * inplane_distance
        yodd = np.arange(1, n_y, 2) * inplane_distance
        # create general list of x,y coords and sort it
        coords = [pos for pos in it.product(xzero, yeven)] + [
            pos for pos in it.product(xone, yodd)
        ]
        coords_sorted = sorted(coords, key=lambda pos: pos[1])

        # append the z value for position
        list_coords = [
            (pos_xy[0], pos_xy[1], weight * z_coord) for pos_xy in coords_sorted
        ]
        return list_coords

    def _calc_origin(xxrange, yyrange, z_coord):
        # origin's z component isn't used in calculating distance functions.
        # will be used for adding external drives.
        origin_x = xxrange[int((len(xxrange) - 1) // 2)]
        origin_y = yyrange[int((len(yyrange) - 1) // 2)]
        origin_z = np.floor(z_coord / 2)
        origin = (origin_x, origin_y, origin_z)
        return origin

    # Calculate distances
    xxrange = np.arange(n_pyr_x) * inplane_distance
    yyrange = np.arange(n_pyr_y) * inplane_distance

    # Create layer dictionary with anatomical layer positions
    layer_dict = {
        "L5_bottom": _calc_pyramidal_coord(xxrange, yyrange, z_coord=0),
        "L2_bottom": _calc_pyramidal_coord(xxrange, yyrange, z_coord=z_coord),
        "L5_mid": _calc_basket_coord(
            n_pyr_x,
            n_pyr_y,
            z_coord=z_coord,
            inplane_distance=inplane_distance,
            weight=0.2,
        ),
        "L2_mid": _calc_basket_coord(
            n_pyr_x,
            n_pyr_y,
            z_coord=z_coord,
            inplane_distance=inplane_distance,
            weight=0.8,
        ),
        "origin": _calc_origin(xxrange, yyrange, z_coord),
    }

    return layer_dict


def _compare_lists(s, t):
    """
    Compares lists for equality

    From https://stackoverflow.com/a/7829388
    """
    t = list(t)  # make a mutable copy
    try:
        for elem in s:
            t.remove(elem)
    except ValueError:
        return False
    return not t


import numpy as np
import pandas as pd

columns = [
    "src_gid",
    "target_gid",
    "src_type",
    "target_type",
    "receptor",
    "template_loc",
    "actual_section",
    "segX",
    "weight",
    "delay",
    "lamtha",
    "threshold",
    "gain",
]

positive_columns = ["delay", "lamtha", "gain"]  # should have positive values
numerical_columns = [
    "segX",
    "weight",
    "delay",
    "lamtha",
    "threshold",
    "gain",
]  # should be a numerical value


def validate_Connectivity_df(net, df, raise_on_error=True):
    # list of errors raised
    errors = []

    # dataframe is empty
    if len(df) == 0:
        errors.append("conn_dataframe is empty.")
        if raise_on_error and errors:
            raise ValueError(f"Connectivity Dataframe is empty")
            # we will have to terminate in between as can't do any operation on empty
            return errors

    # dataframe lacks some columns
    missing_columns = [c for c in columns if c not in df.columns]
    if missing_columns:
        errors.append(f"Missing column(s): {missing_columns}. Expected: {columns}")
        if raise_on_error and errors:
            raise ValueError(
                f"conn_dataframe check failed ({len(errors)} issue(s)):\n"
                + "\n".join(f"  - {e}" for e in errors)
            )
        return errors

    # dataframe has extra columns
    extra_columns = [c for c in df.columns if c not in columns]
    if extra_columns:
        errors.append(f"Unexpected column(s): {extra_columns}")

    # dataframe contains Nan (null) values
    null_counts = df[columns].isnull().sum()
    null_counts = null_counts[null_counts > 0]
    if len(null_counts) > 0:
        errors.append(
            "Null values in: "
            + ", ".join(f"{col} ({count})" for col, count in null_counts.items())
        )

    # for every numerical column , it confirms whether it is numeric or not
    for col in numerical_columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"'{col}' is not numeric (dtype={df[col].dtype})")
            continue
        non_finite_mask = ~np.isfinite(df[col])
        if non_finite_mask.sum() > 0:
            bad_indices = df.index[non_finite_mask].tolist()[:10]
            errors.append(
                f"'{col}' has {non_finite_mask.sum()} non-finite value(s) at {bad_indices}"
            )

    # checks whether a positive columns doesn't contain negative values
    for column_name in positive_columns:
        if column_name not in df.columns or not pd.api.types.is_numeric_dtype(
            df[column_name]
        ):
            continue
        negative_rows = df[df[column_name] < 0]
        if len(negative_rows) > 0:
            errors.append(
                f"'{column_name}' has {len(negative_rows)} negative value(s), e.g. row {negative_rows.index[0]}={negative_rows[column_name].iloc[0]}"
            )

    # segX is out of 0 and 1
    if pd.api.types.is_numeric_dtype(df["segX"]):
        out_of_range_rows = df[(df["segX"] < 0) | (df["segX"] > 1)]
        if len(out_of_range_rows) > 0:
            errors.append(
                f"'segX' out of [0,1] in {len(out_of_range_rows)} row(s), e.g. row {out_of_range_rows.index[0]}={out_of_range_rows['segX'].iloc[0]}"
            )

    known_cell_types = set(net.cell_types.keys())
    known_src_types = set(net.gid_ranges.keys())  # includes drives

    #
    unknown_src_types = set(df["src_type"].unique()) - known_src_types
    if unknown_src_types:
        errors.append(f"Unknown src_type(s): {sorted(unknown_src_types)}")

    unknown_target_types = set(df["target_type"].unique()) - known_cell_types
    if unknown_target_types:
        errors.append(
            f"Unknown target_type(s): {sorted(unknown_target_types)} (must be a real cell type)"
        )

    for target_type in df["target_type"].unique():
        if target_type not in net.cell_types:
            continue
        cell = net.cell_types[target_type]["cell_object"]
        valid_receptors = set(cell.synapses.keys())
        rows_for_target = df[df["target_type"] == target_type]
        unknown_receptors = set(rows_for_target["receptor"].unique()) - valid_receptors
        if unknown_receptors:
            errors.append(
                f"Unknown receptor(s) {sorted(unknown_receptors)} for target_type='{target_type}'"
            )

    for target_type in df["target_type"].unique():
        if target_type not in net.cell_types:
            continue
        cell = net.cell_types[target_type]["cell_object"]
        valid_locations = set(cell.sect_loc.keys()) | set(cell.sections.keys())
        rows_for_target = df[df["target_type"] == target_type]

        unknown_template_locs = (
            set(rows_for_target["template_loc"].unique()) - valid_locations
        )
        if unknown_template_locs:
            errors.append(
                f"Unknown template_loc {sorted(unknown_template_locs)} for target_type='{target_type}'"
            )

        unknown_actual_sections = (
            set(rows_for_target["actual_section"].unique()) - valid_locations
        )
        if unknown_actual_sections:
            errors.append(
                f"Unknown actual_section {sorted(unknown_actual_sections)} for target_type='{target_type}'"
            )

    for src_type in df["src_type"].unique():
        if src_type not in net.gid_ranges:
            continue
        valid_range = net.gid_ranges[src_type]
        rows_for_src = df[df["src_type"] == src_type]
        out_of_range_rows = rows_for_src[~rows_for_src["src_gid"].isin(valid_range)]
        if len(out_of_range_rows) > 0:
            bad_gids = sorted(out_of_range_rows["src_gid"].unique())[:10]
            errors.append(
                f"{len(out_of_range_rows)} row(s) have src_gid outside range for src_type='{src_type}' ({valid_range.start}-{valid_range.stop - 1}): {bad_gids}"
            )

    for target_type in df["target_type"].unique():
        if target_type not in net.gid_ranges:
            continue
        valid_range = net.gid_ranges[target_type]
        rows_for_target = df[df["target_type"] == target_type]
        out_of_range_rows = rows_for_target[
            ~rows_for_target["target_gid"].isin(valid_range)
        ]
        if len(out_of_range_rows) > 0:
            bad_gids = sorted(out_of_range_rows["target_gid"].unique())[:10]
            errors.append(
                f"{len(out_of_range_rows)} row(s) have target_gid outside range for target_type='{target_type}' ({valid_range.start}-{valid_range.stop - 1}): {bad_gids}"
            )

    range_starts = [r.start for r in net.gid_ranges.values()]
    range_stops = [r.stop for r in net.gid_ranges.values()]
    full_gid_span = (
        (0, 0) if not range_starts else (min(range_starts), max(range_stops))
    )

    src_type_mismatch_flags = []
    for _, row in df.iterrows():
        if row["src_gid"] in range(*full_gid_span):
            src_type_mismatch_flags.append(
                net.gid_to_type(row["src_gid"]) != row["src_type"]
            )
        else:
            src_type_mismatch_flags.append(False)
    src_type_mismatch = pd.Series(src_type_mismatch_flags, index=df.index)
    if src_type_mismatch.sum() > 0:
        errors.append(
            f"{src_type_mismatch.sum()} row(s) have src_gid whose real type != src_type: {df.index[src_type_mismatch].tolist()[:10]}"
        )

    target_type_mismatch_flags = []
    for _, row in df.iterrows():
        if row["target_gid"] in range(*full_gid_span):
            target_type_mismatch_flags.append(
                net.gid_to_type(row["target_gid"]) != row["target_type"]
            )
        else:
            target_type_mismatch_flags.append(False)
    target_type_mismatch = pd.Series(target_type_mismatch_flags, index=df.index)
    if target_type_mismatch.sum() > 0:
        errors.append(
            f"{target_type_mismatch.sum()} row(s) have target_gid whose real type != target_type: {df.index[target_type_mismatch].tolist()[:10]}"
        )

    drive_names = (
        set(net.external_drives.keys()) if hasattr(net, "external_drives") else set()
    )
    target_types_that_are_drives = set(df["target_type"].unique()) & drive_names
    if target_types_that_are_drives:
        errors.append(
            f"target_type contains drive name(s): {sorted(target_types_that_are_drives)}"
        )

    duplicate_row_count = df.duplicated().sum()
    if duplicate_row_count > 0:
        errors.append(
            f"{duplicate_row_count} exact duplicate row(s) found — likely added twice."
        )

    if raise_on_error and errors:
        raise ValueError(
            f"conn_dataframe check failed ({len(errors)} issue(s)):\n"
            + "\n".join(f"  - {e}" for e in errors)
        )
    return errors


def _connection_probability(conn, probability, conn_seed=None):
    """Remove/keep a random subset of connections.

    Parameters
    ----------
    conn : Instance of _Connectivity object
        Object specifying the biophysical parameters and src target pairs
        of a specific connection class. Function modifies conn in place.
    probability : float
        Probability of connection between any src-target pair.
        Defaults to 1.0 producing an all-to-all pattern.
    conn_seed : int
        Optional initial seed for random number generator (default: None).
        Used to randomly remove connections when probability < 1.0.

    Notes
    -----
    num_srcs and num_targets are not updated after pruning connections.
    These variables are meant to describe the set of original connections
    before they are randomly removed.

    The probability attribute will store the most recent value passed to
    this function. As such, this number does not accurately describe the
    connections probability of the original set after successive calls.
    """
    # Random number generator for random connection selection
    rng = np.random.default_rng(conn_seed)
    _validate_type(probability, float, "probability")
    if probability <= 0.0 or probability >= 1.0:
        raise ValueError("probability must be in the range (0,1)")
    # Flatten connections into a list of targets.
    all_connections = np.concatenate(
        [target_src_pair for target_src_pair in conn["gid_pairs"].values()]
    )
    n_connections = np.round(len(all_connections) * probability).astype(int)

    # Select a random subset of connections to retain.
    new_connections = rng.choice(
        range(len(all_connections)), n_connections, replace=False
    )
    remove_srcs = list()
    connection_idx = 0
    for src_gid, target_src_pair in conn["gid_pairs"].items():
        target_new = list()
        for target_gid in target_src_pair:
            if connection_idx in new_connections:
                target_new.append(target_gid)
            connection_idx += 1

        # Update targets for src_gid
        if target_new:
            conn["gid_pairs"][src_gid] = target_new
        else:
            remove_srcs.append(src_gid)
    # Remove src_gids with no targets
    for src_gid in remove_srcs:
        conn["gid_pairs"].pop(src_gid)


def pick_connection(net, src_gids=None, target_gids=None, loc=None, receptor=None):
    """Returns indices of connections that match search parameters.

    Parameters
    ----------
    net : Instance of Network object
        The Network object
    src_gids : str | int | range | list of int | None
        Identifier for source cells. Passing str arguments
        ('L2_pyramidal', 'L2_basket', 'L5_pyramidal', 'L5_basket') is
        equivalent to passing a list of gids for the relevant cell type.
        source - target connections are made in an all-to-all pattern.
    target_gids : str | int | range | list of int | None
        Identifier for targets of source cells. Passing str arguments
        ('L2_pyramidal', 'L2_basket', 'L5_pyramidal', 'L5_basket') is
        equivalent to passing a list of gids for the relevant cell type.
        source - target connections are made in an all-to-all pattern.
    loc : str | list of str | None
        Location of synapse on target cell. Must be
        'proximal', 'distal', or 'soma'. Note that inhibitory synapses
        (receptor='gabaa' or 'gabab') of L2 pyramidal neurons are only
        valid loc='soma'.
    receptor : str | list of str | None
        Synaptic receptor of connection. Must be one of:
        'ampa', 'nmda', 'gabaa', or 'gabab'.

    Returns
    -------
    conn_indices : list of int
        List of indices corresponding to items in net.connectivity.
        Connection indices are included if any of the provided parameter
        values are present in a connection.

    Notes
    -----
    Passing a list of values to a single parameter corresponds to a
    logical OR operation across indices. For example,
    loc=['distal', 'proximal'] returns all connections that target
    distal or proximal dendrites.

    Passing  multiple parameters corresponds to a logical AND operation.
    For example, net.pick_connection(loc='distal', receptor='ampa')
    returns only the indices of connections that target the distal
    dendrites and have ampa receptors.
    """

    # Convert src and target gids to lists
    valid_srcs = list(net.gid_ranges.keys())  # includes drives as srcs
    valid_targets = list(net.cell_types.keys())
    src_gids_checked = _check_gids(
        src_gids, net.gid_ranges, valid_srcs, "src_gids", same_type=False
    )
    target_gids_checked = _check_gids(
        target_gids, net.gid_ranges, valid_targets, "target_gids", same_type=False
    )

    _validate_type(loc, (str, list, None), "loc", "str, list, or None")
    _validate_type(receptor, (str, list, None), "receptor", "str, list, or None")

    valid_loc = ["proximal", "distal", "soma"]
    valid_receptor = ["ampa", "nmda", "gabaa", "gabab"]

    # Convert receptor and loc to list
    loc_list = _string_input_to_list(loc, valid_loc, "loc")
    receptor_list = _string_input_to_list(receptor, valid_receptor, "receptor")

    # Create lookup dictionaries
    src_dict, target_dict = defaultdict(list), defaultdict(list)
    loc_dict, receptor_dict = defaultdict(list), defaultdict(list)
    for conn_idx, conn in enumerate(net.connectivity):
        # Store connections matching each src_gid
        for src_gid in conn["src_gids"]:
            src_dict[src_gid].append(conn_idx)

        # Store connections matching each target_gid
        for target_gid in conn["target_gids"]:
            target_dict[target_gid].append(conn_idx)

        # Store connections matching each location
        loc_dict[conn["loc"]].append(conn_idx)

        # Store connections matching each receptor
        receptor_dict[conn["receptor"]].append(conn_idx)

    # Look up conn indices that match search terms and add to set.
    conn_set = set()
    search_pairs = [
        (src_gids_checked, src_dict),
        (target_gids_checked, target_dict),
        (loc_list, loc_dict),
        (receptor_list, receptor_dict),
    ]
    for search_terms, search_dict in search_pairs:
        if search_terms:
            inner_set = set()
            # Union of indices which match inputs for single parameter
            for term in search_terms:
                inner_set = inner_set.union(search_dict.get(term, list()))

            # Empty search
            if not inner_set:
                return list()
            # Initial search has results
            elif inner_set and not conn_set:
                conn_set = inner_set.copy()
            # Subsequent searches have results
            elif inner_set and conn_set:
                # Intersect across parameters
                conn_set = conn_set.intersection(inner_set)
                # If at any point there's no matching elements, return empty
                if not conn_set:
                    return list()

    return sorted(conn_set)


def pick_connection_from_dataframe(
    net, src_gids=None, target_gids=None, loc=None, receptor=None
):
    valid_srcs = list(net.gid_ranges.keys())  # includes drives as srcs
    valid_targets = list(net.cell_types.keys())
    src_gids_checked = _check_gids(
        src_gids, net.gid_ranges, valid_srcs, "src_gids", same_type=False
    )
    target_gids_checked = _check_gids(
        target_gids, net.gid_ranges, valid_targets, "target_gids", same_type=False
    )

    _validate_type(loc, (str, list, None), "loc", "str, list, or None")
    _validate_type(receptor, (str, list, None), "receptor", "str, list, or None")

    valid_loc = ["proximal", "distal", "soma"]
    valid_receptor = ["ampa", "nmda", "gabaa", "gabab"]

    # Convert receptor and loc to list
    loc_list = _string_input_to_list(loc, valid_loc, "loc")
    receptor_list = _string_input_to_list(receptor, valid_receptor, "receptor")

    conn_df = net.connectivity_df
    any_search_applied = False

    if src_gids_checked:  # get a list of source gids
        conn_df = conn_df[conn_df["src_gid"].isin(src_gids_checked)]
        any_search_applied = True

    if target_gids_checked:  # we get a list of target gids
        conn_df = conn_df[conn_df["target_gid"].isin(target_gids_checked)]
        any_search_applied = True

    if loc_list:  # location list
        conn_df = conn_df[conn_df["template_loc"].isin(loc_list)]
        any_search_applied = True

    if receptor_list:  # receptor list
        conn_df = conn_df[conn_df["receptor"].isin(receptor_list)]
        any_search_applied = True

    if not any_search_applied:
        return list()

    return sorted(conn_df["conn_idx"].unique().tolist())


def _get_cell_index_by_synapse_type(net):
    """Returns the indices of excitatory and inhibitory cells in the Network.

    This function extracts the source GIDs (cell ID) of excitatory and inhibitory cells
    based on their connection types. Excitatory and inhibitory cells are identified by
    their electrophysiological metadata values. This does *not* return GIDs of external
    drives.

    Parameters
    ----------
    net : Instance of Network object
        The Network object

    Returns
    -------
    e_cell_gids : list
        The source GIDs of excitatory cells.
    i_cell_gids : list
        The source GIDs of inhibitory cells.
    """
    e_cell_gids = list()
    i_cell_gids = list()
    for cell_type_name, cell_data in net.cell_types.items():
        if cell_data["cell_metadata"].get("electro_type") == "excitatory":
            e_cell_gids.extend(net.gid_ranges[cell_type_name])
        elif cell_data["cell_metadata"].get("electro_type") == "inhibitory":
            i_cell_gids.extend(net.gid_ranges[cell_type_name])

    return e_cell_gids, i_cell_gids


class Network:
    """The Network class.

    Parameters
    ----------
    params : dict
        The parameters to use for constructing the network.
    add_drives_from_params : bool, default=False
        If True, add drives as defined in the params-dict. NB this is mainly
        for backward-compatibility with HNN GUI, and will be deprecated in a
        future release.
    legacy_mode : bool, default=False
        Set to True by default to enable matching HNN GUI output when drives
        are added suitably. Will be deprecated in a future release.
    mesh_shape : tuple of int (default: (10, 10))
        Defines the (n_x, n_y) shape of the grid of pyramidal cells.
    pos_dict : dict of list of tuple (x, y, z), optional
        Dictionary containing the coordinate positions of all cells. Keys are
        'L2_pyramidal', 'L5_pyramidal', 'L2_basket', 'L5_basket', or any external drive
        name. If you specify "pos_dict", you MUST also specify your own "cell_types"
        argument (see below).
    cell_types : dict of dict of (Cell | dict), optional
        Dictionary containing names of real cell types in the network (e.g. 'L2_basket')
        as keys and child-dictionaries describing the cell type. If you specify
        "cell_types", you MUST also specify your own "pos_dict" argument (see
        above). The child-dictionary contains two keys: "cell_object" and
        "cell_metadata". The value of "cell_object" is the corresponding Cell instance
        of the cell type being described, and this instance is used as a template for
        the other cells of its type in the population. The value of "cell_metadata" is a
        dictionary containing several key-values pairs that describe different aspects
        of the cell type, described below:
            - "morpho_type" : either "basket" or "pyramidal"
            - "electro_type" : either "inhibitory" or "excitatory"
            - "layer" : either "2" or "5"
            - "measure_dipole" : either True or False
            - "reference": optional

    Attributes
    ----------
    cell_types : dict of dict of (Cell | dict)
        Dictionary containing names of real cell types in the network (e.g. 'L2_basket')
        as keys and child-dictionaries describing the cell type. The child-dictionary
        contains two keys: "cell_object" and "cell_metadata". The value of "cell_object"
        is the corresponding Cell instance of the cell type being described, and this
        instance is used as a template for the other cells of its type in the
        population. The value of "cell_metadata" is a dictionary containing several
        key-values pairs that describe different aspects of the cell type, described
        below:
            - "morpho_type" : either "basket" or "pyramidal"
            - "electro_type" : either "inhibitory" or "excitatory"
            - "layer" : either "2" or "5"
            - "measure_dipole" : either True or False
            - "reference": optional
    gid_ranges : dict
        A dictionary of unique identifiers of each real and artificial cell
        in the network. Every cell type is represented by a key read from
        cell_types, followed by keys read from external_drives. The value
        of each key is a range of ints, one for each cell in given category.
        Examples: 'L2_basket': range(0, 270), 'evdist1': range(272, 542), etc
    pos_dict : dict of list of tuple (x, y, z)
        Dictionary containing the coordinate positions of all cells.
        Keys are 'L2_pyramidal', 'L5_pyramidal', 'L2_basket', 'L5_basket',
        or any external drive name.
    cell_response : CellResponse
        An instance of the CellResponse object.
    external_drives : dict (keys: drive names) of dict (keys: parameters)
        The external driving inputs to the network. Drives are added by
        defining their spike-time dynamics, and their connectivity to the real
        cells of the network. Event times are instantiated before simulation,
        and are stored under the ``'events'``-key (list of list; first
        index for trials, second for event time lists for each drive cell).
    external_biases : dict of dict (bias parameters for each cell type)
        The parameters of bias inputs to cell somata, e.g., tonic current clamp
    connectivity : list of dict
        List of dictionaries specifying each cell-cell and drive-cell
        connection
    rec_arrays : dict
        Stores electrode position information and voltages recorded by them
        for extracellular potential measurements. Multiple electrode arrays
        may be defined as unique keys. The values of the dictionary are
        instances of :class:`hnn_core.extracellular.ExtracellularArray`.
    threshold : float
        Firing threshold of all cells.
    delay : float
        Synaptic delay in ms.

    Notes
    -----
    ``net = neymotin_2020_model(params)`` is the recommended path for creating a
    network. Instantiating the network as ``net = Network(params)`` will
    produce a network with no cell-to-cell connections. As such,
    connectivity information contained in ``params`` will be ignored.
    """

    def __init__(
        self,
        params,
        use_dataframe=False,
        add_drives_from_params=False,
        legacy_mode=False,
        mesh_shape=(10, 10),
        pos_dict=None,
        cell_types=None,
    ):
        # Save the parameters used to create the Network
        _validate_type(params, dict, "params")
        self._params = params

        # The `model_variant` attribute is currently used to distinguish Duecker-style
        # networks from all other networks. Duecker-style networks are fundamentally
        # different from classic Neymotin (aka Jones) -style networks, in terms of cell
        # types, cell type names, baseline correction values for dipoles, etc. As of
        # `master` branch's following commit (on 2026-09-02):
        # https://github.com/jonescompneurolab/hnn-core/commit/49f210fb41481ab859537e9b3e32a74117ae95fc
        # `model_variant` can have any of the following values, based on the
        # corresponding functions of `network_models.py`:
        #
        # - `duecker_ET_model` -> Duecker-style network
        # - {`neymotin_2020_model`, `jones_2009_model`, `law_2021_model`, `calcium_model`} -> Jones-style network
        # - `None` -> Jones-style network (default)
        #
        # The case of `None` can arise in two ways: (1) the user is using a (probably
        # old) script that creates a raw `Network` object from scratch, or (2) the user
        # is loading a network from a JSON file that was created before the
        # `model_variant` attribute was added to the `Network` class. In either case,
        # the default behavior is to treat the network as a Jones-style network.
        #
        # TODO: AES The only exception to this is users who are CURRENTLY using an BETA
        # version of the Duecker model off of an old branch from before `model_variant`
        # was introduced. Soon, these users will be forced to migrate to the latest
        # version of the Duecker model code, and this relevant backwards-compatible code
        # will be deleted.
        self._model_variant = params.get("model_variant", None)

        # Initialise a dictionary of cell ID's, which get used when the
        # network is constructed ('built') in NetworkBuilder
        # We want it to remain in each Network object, so that the user can
        # interrogate a built and simulated net. In addition, CellResponse is
        # attached to a Network during simulation---Network is the natural
        # place to keep this information. Order matters: cell gids first, then
        # artificial drive cells
        self.gid_ranges = OrderedDict()
        self._n_gids = 0  # utility: keep track of last GID
        self._verbose = True
        self._baseline_correction_applied = False

        # XXX this can be removed once tests are made independent of HNN GUI
        # creates nc_dict-entries for ALL cell types

        self._legacy_mode = legacy_mode
        if self._legacy_mode:
            warnings.warn(
                "Legacy mode is used solely to maintain compatibility with"
                ".param files of the old HNN GUI. This feature will be "
                "deprecrated in future releases.",
                FutureWarning,
                stacklevel=1,
            )
        self.connectivity_df = pd.DataFrame()
        self.cell_response = None
        # external drives and biases
        self.external_drives = dict()
        self.external_biases = dict()
        # network connectivity
        self.connectivity = ConnectivityList()
        self.threshold = self._params["threshold"]
        self.delay = 1.0
        self.use_dataframe = use_dataframe
        if isinstance(self.use_dataframe, pd.DataFrame):
            self.connectivity_df = use_dataframe
        # extracellular recordings (if applicable)
        self.rec_arrays = dict()

        # simulation-time params
        self._tstop = None
        self._dt = None
        self._counter = 0

        # contents of pos_dict determines all downstream inferences of
        # cell counts, real and artificial
        self._n_cells = 0  # used in tests and MPIBackend checks
        self.pos_dict = dict()
        self.cell_types = dict()
        # set the mesh shape
        _validate_type(mesh_shape, tuple, "mesh_shape")
        _validate_type(mesh_shape[0], int, "mesh_shape[0]")
        _validate_type(mesh_shape[1], int, "mesh_shape[1]")

        if mesh_shape[0] < 1 or mesh_shape[1] < 1:
            raise ValueError(
                f"mesh_shape must be a tuple of positive integers, got: {mesh_shape}"
            )

        self._N_pyr_x = mesh_shape[0]
        self._N_pyr_y = mesh_shape[1]

        # Handle positions and cell types
        # ------------------------------------------------------------------------------
        if cell_types is not None or pos_dict is not None:
            # Input validation
            # --------------------------------------------------------------------------
            # If a user is specifying their own cell_types, they must also specify
            # pos_dict:
            if pos_dict is None:
                raise ValueError(
                    "If custom 'cell_types' are provided to Network, you must "
                    "also provide a custom 'pos_dict'."
                )
            # Vice versa:
            elif cell_types is None:
                raise ValueError(
                    "If a custom 'pos_dict' is provided to Network, you must "
                    "also provide custom 'cell_types'."
                )
            # Test that the keys of pos_dict and cell_types are well-formed:
            pos_dict_keys = set(pos_dict.keys())
            if "origin" not in pos_dict_keys:
                raise ValueError("Origin must be defined for your custom 'pos_dict'")
            pos_dict_keys.remove("origin")
            cell_type_keys = set(cell_types.keys())
            if not (cell_type_keys <= pos_dict_keys):
                raise ValueError(
                    "All keys of 'pos_dict' must be present in 'cell_types'. "
                    f"'pos_dict' keys: {pos_dict_keys}, 'cell_types' keys: {cell_type_keys}"
                )
            for ct in cell_types.keys():
                if "zdist_origin" not in cell_types[ct]["cell_metadata"].keys():
                    raise ValueError(
                        "zdist_origin must be defined for each cell type in "
                        "your custom 'cell_types' metadata"
                    )
            _validate_type(pos_dict, dict, "pos_dict")
            _validate_type(cell_types, dict, "cell_types")

            # Use provided positions and cell types
            # --------------------------------------------------------------------------
            self.pos_dict = deepcopy(pos_dict)

            # Add cell types from provided dictionary
            for cell_name, cell_template in cell_types.items():
                self._add_cell_type(
                    cell_name,
                    self.pos_dict[cell_name],
                    cell_template=cell_template,
                )

            # Since we're in the initializer, we must calculate our inplane distance
            # strictly from the custom pos_dict:
            inlay_dist = []
            for cell_type in self.cell_types.keys():
                # For this cell type, this does the following:
                # 1. Grab all the unique, sorted x-coordinates of the cell type.
                # 2. Grab all the distances between each unique, sorted x-coordinate of
                #     the cell type.
                # 3. Grab all the unique, sorted y-coordinates of the cell type.
                # 4. Grab all the distances between each unique, sorted y-coordinate of
                #    the cell type.
                # 5. Check that there is at least one distance in the x and y
                #     directions. If not, warn the user, and override the in-plane
                #     distance for that dimension to be 1.0, in order to prevent NaNs.
                # 6. Concatenate the provided distances into a single array, and take
                #     the mean. This gets you an "average in-plane distance" for this
                #     cell type in the X and Y (but not Z!) directions.
                x_diffs = np.diff(np.unique(np.array(self.pos_dict[cell_type])[:, 0]))
                y_diffs = np.diff(np.unique(np.array(self.pos_dict[cell_type])[:, 1]))

                for dim_diffs, dimension in [(x_diffs, "X"), (y_diffs, "Y")]:
                    if len(dim_diffs) == 0:
                        warnings.warn(
                            f"Zero distance between cells of type '{cell_type}' "
                            f"in the {dimension} dimension in the provided 'pos_dict'. "
                            "\n"
                            "This can happen if: "
                            "\n"
                            "- you are simulating a network with only a single cell of "
                            "this cell type, e.g. using `mesh_shape=(1, 1)`."
                            "\n"
                            f"- the positions of '{cell_type}' in your 'pos_dict' "
                            f"are all the same in the {dimension} dimension. "
                            "\n"
                            "If this is not intentional, check your 'pos_dict'!"
                        )
                        # Note for developers: In the warned cases above, it should be
                        # safe to override the problematic dimension's in-plane distance
                        # to 1.0. This allows the problematic dimension to still use its
                        # full lamtha value when it is used in
                        #
                        # Cell.parconnect_from_src ->
                        # cell.py::_get_gaussian_connection ->
                        # cell.py::_calculate_gaussian
                        #
                        # instead of hitting a divide-by-NaN error. Additionally, if the
                        # OTHER dimension has valid in-plane distances (such as cells in
                        # a line), then those will still be taken into account when
                        # ultimately calculating the `self._inplane_distance` below.
                        if dimension == "X":
                            x_diffs = np.array([1.0])
                        elif dimension == "Y":
                            y_diffs = np.array([1.0])

                current_dist = np.mean(np.concatenate((x_diffs, y_diffs)))
                inlay_dist.append(current_dist)

            self._inplane_distance = np.min(np.array(inlay_dist))

            # Since we're in the initializer, we must also calculate our layer separation
            # strictly from the custom pos_dict:
            for cell_type in self.cell_types:
                if self.cell_types[cell_type]["cell_metadata"]["zdist_origin"] == 1:
                    # Define "layer separation" using the mean z-coordinate (the third
                    # element of the pos_dict tuples) of the celltype that has
                    # `zdist_origin == 1` in its metadata (typically the layer
                    # 2/3 pyramidal cell type). This is meant to identify the distance
                    # between the somas of pyramidal cells in layer 2/3 versus those in
                    # layer 5.
                    #
                    self._layer_separation = np.mean(
                        np.array(self.pos_dict[cell_type])[:, 2]
                    )

            # Make a backup copies of all the position information, in case the user
            # wants to reset everything to original cell positions
            self._original_pos_dict = deepcopy(self.pos_dict)
            self._original_inplane_distance = deepcopy(self._inplane_distance)
            self._original_layer_separation = deepcopy(self._layer_separation)

            # Since we're in the initializer, we do not need to reposition any drives
            # after creating the above.

        else:
            # Default behavior - create standard network
            from .network_models import default_cell_metadata

            cell_types_default = {
                "L2_basket": {
                    "cell_object": basket(cell_name="L2_basket"),
                    "cell_metadata": deepcopy(default_cell_metadata["L2_basket"]),
                },
                "L2_pyramidal": {
                    "cell_object": pyramidal(cell_name="L2_pyramidal"),
                    "cell_metadata": deepcopy(default_cell_metadata["L2_pyramidal"]),
                },
                "L5_basket": {
                    "cell_object": basket(cell_name="L5_basket"),
                    "cell_metadata": deepcopy(default_cell_metadata["L5_basket"]),
                },
                "L5_pyramidal": {
                    "cell_object": pyramidal(cell_name="L5_pyramidal"),
                    "cell_metadata": deepcopy(default_cell_metadata["L5_pyramidal"]),
                },
            }

            self._inplane_distance = 1.0  # XXX hard-coded default
            self._layer_separation = 1307.4  # XXX hard-coded default

            # Set the relative positions of cells (pos_dict) assuming default cell
            # types. This arranges them in a square grid.
            layer_dict = _create_cell_coords(
                n_pyr_x=self._N_pyr_x,
                n_pyr_y=self._N_pyr_y,
                z_coord=self._layer_separation,
                inplane_distance=self._inplane_distance,
            )

            # Map layers to cell types, for default mapping
            self.pos_dict = {
                "L5_pyramidal": layer_dict["L5_bottom"],
                "L2_pyramidal": layer_dict["L2_bottom"],
                "L5_basket": layer_dict["L5_mid"],
                "L2_basket": layer_dict["L2_mid"],
                "origin": layer_dict["origin"],
            }

            # Make a backup copies of all the position information, in case the user
            # wants to reset everything to original cell positions
            self._original_pos_dict = deepcopy(self.pos_dict)
            self._original_inplane_distance = deepcopy(self._inplane_distance)
            self._original_layer_separation = deepcopy(self._layer_separation)

            # populates self.gid_ranges for the 1st time: order matters for
            # NetworkBuilder!
            for cell_name, cell_template in cell_types_default.items():
                self._add_cell_type(
                    cell_name,
                    self.pos_dict[cell_name],
                    cell_template=cell_template,
                )

        # Must happen after cell types are added
        if add_drives_from_params:
            warnings.warn(
                "add_drives_from_params=True is deprecated. In order to add the "
                "canonical set of drives, please use the appropriate argument to the "
                "network model you are using, such as 'neymotin_2020_model(..., "
                "add_erp_drives=True)' to add canonical ERP drives to the Neymotin "
                "2020 model.",
                FutureWarning,
            )
            _add_drives_from_params(self)

    def __repr__(self):
        class_name = self.__class__.__name__
        # Dynamically create the description based on the current cell types
        descriptions = []
        for cell_name in self.cell_types:
            cell_count = len(self.pos_dict.get(cell_name, []))
            descriptions.append(f"{cell_count} {cell_name} cells")

        # Combine all descriptions into a single string
        description_str = "\n".join(descriptions)

        return f"<{class_name} | {description_str}>"

    def __eq__(self, other):
        if not isinstance(other, Network):
            return NotImplemented

        # Check connectivity
        if (len(self.connectivity) != len(other.connectivity)) or not (
            _compare_lists(self.connectivity, other.connectivity)
        ):
            return False

        if not self.connectivity_df.equals(other.connectivity_df):
            # self improvement . earlier i was earlier doing like

            # if self.connectivty_df != other.connectivity_df ->
            # this would return a dataframe of true or false. Foolish me
            return False

        # Check all other attributes
        attrs_to_ignore = [
            "connectivity",
            "connectivity_df",
        ]  # i couldn't understand why is this in the first place ? As connectvity was present , i also added the dataframe.
        for attr in vars(self).keys():
            if attr.startswith("_") or attr in attrs_to_ignore:
                continue

            if hasattr(self, attr) and hasattr(other, attr):
                if getattr(self, attr) != getattr(other, attr):
                    return False
            else:
                # Does not have the same set of attributes
                return False

        return True

    def _reset_to_original_cell_positions(self):
        """Reset the relative positions of cells to their original positions.

        This resets ``Network.pos_dict``, ``Network._inplane_distance``, and
        ``Network._layer_separation`` to their original values, which were set when the
        Network was first created. This includes whether the original positions were
        using the ``Network`` defaults, or if a user passed their own ``pos_dict`` and
        ``cell_types`` to the constructor and are using the calculated in-plane distance
        and layer separation from that custom ``pos_dict``.

        This can be used to reset your cell positions to a known-good state after
        calling ``Network.update_cell_positions``.
        """
        self.pos_dict = deepcopy(self._original_pos_dict)
        self._inplane_distance = deepcopy(self._original_inplane_distance)
        self._layer_separation = deepcopy(self._original_layer_separation)

        # update drives to be positioned at network origin
        for drive_name, drive in self.external_drives.items():
            pos = [self.pos_dict["origin"]] * drive["n_drive_cells"]
            self.pos_dict[drive_name] = pos

    def update_cell_positions(
        self,
        inplane_distance=None,
        layer_separation=None,
    ):
        """Change relative positions of cells arranged in a square grid.

        Note that it is possible to change one of the parameters without changing the
        other. You must pass at least one argument.

        Parameters
        ----------
        inplane_distance : float, optional
            The in plane-distance (in um) between pyramidal cell somas in the
            square grid. Note that this parameter does not affect the amplitude
            of the dipole moment.
        layer_separation : float, optional
            The separation of pyramidal cell soma layers 2/3 and 5. Note that
            this parameter does not affect the amplitude of the dipole moment.
        """
        # Input validation
        # ------------------------------------------------------------------------------
        if inplane_distance is None and layer_separation is None:
            raise ValueError(
                "At least one of inplane_distance or layer_separation must be provided."
            )
        if np.isnan(self._inplane_distance) or np.isclose(self._inplane_distance, 0.0):
            raise ValueError(
                "Cannot reset cell positions because the current in-plane distance "
                "is NaN or zero. Something has gone wrong at Network creation time."
            )
        if inplane_distance is None:
            inplane_distance = self._inplane_distance
        _validate_type(inplane_distance, (float, int), "inplane_distance")
        if not inplane_distance > 0.0:
            raise ValueError(
                f"In-plane distance must be positive, got: {inplane_distance}"
            )
        if layer_separation is None:
            layer_separation = self._layer_separation
        _validate_type(layer_separation, (float, int), "layer_separation")
        if not layer_separation > 0.0:
            raise ValueError(
                f"Layer separation must be positive, got: {layer_separation}"
            )

        # pos_dict shifting
        # ------------------------------------------------------------------------------
        # There should always be an existing pos_dict by the point in time when this
        # function is called, since it can only be called after the Network is
        # initialized.
        xy_scaling = inplane_distance / self._inplane_distance
        for cell_type in self.cell_types:
            new_zdist = (
                self.cell_types[cell_type]["cell_metadata"]["zdist_origin"]
                * layer_separation
            )
            # Update the positions of the cells in pos_dict:
            # - X and Y coordinates are scaled by the ratio of the new in-plane distance
            #     to the old one, so that their final location is consistent with the
            #     new in-plane distance.
            # - Z coordinates: Because `zdist_origin` is already normalized to [0, 1],
            #     the Z-coordinate is simply multiplied by the new layer separation
            #     distance.
            self.pos_dict[cell_type] = [
                (
                    pos[0] * xy_scaling,
                    pos[1] * xy_scaling,
                    new_zdist,
                )
                for pos in self.pos_dict[cell_type]
            ]

        # Update the position of the origin in pos_dict:
        # - X and Y coordinates are scaled similarly to the celltypes above, via the
        #     ratio of the new in-plane distance to the old one.
        # - The Z coordinate is unchanged since it already defines the '0' value for
        #     `zdist_origin` metadata of cell types.
        origin = self.pos_dict["origin"]
        self.pos_dict["origin"] = (
            origin[0] * xy_scaling,
            origin[1] * xy_scaling,
            origin[2],
        )

        # Update the position of the drives in pos_dict:
        # - Drives are always positioned at the origin of the network (see
        # https://github.com/jonescompneurolab/hnn-core/blob/5ca983a3dd53b6e749c377b24bcba64773debbd3/hnn_core/network.py#L1396
        # so we simply reset their positions to the new origin of the network.
        for drive_name in self.external_drives:
            self.pos_dict[drive_name] = [self.pos_dict["origin"]] * len(
                self.pos_dict[drive_name]
            )

        self._inplane_distance = inplane_distance
        self._layer_separation = layer_separation

    def set_cell_positions(
        self,
        inplane_distance=None,
        layer_separation=None,
    ):
        """Reset relative positions of cells arranged in a square grid (Deprecated)

        This function is deprecated in favor of `Network.update_cell_positions`. Note
        that it is possible to change one of the parameters without changing the other.

        Parameters
        ----------
        inplane_distance : float, optional
            The in plane-distance (in um) between pyramidal cell somas in the
            square grid. Note that this parameter does not affect the amplitude
            of the dipole moment.
        layer_separation : float, optional
            The separation of pyramidal cell soma layers 2/3 and 5. Note that
            this parameter does not affect the amplitude of the dipole moment.
        """
        warnings.warn(
            "`Network.set_cell_positions` will be deprecated in favor of "
            "`Network.update_cell_positions` in future releases.",
            FutureWarning,
            stacklevel=1,
        )
        self.update_cell_positions(
            inplane_distance=inplane_distance,
            layer_separation=layer_separation,
        )

    def copy(self):
        """Return a copy of the Network instance

        The returned copy retains the intrinsic connectivity between cells, as
        well as those of any external drives or biases added to the network.
        The parameters of drive dynamics are also retained, but the
        instantiated ``events`` of the drives are cleared. This allows
        iterating over the values defining drive dynamics, without the need to
        re-define connectivity. Extracellular recording arrays are retained in
        the network, but cleared of existing data.

        Returns
        -------
        net_copy : instance of Network
            A copy of the instance with previous simulation results and
            ``events`` of external drives removed.
        """
        net_copy = deepcopy(self)
        net_copy._reset_drives()
        net_copy._reset_rec_arrays()
        return net_copy

    def add_evoked_drive(
        self,
        name,
        *,
        mu,
        sigma,
        numspikes,
        location,
        n_drive_cells="n_cells",
        cell_specific=True,
        weights_ampa=None,
        weights_nmda=None,
        space_constant=3.0,
        synaptic_delays=0.1,
        probability=1.0,
        event_seed=2,
        conn_seed=3,
    ):
        """Add an 'evoked' external drive to the network

        Parameters
        ----------
        name : str
            Unique name for the drive
        mu : float
            Mean of Gaussian event time distribution
        sigma : float
            Standard deviation of event time distribution
        numspikes : int
            Number of spikes at each target cell
        location : str
            Target location of synapses. Must be an element of
            `Cell.sect_loc` such as 'proximal' or 'distal', which defines a
            group of sections, or an existing section such as 'soma' or
            'apical_tuft' (defined in `Cell.sections` for all targeted cells).
            The parameter `legacy_mode` of the `Network` must be set to `False`
            to target specific sections.
        n_drive_cells : int | 'n_cells'
            The number of drive cells that each contribute an independently
            sampled synaptic spike to the network according to the Gaussian
            time distribution (mu, sigma). If n_drive_cells='n_cells'
            (default) and cell_specific=True, a drive cell gets assigned to
            each available simulated cell in the network with 1-to-1
            connectivity. Otherwise, drive cells are assigned with
            all-to-all connectivity. If you wish to synchronize the timing of
            this evoked drive across the network in a given trial with one
            spike, set n_drive_cells=1 and cell_specific=False.
        cell_specific : bool
            Whether each artificial drive cell has 1-to-1 (True, default) or
            all-to-all (False) connection parameters. Note that 1-to-1
            connectivity requires that n_drive_cells='n_cells', where 'n_cells'
            denotes the number of all available cells that this drive can
            target in the network.
        weights_ampa : dict or None
            Synaptic weights (in uS) of AMPA receptors on each targeted cell
            type (dict keys). Cell types omitted from the dict are set to zero.
        weights_nmda : dict or None
            Synaptic weights (in uS) of NMDA receptors on each targeted cell
            type (dict keys). Cell types omitted from the dict are set to zero.
        synaptic_delays : dict or float
            Synaptic delay (in ms) at the column origin, dispersed laterally as
            a function of the space_constant. If float, applies to all target
            cell types. Use dict to create delay->cell mapping.
        space_constant : float
            Describes lateral dispersion (from the column origin) of synaptic
            weights and delays within the simulated column. The constant is
            measured in the units of ``inplane_distance`` of
            :class:`~hnn_core.Network`. For example, for ``space_constant=3``,
            the weights are modulated by the factor
            ``exp(-(x / (3 * inplane_distance)) ** 2)``, where x is the
            physical distance (in um) between the connected cells in the xy
            plane (delays are modulated by the inverse of this factor).
        probability : dict or float (default: 1.0)
            Probability of connection between any src-target pair.
            Use dict to create probability->cell mapping. If float, applies to
            all target cell types
        event_seed : int
            Optional initial seed for random number generator (default: 2).
            Used to generate event times for drive cells.
            Not fixed across trials (see Notes)
        conn_seed : int
            Optional initial seed for random number generator (default: 3).
            Used to randomly remove connections when probability < 1.0.
            Fixed across trials (see Notes)

        Notes
        -----
        Random seeding behavior across trials is different for event_seed
        and conn_seed (n_trials > 1 in simulate_dipole(..., n_trials):

        - event_seed
            Across trials, the random seed is incremented such that
            the exact spike times are different
        - conn_seed
            The random seed does not change across trials. This means for
            probability < 1.0, the random subset of gids targeted is the same.
        """
        if not self._legacy_mode:
            _check_drive_parameter_values("evoked", sigma=sigma, numspikes=numspikes)
        drive = _NetworkDrive()
        drive["type"] = "evoked"
        drive["location"] = location
        if name == "extgauss":
            drive["type"] = "gaussian"  # XXX needed to pass legacy tests!
        drive["n_drive_cells"] = n_drive_cells
        drive["event_seed"] = event_seed
        drive["conn_seed"] = conn_seed
        drive["dynamics"] = dict(mu=mu, sigma=sigma, numspikes=numspikes)
        drive["events"] = list()
        # Need to save this information
        drive["weights_ampa"] = weights_ampa
        drive["weights_nmda"] = weights_nmda
        drive["synaptic_delays"] = synaptic_delays
        drive["probability"] = probability

        self._attach_drive(
            name,
            drive,
            weights_ampa,
            weights_nmda,
            location,
            space_constant,
            synaptic_delays,
            n_drive_cells,
            cell_specific,
            probability,
        )

    def add_poisson_drive(
        self,
        name,
        *,
        tstart=0,
        tstop=None,
        rate_constant,
        location,
        n_drive_cells="n_cells",
        cell_specific=True,
        weights_ampa=None,
        weights_nmda=None,
        space_constant=100.0,
        synaptic_delays=0.1,
        probability=1.0,
        event_seed=2,
        conn_seed=3,
    ):
        """Add a Poisson-distributed external drive to the network

        Parameters
        ----------
        name : str
            Unique name for the drive
        tstart : float
            Start time of Poisson-distributed spike train (default: 0)
        tstop : float
            End time of the spike train (defaults to None: tstop is set to the
            end of the simulation)
        rate_constant : float or dict of floats
            Rate constant (lambda > 0) of the renewal-process generating the
            samples. If a float is provided, the same rate constant is applied
            to each target cell type. Cell type-specific values may be
            provided as a dictionary, in which a key must be present for each
            cell type with non-zero AMPA or NMDA weights.
        location : str
            Target location of synapses. Must be an element of
            `Cell.sect_loc` such as 'proximal' or 'distal', which defines a
            group of sections, or an existing section such as 'soma' or
            'apical_tuft' (defined in `Cell.sections` for all targeted cells).
            The parameter `legacy_mode` of the `Network` must be set to `False`
            to target specific sections.
        n_drive_cells : int | 'n_cells'
            The number of drive cells that each contribute an independently
            sampled synaptic spike to the network according to a Poisson
            process. If n_drive_cells='n_cells' (default) and
            cell_specific=True, a drive cell gets assigned to each available
            simulated cell in the network with 1-to-1 connectivity. Otherwise,
            drive cells are assigned with all-to-all connectivity. If you wish
            to synchronize the timing of Poisson drive across the network in a
            given trial, set n_drive_cells=1 and cell_specific=False.
        cell_specific : bool
            Whether each artificial drive cell has 1-to-1 (True, default) or
            all-to-all (False) connection parameters. Note that 1-to-1
            connectivity requires that n_drive_cells='n_cells', where 'n_cells'
            denotes the number of all available cells that this drive can
            target in the network.
        weights_ampa : dict or None
            Synaptic weights (in uS) of AMPA receptors on each targeted cell
            type (dict keys). Cell types omitted from the dict are set to zero.
        weights_nmda : dict or None
            Synaptic weights (in uS) of NMDA receptors on each targeted cell
            type (dict keys). Cell types omitted from the dict are set to zero.
        synaptic_delays : dict or float
            Synaptic delay (in ms) at the column origin, dispersed laterally as
            a function of the space_constant. If float, applies to all target
            cell types. Use dict to create delay->cell mapping.
        space_constant : float
            Describes lateral dispersion (from the column origin) of synaptic
            weights and delays within the simulated column. The constant is
            measured in the units of ``inplane_distance`` of
            :class:`~hnn_core.Network`. For example, for ``space_constant=3``,
            the weights and delays are modulated by the factor
            ``exp(-(x / (3 * inplane_distance)) ** 2)``, where ``x`` is the
            physical distance (in um) between the connected cells in the xy
            plane.
        probability : dict or float (default: 1.0)
            Probability of connection between any src-target pair.
            Use dict to create probability->cell mapping. If float, applies to
            all target cell types.
        event_seed : int
            Optional initial seed for random number generator (default: 2).
            Used to generate event times for drive cells.
        conn_seed : int
            Optional initial seed for random number generator (default: 3).
            Used to randomly remove connections when probability < 1.0.
        """

        _check_drive_parameter_values("Poisson", tstart=tstart, tstop=tstop)
        target_populations, _, _, _ = _get_target_properties(
            weights_ampa,
            weights_nmda,
            synaptic_delays,
            location,
            self.cell_types,
            probability=probability,
        )

        _check_poisson_rates(rate_constant, target_populations, self.cell_types.keys())
        if isinstance(rate_constant, dict):
            if not cell_specific:
                raise ValueError(
                    f"Drives specific to cell types are only "
                    f"possible with cell_specific=True and "
                    f"n_drive_cells='n_cells'. Got cell_specific"
                    f" cell_specific={cell_specific} and "
                    f"n_drive_cells={n_drive_cells}."
                )
        elif isinstance(rate_constant, (float, int)):
            if cell_specific:
                rate_constant = {
                    cell_type: rate_constant for cell_type in target_populations
                }

        drive = _NetworkDrive()
        drive["type"] = "poisson"
        drive["location"] = location
        drive["n_drive_cells"] = n_drive_cells
        drive["event_seed"] = event_seed
        drive["conn_seed"] = conn_seed
        drive["dynamics"] = dict(
            tstart=tstart, tstop=tstop, rate_constant=rate_constant
        )
        drive["events"] = list()
        # Need to save this information
        drive["weights_ampa"] = weights_ampa
        drive["weights_nmda"] = weights_nmda
        drive["synaptic_delays"] = synaptic_delays
        drive["probability"] = probability

        self._attach_drive(
            name,
            drive,
            weights_ampa,
            weights_nmda,
            location,
            space_constant,
            synaptic_delays,
            n_drive_cells,
            cell_specific,
            probability,
        )

    def add_bursty_drive(
        self,
        name,
        *,
        tstart=0,
        tstart_std=0,
        tstop=None,
        location,
        burst_rate,
        burst_std=0,
        numspikes=2,
        spike_isi=10,
        n_drive_cells=1,
        cell_specific=False,
        weights_ampa=None,
        weights_nmda=None,
        synaptic_delays=0.1,
        space_constant=100.0,
        probability=1.0,
        event_seed=2,
        conn_seed=3,
    ):
        """Add a bursty (rhythmic) external drive to all cells of the network

        Parameters
        ----------
        name : str
            Unique name for the drive
        tstart : float
            Start time of the burst trains (default: 0)
        tstart_std : float
            If greater than 0, randomize start time with standard deviation
            tstart_std (unit: ms). Effectively jitters start time across
            multiple trials.
        tstop : float
            End time of burst trains (defaults to None: tstop is set to the
            end of the simulation)
        location : str
            Target location of synapses. Must be an element of
            `Cell.sect_loc` such as 'proximal' or 'distal', which defines a
            group of sections, or an existing section such as 'soma' or
            'apical_tuft' (defined in `Cell.sections` for all targeted cells).
            The parameter `legacy_mode` of the `Network` must be set to `False`
            to target specific sections.
        burst_rate : float
            The mean rate at which cyclic bursts occur (unit: Hz)
        burst_std : float
            The standard deviation of the burst occurrence on each cycle
            (unit: ms). Default: 0 ms
        numspikes : int
            The number of spikes in a burst. This is the spikes/burst parameter
            in the GUI. Default: 2 (doublet)
        spike_isi : float
            Time between spike events within a cycle (ISI). Default: 10 ms
        n_drive_cells : int | 'n_cells'
            The number of drive cells that contribute an independently sampled
            burst at each cycle. If n_drive_cells='n_cells' and
            cell_specific=True, a drive cell gets assigned to
            each available simulated cell in the network with 1-to-1
            connectivity. Otherwise (default: 1), drive cells are assigned with
            all-to-all connectivity and provide synchronous input to cells in
            the network.
        cell_specific : bool
            Whether each artificial drive cell has 1-to-1 (True) or all-to-all
            (False, default) connection parameters. Note that 1-to-1
            connectivity requires that n_drive_cells='n_cells', where 'n_cells'
            denotes the number of all available cells that this drive can
            target in the network.
        weights_ampa : dict or None
            Synaptic weights (in uS) of AMPA receptors on each targeted cell
            type (dict keys). Cell types omitted from the dict are set to zero.
        weights_nmda : dict or None
            Synaptic weights (in uS) of NMDA receptors on each targeted cell
            type (dict keys). Cell types omitted from the dict are set to zero.
        synaptic_delays : dict or float
            Synaptic delay (in ms) at the column origin, dispersed laterally as
            a function of the space_constant. If float, applies to all target
            cell types. Use dict to create delay->cell mapping.
        space_constant : float
            Describes lateral dispersion (from the column origin) of synaptic
            weights and delays within the simulated column. The constant is
            measured in the units of ``inplane_distance`` of
            :class:`~hnn_core.Network`. For example, for ``space_constant=3``,
            the weights and delays are modulated by the factor
            ``exp(-(x / (3 * inplane_distance)) ** 2)``, where ``x`` is the
            physical distance (in um) between the connected cells in the xy
            plane.
        probability : dict or float (default: 1.0)
            Probability of connection between any src-target pair.
            Use dict to create probability->cell mapping. If float, applies to
            all target cell types.
        event_seed : int
            Optional initial seed for random number generator (default: 2).
            Used to generate event times for drive cells.
        conn_seed : int
            Optional initial seed for random number generator (default: 3).
            Used to randomly remove connections when probability < 1.0.
        """
        if not self._legacy_mode:
            _check_drive_parameter_values(
                "bursty",
                tstart=tstart,
                tstop=tstop,
                sigma=tstart_std,
                location=location,
            )
            _check_drive_parameter_values(
                "bursty",
                sigma=burst_std,
                numspikes=numspikes,
                spike_isi=spike_isi,
                burst_rate=burst_rate,
            )

        drive = _NetworkDrive()
        drive["type"] = "bursty"
        drive["location"] = location
        drive["n_drive_cells"] = n_drive_cells
        drive["event_seed"] = event_seed
        drive["conn_seed"] = conn_seed
        drive["dynamics"] = dict(
            tstart=tstart,
            tstart_std=tstart_std,
            tstop=tstop,
            burst_rate=burst_rate,
            burst_std=burst_std,
            numspikes=numspikes,
            spike_isi=spike_isi,
        )
        drive["events"] = list()
        # Need to save this information
        drive["weights_ampa"] = weights_ampa
        drive["weights_nmda"] = weights_nmda
        drive["synaptic_delays"] = synaptic_delays
        drive["probability"] = probability

        self._attach_drive(
            name,
            drive,
            weights_ampa,
            weights_nmda,
            location,
            space_constant,
            synaptic_delays,
            n_drive_cells,
            cell_specific,
            probability,
        )

    def add_spike_train_drive(
        self,
        name,
        *,
        spike_data,
        location,
        weights_ampa=None,
        weights_nmda=None,
        synaptic_delays=0.1,
        space_constant=3.0,
        probability=1.0,
        conn_seed=3,
    ):
        """Add an external drive from explicitly defined spike trains.

        This method enables the target network to receive spike trains from a source
        network (e.g., another HNN simulation) or external data, driving activity in the
        target network's cells.

        Parameters
        ----------
        name : str
            Unique name for the drive (e.g., 'drive_from_NetA').
        spike_data : dict or list of tuple
            Spike train data from the **source network** (or external source) in one of
            three formats:

            - *Format 1 (dictionary)*: Keys are unique identifiers (str) for source
            cells and values are lists of spike times in milliseconds. The keys
            can be any string that helps identify the source.
            Example:
            ```
            {"NetA_L2_pyramidal_GID0": [10.2, 25.3], "NetA_L5_pyramidal_GID1": [15.1, 30.4]}
            ```

            - *Format 2 (tuples)*: A list of (time, gid) tuples, where each tuple
            contains a spike time (float, in ms) and a GID (int). The GIDs can be
            any integers that uniquely identify different source cells.
            Example:
            ```
            [(10.2, 0), (25.3, 1), (15.1, 0), (30.4, 1)]
            ```

            - *Format 3*: String path (or glob pattern) to spike files that can be loaded
            with :func:`~hnn_core.read_spikes`. Example: "path/to/spk_*.txt"

            Note: The GIDs in both formats refer to the source cells in the originating
            network (or external data). These are arbitrary identifiers that will be
            remapped internally to sequential drive cell IDs (0 to n-1) in the target
            network. Different GIDs should be used for different source cells.
        location : str
            Target location of synapses in the target network. Must be 'proximal', 'distal', or
            'soma', or a specific section name (when legacy_mode=False).
        weights_ampa : dict or None
            Synaptic weights (in uS) of AMPA receptors for each targeted cell type (dict keys).
            Cell types omitted are set to zero.
        weights_nmda : dict or None
            Synaptic weights (in uS) of NMDA receptors for each targeted cell type (dict keys).
            Cell types omitted are set to zero.
        synaptic_delays : dict or float
            Synaptic delay (in ms) at the column origin, dispersed laterally as
            a function of the space_constant. If float, applies to all target
            cell types. Use dict to create delay->cell mapping.
        space_constant : float
            Lateral dispersion constant (in units of inplane_distance) for synaptic weights and
            delays within the target network. Default: 3.0
        probability : float or dict
            Connection probability between source and target cells. Default: 1.0 (all-to-all).
        conn_seed : int
            Optional seed for random number generator for connectivity (default: None).
        cell_specific : bool
            If True, enables cell-specific connectivity (e.g., for 1-to-1 mapping). Default: False.
        n_drive_cells : str or int
            Number of drive cells. Use 'n_cells' for 1-to-1 mapping with target cell types,
            or an integer for a fixed number. Default: None (inferred from spike_data).
        """
        if not self._legacy_mode:
            warnings.warn(
                "Spike train drives can only target sections defined in "
                "`Cell.sect_loc` when `legacy_mode=False`.",
                UserWarning,
            )

        # Create the drive object
        drive = _NetworkDrive()
        drive["type"] = "spike_train"
        drive["location"] = location
        drive["events"] = list()  # Will be populated during instantiation

        # Process spike_data into a standardized format
        standardized_data, n_drive_cells, source_to_gid_map = (
            self._standardize_spike_data(spike_data)
        )

        # Set drive properties
        drive["dynamics"] = standardized_data
        drive["n_drive_cells"] = n_drive_cells
        if source_to_gid_map is not None:
            drive["source_to_gid_map"] = source_to_gid_map
        drive["conn_seed"] = conn_seed
        drive["event_seed"] = (
            0  # Not used for spike train, but included for consistency
        )

        # Save connection parameters
        drive["weights_ampa"] = weights_ampa
        drive["weights_nmda"] = weights_nmda
        drive["synaptic_delays"] = synaptic_delays
        drive["probability"] = probability

        # Attach the drive to network cells
        self._attach_drive(
            name,
            drive,
            weights_ampa=weights_ampa,
            weights_nmda=weights_nmda,
            location=location,
            space_constant=space_constant,
            synaptic_delays=synaptic_delays,
            n_drive_cells=drive["n_drive_cells"],
            cell_specific=False,
            probability=probability,
        )

    def _attach_drive(
        self,
        name,
        drive,
        weights_ampa,
        weights_nmda,
        location,
        space_constant,
        synaptic_delays,
        n_drive_cells,
        cell_specific,
        probability,
    ):
        """Attach a drive to network based on connectivity information

        Parameters
        ----------
        name : str
            Name of drive (must be unique)
        drive : instance of _NetworkDrive
            Collection of parameters defining the dynamics of the drive
        weights_ampa : dict or None
            Synaptic weights (in uS) of AMPA receptors on each targeted cell
            type (dict keys). Cell types omitted from the dict are set to zero.
        weights_nmda : dict or None
            Synaptic weights (in uS) of NMDA receptors on each targeted cell
            type (dict keys). Cell types omitted from the dict are set to zero.
        location : str
            Target location of synapses. Must be an element of
            `Cell.sect_loc` such as 'proximal' or 'distal', which defines a
            group of sections, or an existing section such as 'soma' or
            'apical_tuft' (defined in `Cell.sections` for all targeted cells).
            The parameter `legacy_mode` of the `Network` must be set to `False`
            to target specific sections.
        space_constant : float
            Describes lateral dispersion (from the column origin) of synaptic
            weights and delays within the simulated column. The constant is
            measured in the units of ``inplane_distance`` of
            :class:`~hnn_core.Network`. For example, for ``space_constant=3``,
            the weights and delays are modulated by the factor
            ``exp(-(x / (3 * inplane_distance)) ** 2)``, where ``x`` is the
            physical distance (in um) between the connected cells in the xy
            plane.
        synaptic_delays : dict or float
            Synaptic delay (in ms) at the column origin, dispersed laterally as
            a function of the space_constant
        n_drive_cells : int | 'n_cells'
            The number of drive cells (i.e., ArtificialCell objects) that
            contribute to this drive. If n_drive_cells='n_cells' and
            cell_specific=True, an artificial drive cell gets assigned to each
            available cell in the network with 1-to-1 connectivity (completely
            unsynchronous). Otherwise, drive cells get assigned with all-to-all
            connectivity. If you wish to synchronize the timing of this evoked
            drive across the network in a given trial with one spike, set
            n_drive_cells=1 and cell_specific=False.
        cell_specific : bool
            Whether each artificial drive cell has 1-to-1 (True) or all-to-all
            (False) connection parameters. Note that 1-to-1
            connectivity requires that n_drive_cells='n_cells', where 'n_cells'
            denotes the number of all available cells that this drive can
            target in the network.
        probability : dict or float (default: 1.0)
            Probability of connection between any src-target pair.
            Use dict to create probability->cell mapping. If float, applies to
            all target cell types

        Attached drive is stored in self.external_drives[name]
        self.pos_dict is updated, and self._update_gid_ranges() called
        """
        if name in self.external_drives:
            raise ValueError(f"Drive {name} already defined")

        _validate_type(probability, (float, dict), "probability", "float or dict")
        # allow passing weights as None, convert to dict here
        (target_populations, weights_by_type, delays_by_type, probability_by_type) = (
            _get_target_properties(
                weights_ampa,
                weights_nmda,
                synaptic_delays,
                location,
                self.cell_types,
                probability=probability,
            )
        )

        # weights passed must correspond to cells in the network
        if not target_populations.issubset(set(self.cell_types.keys())):
            raise ValueError(
                "Allowed drive target cell types are: ", f"{self.cell_types.keys()}"
            )

        # enforce the same order as in self.cell_types - necessary for
        # consistent source gid assignment
        target_populations = [
            cell_type
            for cell_type in self.cell_types.keys()
            if cell_type in target_populations
        ]

        # Ensure location exists for all target cells
        cell_sections = [
            set(self.cell_types[cell_type]["cell_object"].sections.keys())
            for cell_type in target_populations
        ]
        sect_locs = [
            set(self.cell_types[cell_type]["cell_object"].sect_loc.keys())
            for cell_type in target_populations
        ]

        valid_cell_sections = set.intersection(*cell_sections)
        valid_sect_locs = set.intersection(*sect_locs)
        valid_loc = list(valid_cell_sections) + list(valid_sect_locs)

        _check_option(
            "location",
            location,
            valid_loc,
            extra=(
                f" (the location '{location}' is not defined "
                "for one of the targeted cells)"
            ),
        )

        if self._legacy_mode:
            # allows tests must match HNN GUI output by preserving original
            # gid assignment convention
            target_populations = list(self.cell_types.keys())
            for target_type in target_populations:
                if target_type not in weights_by_type:
                    weights_by_type.update({target_type: {"ampa": 0.0}})
                if target_type not in delays_by_type:
                    delays_by_type.update({target_type: 0.1})
                if target_type not in probability_by_type:
                    probability_by_type.update({target_type: 1.0})
        elif len(target_populations) == 0:
            raise ValueError(
                "No target populations have been specified for this drive."
            )

        if cell_specific and n_drive_cells != "n_cells":
            raise ValueError(
                f"If cell_specific is True, n_drive_cells must"
                f" equal 'n_cells'. Got {n_drive_cells}."
            )
        elif not cell_specific:
            if not isinstance(n_drive_cells, int):
                raise ValueError(
                    f"If cell_specific is False, n_drive_cells "
                    f"must be of type int. Got "
                    f"{type(n_drive_cells)}."
                )
            if not n_drive_cells > 0:
                raise ValueError(
                    "Number of drive cells must be greater than "
                    f"0. Got {n_drive_cells}."
                )

        drive["name"] = name  # for easier for-looping later
        drive["target_types"] = target_populations  # for _connect_celltypes
        drive["cell_specific"] = cell_specific

        if n_drive_cells == "n_cells":
            n_drive_cells = 0
            for cell_type in target_populations:
                n_drive_cells += len(self.gid_ranges[cell_type])

        drive["n_drive_cells"] = n_drive_cells
        self.external_drives[name] = drive

        pos = [self.pos_dict["origin"]] * n_drive_cells
        self._add_cell_type(name, pos)

        # Set the starting index for cell-specific source gids
        # This will be updated depending on the number of target cells
        # of each cell type
        src_idx = 0

        # seed_increment increased by 1 for each target cell type,
        # added to conn_seed to ensure statistical independence of random
        # connections when probability < 1.0
        for seed_increment, target_cell_type in enumerate(target_populations):
            target_gids = list(self.gid_ranges[target_cell_type])
            delays = delays_by_type[target_cell_type]
            probability = probability_by_type[target_cell_type]
            if cell_specific:
                target_gids_nested = [[target_gid] for target_gid in target_gids]
                src_idx_end = src_idx + len(target_gids)
                src_gids = list(self.gid_ranges[name])[src_idx:src_idx_end]
                src_idx = src_idx_end
                for receptor_idx, receptor in enumerate(
                    weights_by_type[target_cell_type]
                ):
                    weights = weights_by_type[target_cell_type][receptor]
                    self.add_connection(
                        src_gids=src_gids,
                        target_gids=target_gids_nested,
                        loc=location,
                        receptor=receptor,
                        weight=weights,
                        delay=delays,
                        lamtha=space_constant,
                        probability=probability,
                        conn_seed=drive["conn_seed"] + seed_increment,
                    )
                    # local fix: self.connectivity is never appended to when
                    # use_dataframe=True , so indexing into
                    # it here would always raise IndexError in that mode
                    if (
                        receptor_idx > 0
                        and isinstance(self.use_dataframe, bool)
                        and not self.use_dataframe
                    ):
                        self.connectivity[-1]["src_gids"] = self.connectivity[-2][
                            "src_gids"
                        ]

            else:
                for receptor_idx, receptor in enumerate(
                    weights_by_type[target_cell_type]
                ):
                    weights = weights_by_type[target_cell_type][receptor]
                    self.add_connection(
                        src_gids=name,
                        target_gids=target_gids,
                        loc=location,
                        receptor=receptor,
                        weight=weights,
                        delay=delays,
                        lamtha=space_constant,
                        probability=probability,
                        conn_seed=drive["conn_seed"] + seed_increment,
                    )

                    # local fix: same as above , self.connectivity stays empty
                    # when use_dataframe=True, so guard the list indexing
                    if (
                        receptor_idx > 0
                        and isinstance(self.use_dataframe, bool)
                        and not self.use_dataframe
                    ):
                        self.connectivity[-1]["src_gids"] = self.connectivity[-2][
                            "src_gids"
                        ]

    def _reset_drives(self):
        # reset every time called again, e.g., from dipole.py or in self.copy()
        for drive_name in self.external_drives.keys():
            self.external_drives[drive_name]["events"] = list()

    def _reset_rec_arrays(self):
        # clear the data in rec_arrays
        for arr in self.rec_arrays.values():
            arr._reset()

    def _instantiate_drives(self, tstop, n_trials=1):
        """Creates event time vectors for all drives across trials

        Parameters
        ----------
        tstop : float
            The simulation stop time (ms)
        n_trials : int
            Number of trials to create events for (default: 1)

        NB this must be a separate method because dipole.py:simulate_dipole
        accepts an n_trials-argument, which overrides the N_trials-parameter
        used at initialisation time. The good news is that only the event_times
        need to be recalculated, all the GIDs etc remain the same.
        """
        self._reset_drives()
        # each trial needs unique event time vectors
        for trial_idx in range(n_trials):
            for drive in self.external_drives.values():
                event_times = list()  # new list for each trial and drive

                for drive_cell_gid in self.gid_ranges[drive["name"]]:
                    drive_cell_gid_offset = (
                        drive_cell_gid - self.gid_ranges[drive["name"]][0]
                    )
                    trial_seed_offset = self._n_gids
                    if drive["cell_specific"]:
                        if self.use_dataframe:
                            number = 0
                            target_types = set()
                            for target_cell_type in drive["target_types"]:
                                n_targets = len(self.gid_ranges[target_cell_type])
                                if number <= drive_cell_gid_offset < number + n_targets:
                                    target_types = {target_cell_type}
                                    break
                                number += n_targets
                        else:
                            conn_idxs = pick_connection(self, src_gids=drive_cell_gid)
                            target_types = set(
                                [
                                    self.connectivity[conn_idx]["target_type"]
                                    for conn_idx in conn_idxs
                                ]
                            )
                        # loop over drives (one for each target cell
                        # population) and create event times
                        for target_type in target_types:
                            event_times.append(
                                _drive_cell_event_times(
                                    drive["type"],
                                    drive["dynamics"],
                                    target_type=target_type,
                                    trial_idx=trial_idx,
                                    drive_cell_gid=drive_cell_gid_offset,
                                    event_seed=drive["event_seed"],
                                    tstop=tstop,
                                    trial_seed_offset=trial_seed_offset,
                                )
                            )
                    else:
                        src_event_times = _drive_cell_event_times(
                            drive["type"],
                            drive["dynamics"],
                            tstop=tstop,
                            target_type="any",
                            trial_idx=trial_idx,
                            drive_cell_gid=drive_cell_gid_offset,
                            event_seed=drive["event_seed"],
                            trial_seed_offset=trial_seed_offset,
                        )
                        event_times.append(src_event_times)
                # 'events': nested list (n_trials x n_drive_cells x n_events)
                self.external_drives[drive["name"]]["events"].append(event_times)

    def _validate_tonic_bias_args(
        self,
        amplitude,
        bias_name,
        gid,
        section,
        t0,
        tstop,
        cell_type,
    ):
        """Validate the arguments for ``Network.add_tonic_bias``.

        This has the same function signature as ``Network.add_tonic_bias``, except that
        all arguments are required (therefore inheriting from any defaults).
        """

        def _check_cell_types_validity(input_cell_types):
            """Helper function to validate cell types against the network, section, and bias_name.

            Note: this is not used for validating individual GIDs, but instead only the
            cell types themselves (and non-GID entities that depend on the cell type).
            """
            for input_type in input_cell_types:
                # Validate that the cell type is known to the network
                if input_type not in self.cell_types:
                    raise ValueError(
                        f"Provided cell type must be one of "
                        f"{list(self.cell_types.keys())}. "
                        f"Got '{input_type}'."
                    )
                # Validate that the bias name is not already defined for this cell type
                if bias_name in self.external_biases.keys():
                    if input_type in self.external_biases[bias_name]:
                        raise ValueError(
                            f"Bias named {bias_name} already defined for {input_type}"
                        )
                # Validate that the input section is valid for this cell type
                valid_sections = list(
                    self.cell_types[input_type]["cell_object"].sections.keys()
                )
                if section not in valid_sections:
                    raise ValueError(
                        f"For cell type '{input_type}', section '{section}' does not "
                        f"exist. Section must be one of {valid_sections}."
                    )

        def _check_gids_matching(gids_to_check, amplitude, input_cell_type=None):
            """Helper function to validate that provided GIDs match provided celltypes."""
            for _gid in gids_to_check:
                _gid_type = self.gid_to_type(_gid)
                if _gid_type is None:
                    # Note: this checks BOTH for if _gid simply out of bounds OR its
                    # cell_type is invalid
                    raise ValueError(
                        f"Invalid gid '{_gid}', not found in Network.gid_ranges: "
                        f"'{self.gid_ranges}'."
                    )
                elif (
                    isinstance(amplitude, dict)
                    and _gid_type not in amplitude.keys()
                    and input_cell_type is None
                ):
                    raise ValueError(
                        f"GID '{_gid}' is of cell type '{_gid_type}', but this cell "
                        "type is not present in the 'amplitude' dictionary."
                    )
                elif input_cell_type is not None and _gid_type != input_cell_type:
                    raise ValueError(
                        f"GID '{_gid}' belongs to cell type '{_gid_type}' instead of "
                        "the argument-provided cell type for this gid: "
                        f"'{input_cell_type}'."
                    )

        # Validate the argument logic, across ALL "amplitude-cell_type-gid" variants
        # ------------------------------------------------------------------------------
        _validate_type(amplitude, (int, float, dict), "amplitude")
        if cell_type is not None:
            # Deprecated functionality: single "cell_type" and single "amplitude".
            #
            # Argument variant:
            # - cell_type : anything
            # - amplitude: int | float
            # - gid: NOT SUPPORTED! Supporting both gid and the deprecated cell_type
            #   will increase the complexity of the validation we need to do even
            #   further!
            warnings.warn(
                "cell_type argument will be deprecated and removed in future releases. "
                "Instead, see the documentation for arguments 'amplitude' and 'gid' "
                "as a replacement.",
                FutureWarning,
                stacklevel=1,
            )
            if gid is not None:
                raise ValueError(
                    "When using the deprecated 'cell_type' argument, the 'gid' "
                    "argument is not supported. Please use the 'amplitude' and 'gid' "
                    "arguments instead."
                )
            _validate_type(amplitude, (float, int), "amplitude")
            _check_cell_types_validity([cell_type])

        else:
            # Argument variants: For everything in this else block, 'cell_type' is not
            # supported, and 'amplitude' can be a dict, int, or float. This else block
            # will go through all type variants of 'gid', including int, list, and dict,
            # and if 'gid' is a dict, whether the values are of type int, list, or str.
            if gid is None and isinstance(amplitude, (int, float)):
                raise ValueError(
                    "When `amplitude` is an int or float, `gid` must be specified so "
                    "the cell type(s) of the targeted cells can be inferred. "
                    "To apply a bias to all cells of a type, pass `amplitude` "
                    "as a dictionary similar to `{<cell_type>: <amplitude>}` instead."
                )

            if gid is not None:
                _validate_type(gid, (int, list, dict), "gid")

            if isinstance(amplitude, dict):
                _check_cell_types_validity(list(amplitude.keys()))

            if isinstance(gid, int):
                # Checks for when gid is an int
                # ----------------------------------------------------------------------
                _check_cell_types_validity([self.gid_to_type(gid)])
                _check_gids_matching([gid], amplitude)
                if isinstance(amplitude, dict):
                    if len(amplitude.keys()) > 1:
                        raise ValueError(
                            "When `amplitude` is a dictionary and `gid` is an int, "
                            "the dictionary must contain only one key-value pair. "
                            f"Got {len(amplitude.keys())} keys."
                        )

            elif isinstance(gid, list):
                # Checks for when gid is a list
                # ----------------------------------------------------------------------
                _check_cell_types_validity(
                    list(set([self.gid_to_type(_gid) for _gid in gid]))
                )
                _check_gids_matching(gid, amplitude)

                if len(gid) == 0:
                    raise ValueError(
                        "The provided 'gid' argument is empty, therefore no "
                        "biases can be defined."
                    )
                elif isinstance(amplitude, dict):
                    gid_detected_cell_types = set(
                        [self.gid_to_type(_gid) for _gid in gid]
                    )
                    amplitude_cell_types = set(amplitude.keys())
                    if amplitude_cell_types > gid_detected_cell_types:
                        raise ValueError(
                            "The 'amplitude' dictionary contains cell types that are "
                            "not present in the provided 'gid' argument. "
                            f"Amplitude cell types: {amplitude_cell_types}, "
                            f"GID cell types: {gid_detected_cell_types}."
                            "If you want to add a tonic bias to all cells of one type, "
                            "define 'gid' as a dictionary like {'<cell_type>': 'all'}."
                        )

            elif isinstance(gid, dict):
                # Checks for when gid is a dict
                # ----------------------------------------------------------------------
                _check_cell_types_validity(gid.keys())
                if isinstance(amplitude, dict):
                    if set(amplitude.keys()) != set(gid.keys()):
                        raise ValueError(
                            "When `amplitude` is a dictionary and `gid` is a "
                            "dictionary, the keys of both dictionaries must match. "
                            f"Got amplitude keys {list(amplitude.keys())} and "
                            f"gid keys {list(gid.keys())}."
                        )

                for input_cell_type, gid_value in gid.items():
                    _validate_type(gid_value, (int, list, str), "gid.values()")

                    if isinstance(gid_value, int):
                        _check_gids_matching([gid_value], amplitude, input_cell_type)

                    elif isinstance(gid_value, list):
                        _check_gids_matching(gid_value, amplitude, input_cell_type)

                        if len(gid_value) == 0:
                            raise ValueError(
                                f"The provided 'gid' argument for cell type "
                                f"'{input_cell_type}' is empty, therefore no biases "
                                "can be defined. Please check your 'gid' argument."
                            )

                    elif isinstance(gid_value, str):
                        # Whether GIDs match their celltype does not need to be
                        # performed in this case.
                        if gid_value != "all":
                            raise ValueError(
                                "When specifying a cell type's gid value as a string, "
                                "the only valid option is 'all'. "
                            )

        # Validate the time arguments:
        # This is done AFTER all the above checks so that the `cell_type` argument
        # deprecation warning is always raised first.
        if tstop is not None:
            if tstop < 0.0:
                raise ValueError("End time of tonic input cannot be negative")
            elif (tstop - t0) < 0.0:
                raise ValueError("Duration of tonic input cannot be negative")

    def _resolve_bias_amplitudes_to_cell_types(self, amplitude, cell_type, gid):
        """Resolve the ``amplitude`` argument of a tonic bias into a per-cell-type map.

        This is performed after validation, so we can assume that all relationships
        between the arguments are valid. Note that all arguments are required
        parameters, since this function should inherit the defaults from
        ``Network.add_tonic_bias``.

        Parameters
        ----------
        amplitude : dict | int | float
            Required 'amplitude' argument value as passed into
            ``Network.add_tonic_bias``.
        cell_type : str
            The ``cell_type`` argument value as passed into ``Network.add_tonic_bias``.
        gid : int | list | dict
            The ``gid`` argument value as passed into ``Network.add_tonic_bias``.

        Returns
        -------
        resolved_amplitude : dict
            A dictionary where keys are cell types and values are the corresponding
            amplitude values.
        """
        # This argument will be deprecated in a future release
        if cell_type is not None:
            resolved_amplitude = {cell_type: float(amplitude)}
        elif isinstance(amplitude, (int, float)):
            _amplitude_value = float(amplitude)
            resolved_amplitude = dict()
            if isinstance(gid, int):
                _gid_type = self.gid_to_type(gid)
                resolved_amplitude[_gid_type] = _amplitude_value
            elif isinstance(gid, list):
                for _gid in gid:
                    _gid_type = self.gid_to_type(_gid)
                    resolved_amplitude[_gid_type] = _amplitude_value
            elif isinstance(gid, dict):
                for _gid_type in gid.keys():
                    resolved_amplitude[_gid_type] = _amplitude_value
        elif isinstance(amplitude, dict):
            # Wrap this to prevent changes by reference
            resolved_amplitude = dict(amplitude)

        return resolved_amplitude

    def _resolve_bias_gids_to_cell_types(self, resolved_amplitude, gid):
        """Resolve the ``gid`` argument of a tonic bias into a per-cell-type map.

        This routes every variant of the provided ``gid`` argument for
        :meth:``Network.add_tonic_bias`` into a dictionary mapping every biased cell
        type to a list of gids of that type. This is performed after validation, so we
        can assume that all relationships between the arguments are valid.

        Parameters
        ----------
        resolved_amplitude : dict
            Dictionary resulting from ``Network._resolve_bias_amplitudes_to_cell_types``
            where keys are all the cell types we are interested in and the values are
            their corresponding amplitude values.
        gid : int | list | dict
            The ``gid`` argument value as passed into ``Network.add_tonic_bias``.
            Inside this resolve function, this is a required parameter, since it
            should inherit the default from ``Network.add_tonic_bias``.

        Returns
        -------
        resolved_gid : dict
            A dictionary where keys are cell types and values are lists of gids
            belonging to that cell type.
        """
        # First, let's initialize our future resolved_gid dictionary. Since everything
        # has been validated, we can be sure that resolved_amplitude has all the cell
        # type keys we're interested in:
        cell_types = list(resolved_amplitude.keys())
        resolved_gid = {cell_type: [] for cell_type in cell_types}

        if gid is None:
            for celltype in cell_types:
                resolved_gid[celltype] = list(self.gid_ranges[celltype])

        elif isinstance(gid, int):
            # If there is only one gid, then there is only one cell type used
            resolved_gid[cell_types[0]] = [gid]

        elif isinstance(gid, list):
            if len(cell_types) == 1:
                resolved_gid[cell_types[0]].extend(gid)
            else:
                # Multiple biased cell types -- group each gid by the cell type it belongs
                # to so the right amplitude is applied to the right cells.
                for _gid in gid:
                    _gid_type = self.gid_to_type(_gid)
                    resolved_gid[_gid_type].append(_gid)

        elif isinstance(gid, dict):
            # Explicit {cell_type: gid(s)} mapping -- resolve each value to a list.
            # We've already validated everything, so we can just iterate over the keys.
            for _cell_type, _gids in gid.items():
                if isinstance(_gids, int):
                    resolved_gid[_cell_type] = [_gids]
                elif isinstance(_gids, list):
                    resolved_gid[_cell_type].extend(_gids)
                elif _gids == "all":
                    resolved_gid[_cell_type] = list(self.gid_ranges[_cell_type])

        return resolved_gid

    def _add_cell_type_bias(
        self,
        amplitude: float,
        cell_type: str,
        section: str,
        bias_name: str,
        t_0: float,
        t_stop,
        gid: list,
    ):
        """Add a tonic bias to a specific cell type in the network.

        Note: This ASSUMES that the arguments have already been validated.

        Parameters
        ----------
        amplitude : float
            The amplitude of the tonic input (in nA) applied to the specified
            ``cell_type``.
        cell_type : str
            The cell type to which the bias is applied.
        section : str
            The section of the cell where the bias is applied (e.g., 'soma',
            'apical_tuft').
        bias_name : str
            A name identifier for the bias configuration
        t_0 : float
            The start time of the tonic input in milliseconds.
        t_stop : float | None
            The end time of the tonic input in milliseconds. If None, the bias
            continues until the end of the simulation.
        gid : list
            The a list of gid(s) of ``cell_type`` to which the bias is applied.
        """
        cell_type_bias = {
            "amplitude": amplitude,
            "t0": t_0,
            "tstop": t_stop,
            "section": section,
            "gid": gid,
        }

        if bias_name not in self.external_biases:
            self.external_biases[bias_name] = dict()

        self.external_biases[bias_name][cell_type] = cell_type_bias

    def add_tonic_bias(
        self,
        amplitude,
        bias_name="tonic",
        gid=None,
        section="soma",
        t0=0,
        tstop=None,
        cell_type=None,
    ):
        """Adds a tonic bias input to provided cell types and/or cells

        Parameters
        ----------
        amplitude : dict | int | float
            Required parameter. All amplitudes should be given in units of nA.

            - If given as a dictionary, keys should be cell type names (as in
              ``Network.cell_types``) and values should be the amplitude of the tonic
              input for that cell type as a `float`. An example of a valid dictionary
              input is:

              ``{'L2_pyramidal': 1.0, 'L5_pyramidal': 2.0}``

            - If given as an `int` or `float`, you must also provide the ``gid``
              argument. In this case, the amplitude is applied to all cells indicated by
              the ``gid`` argument.

        bias_name : str, default="tonic"
            The name of the bias.
        gid : int | list | dict, optional
            Optionally specify gid(s) of cells to which the tonic bias should be
            applied. This must be specified if ``amplitude`` is an `int` or `float`. May
            be given as:

            - a single gid (`int`) or a list of gids (`list` of `int`).
              The tonic bias is connected to the provided gids, regardless of which cell
              type they belong to.

            - a dictionary mapping cell type to gid(s). If given as a dictionary, keys
              should be cell type names (as in ``Network.cell_types``). Values should be
              a single gid (`int`), a list of gids (`list` of `int`), or the string
              ``'all'``. Each gid must belong to the cell type it is mapped to or else
              an error will be raised. Examples of valid dictionary inputs are:

              ``{'L5_pyramidal': 35}``

              ``{'L2_pyramidal': 5, 'L5_pyramidal': 35}``

              ``{'L2_pyramidal': [5, 6], 'L5_pyramidal': 35, 'L5_basket': 'all'}``

        section : str, default="soma"
            Name of cell section the bias should be applied to.
            See ``Network.cell_types[cell_type].sections.keys()``
        t0 : float, default=0
            The start time of tonic input (in ms), defaulting to the beginning of
            simulation. This value will be applied to all the tonic biases created by
            this function call, regardless of if multiple cell types are specified using
            either ``amplitude`` or ``gid``.
        tstop : float, optional
            The end time of tonic input (in ms), defaulting to the end of the
            simulation. This value will be applied to all the tonic biases created by
            this function call, regardless of if multiple cell types are specified using
            either ``amplitude`` or ``gid``.
        cell_type : str, optional
            DEPRECATED. The name of the cell type to add a tonic input. Valid inputs are
            those listed in ``Network.cell_types``. When supplied, the ``amplitude``
            keyword must be provided as a `float`. This argument will be removed in
            future releases.

        Examples
        --------
        Apply the same amplitude to all cells of two cell types:

        >>> net.add_tonic_bias(amplitude={'L2_pyramidal': 1.0, 'L5_pyramidal': 2.0})

        Apply a single amplitude to a single cell, specified by providing that cell's
        GID to ``gid`` as an `int`:

        >>> net.add_tonic_bias(amplitude=1.0, gid=5)

        Apply a single amplitude to several cells, specified by ``gid`` as a `list` of
        `int`, regardless of the cell type(s) they belong to (this will NOT check
        whether the gids belong to the same cell type):

        >>> net.add_tonic_bias(amplitude=1.0, gid=[5, 6, 35])

        Apply a single amplitude to several cells, specified by ``gid`` as a dictionary
        of per-cell-type GIDs (this WILL check whether the gids belong to the cell type
        they are mapped to):

        >>> net.add_tonic_bias(
        ...     amplitude=1.0,
        ...     gid={'L2_pyramidal': [5, 6], 'L5_pyramidal': 35},
        ... )

        Apply per-cell-type amplitudes, restricting each to specific gids using a
        dictionary for ``gid``:

        >>> net.add_tonic_bias(
        ...     amplitude={'L2_pyramidal': 1.0, 'L5_pyramidal': 2.0},
        ...     gid={'L2_pyramidal': [5, 6], 'L5_pyramidal': 35},
        ... )

        Apply per-cell-type amplitudes, using the string ``'all'`` in the ``gid``
        dictionary to apply the bias to every cell of that type:

        >>> net.add_tonic_bias(
        ...     amplitude={'L2_pyramidal': 1.0, 'L5_pyramidal': 2.0},
        ...     gid={'L2_pyramidal': 'all', 'L5_pyramidal': 35},
        ... )
        """
        # There is a large amount of input validation, so this is separated into its own
        # function.
        self._validate_tonic_bias_args(
            amplitude=amplitude,
            bias_name=bias_name,
            gid=gid,
            section=section,
            t0=t0,
            tstop=tstop,
            cell_type=cell_type,
        )

        # Resolve the amplitudes, so that we can ensure we always have a dictionary
        # mapping cell type to amplitude, regardless of the input argument style:
        resolved_amplitude = self._resolve_bias_amplitudes_to_cell_types(
            amplitude,
            cell_type,
            gid,
        )

        # Resolve the `gid` argument into a per-cell-type mapping so that gids are
        # organized under the corresponding cell type. This converts all input argument
        # styles to the dictionary format used internally:
        resolved_gid = self._resolve_bias_gids_to_cell_types(
            resolved_amplitude,
            gid,
        )

        # Finally, actually add the validated biases
        for _cell_type, _amplitude in resolved_amplitude.items():
            self._add_cell_type_bias(
                amplitude=_amplitude,
                cell_type=_cell_type,
                section=section,
                bias_name=bias_name,
                t_0=t0,
                t_stop=tstop,
                gid=resolved_gid[_cell_type],
            )

    def _add_cell_type(self, cell_name, pos, cell_template=None):
        """Add cell type by updating pos_dict and gid_ranges."""
        ll = self._n_gids
        self._n_gids += len(pos)
        self.gid_ranges[cell_name] = range(ll, self._n_gids)
        self.pos_dict[cell_name] = pos
        if cell_template is not None:
            self.cell_types.update({cell_name: cell_template})
            self._n_cells += len(pos)

    def _rename_cell_types(self, name_mapping: Dict[str, str]):
        """Renames cell types in the network.

        XXX: All HNN functionality is not supported, such as Dipole calculation

        Parameters
        ----------
        name_mapping: dict[str, str]
            Dictionary of what cell type names to change, and what to change
            them to. Keys are existing cell type name strings, and values are
            what string to change each key to. Note that both elements must be
            strings.
        """
        _validate_type(name_mapping, dict, "name_mapping")

        # Store original cell object names to preserve them
        original_cell_names = {}
        for original_name in name_mapping.keys():
            if (
                isinstance(self.cell_types.get(original_name), dict)
                and "cell_object" in self.cell_types[original_name]
            ):
                original_cell_names[original_name] = self.cell_types[original_name][
                    "cell_object"
                ].name

        for original_name, new_name in name_mapping.items():
            if original_name not in self.cell_types.keys():
                raise ValueError(f"'{original_name}' is not in cell_types!")
            elif new_name in self.cell_types.keys():
                raise ValueError(f"'{new_name}' is already in cell_types!")
            elif original_name in self.cell_types.keys():
                for attr_name in [
                    "cell_types",
                    "pos_dict",
                    "external_biases",
                    "external_drives",
                    "gid_ranges",
                ]:
                    attr = getattr(self, attr_name)
                    if isinstance(attr, dict):
                        updated_attr = _replace_dict_identifier(
                            attr, original_name, new_name
                        )
                        setattr(self, attr_name, updated_attr)

                # Update Network.connectivity
                for connection in self.connectivity:
                    if connection["src_type"] == original_name:
                        connection["src_type"] = new_name
                    if connection["target_type"] == original_name:
                        connection["target_type"] = new_name

                # local fix: connectivity_df carries its own src_type/
                # target_type columns that the loop above never touched, so
                # a renamed network's dataframe representation kept stale
                # names (and NetworkBuilder's dataframe path would then
                # KeyError on gid_ranges[stale_name] once it no longer
                # existed under that name).
                self.connectivity_df.loc[
                    self.connectivity_df["src_type"] == original_name, "src_type"
                ] = new_name
                self.connectivity_df.loc[
                    self.connectivity_df["target_type"] == original_name,
                    "target_type",
                ] = new_name

                # Restore original cell object name to preserve cell template identity
                if (
                    new_name in self.cell_types
                    and isinstance(self.cell_types[new_name], dict)
                    and "cell_object" in self.cell_types[new_name]
                    and original_name in original_cell_names
                ):
                    self.cell_types[new_name]["cell_object"].name = original_cell_names[
                        original_name
                    ]

    def gid_to_type(self, gid):
        """Reverse lookup of gid to type."""
        return _gid_to_type(gid, self.gid_ranges)

    def add_connection(
        self,
        src_gids,
        target_gids,
        loc,
        receptor,
        weight,
        delay,
        lamtha,
        threshold=None,
        gain=1.0,
        allow_autapses=True,
        probability=1.0,
        conn_seed=None,
    ):
        """Appends connections to connectivity list

        Parameters
        ----------
        src_gids : str | int | range | list of int
            Identifier for source cells. Passing str arguments ('evdist1',
            'L2_pyramidal', 'L2_basket', 'L5_pyramidal', 'L5_basket', etc.) is
            equivalent to passing a list of gids for the relevant cell type.
            source - target connections are made in an all-to-all pattern.
        target_gids : str | int | range | list of int
            Identifier for targets of source cells. Passing str arguments
            ('L2_pyramidal', 'L2_basket', 'L5_pyramidal', 'L5_basket') is
            equivalent to passing a list of gids for the relevant cell type.
            source - target connections are made in an all-to-all pattern.
        loc : str
            Target location of synapses. Must be an element of
            `Cell.sect_loc` such as 'proximal' or 'distal', which defines a
            group of sections, or an existing section such as 'soma' or
            'apical_tuft' (defined in `Cell.sections` for all targeted cells).
            The parameter `legacy_mode` of the `Network` must be set to `False`
            to target specific sections.
        receptor : str
            Synaptic receptor of connection. Must be one of:
            'ampa', 'nmda', 'gabaa', or 'gabab'.
        weight : float
            Synaptic weight on target cell.
        delay : float
            Synaptic delay in ms.
        lamtha : float
            Space constant.
        threshold : float, default=None
            Firing threshold of cells for connection. If None (the default), inherit the
            threshold from the Network object.
        gain : float, default=1.0
            Multiplicative factor for synaptic weight.
        allow_autapses : bool, default=True
            If True, allow connecting neuron to itself.
        probability : float, default=1.0
            Probability of connection between any src-target pair.
            Defaults to 1.0 producing an all-to-all pattern.
        conn_seed : int, default=None
            Optional initial seed for random number generator (default: None).
            Used to randomly remove connections when probability < 1.0.

        Notes
        -----
        Connections are stored in ``net.connectivity[idx]['gid_pairs']``, a
        dictionary indexed by src gids with the format:
        {src_gid: [target_gids, ...], ...} where each src_gid indexes a list of
        all its targets.
        """
        conn = _Connectivity()
        # Threshold's value is validated later below with the rest of nc_dict
        if threshold is None:
            threshold = self.threshold
        _validate_type(
            target_gids,
            (int, list, range, str),
            "target_gids",
            "int list, range or str",
        )
        _validate_type(allow_autapses, bool, "target_gids", "bool")
        valid_source_cells = list(self.gid_ranges.keys())

        # Convert src_gids to list
        src_gids = _check_gids(
            src_gids, self.gid_ranges, valid_source_cells, "src_gids"
        )

        # Convert target_gids to list of list, one element for each src_gid
        valid_target_cells = list(self.cell_types.keys())
        if isinstance(target_gids, int):
            target_gids = [[target_gids] for _ in range(len(src_gids))]
        elif isinstance(target_gids, str):
            _check_option("target_gids", target_gids, valid_target_cells)
            target_gids = [
                list(self.gid_ranges[_long_name(target_gids)])
                for _ in range(len(src_gids))
            ]
        elif isinstance(target_gids, range):
            target_gids = [list(target_gids) for _ in range(len(src_gids))]
        elif isinstance(target_gids, list) and all(
            isinstance(t_gid, int) for t_gid in target_gids
        ):
            target_gids = [target_gids for _ in range(len(src_gids))]

        # Validate each target list - src pairs.
        # set() used to avoid redundant checks.
        target_set = set()
        for target_src_pair in target_gids:
            _validate_type(target_src_pair, list, "target_gids[idx]", "list or range")
            for target_gid in target_src_pair:
                target_set.add(target_gid)
        target_type = self.gid_to_type(target_gids[0][0])
        for target_gid in target_set:
            _validate_type(target_gid, int, "target_gid", "int")
            # Ensure gids in range of Network.gid_ranges
            gid_type = self.gid_to_type(target_gid)
            if gid_type is None:
                raise AssertionError(f"target_gid {target_gid}not in net.gid_ranges")
            elif gid_type != target_type:
                raise AssertionError("All target_gids must be of the same type")
        conn["target_type"] = target_type
        conn["target_gids"] = target_set
        conn["num_targets"] = len(target_set)

        if len(target_gids) != len(src_gids):
            raise AssertionError("target_gids must have a list for each src.")

        # Format gid_pairs and add to conn dictionary
        gid_pairs = dict()
        for src_gid, target_src_pair in zip(src_gids, target_gids):
            if not allow_autapses:
                mask = np.isin(target_src_pair, src_gid, invert=True)
                target_src_pair = np.array(target_src_pair)[mask].tolist()
            gid_pairs[src_gid] = target_src_pair

        conn["src_type"] = self.gid_to_type(src_gids[0])
        conn["src_gids"] = set(src_gids)
        conn["num_srcs"] = len(src_gids)

        conn["gid_pairs"] = gid_pairs

        # Validate string inputs
        _validate_type(loc, str, "loc")
        _validate_type(receptor, str, "receptor")

        target_sect_loc = self.cell_types[target_type]["cell_object"].sect_loc
        target_sections = self.cell_types[target_type]["cell_object"].sections
        valid_loc = list(target_sect_loc.keys()) + list(target_sections.keys())

        _check_option(
            "loc",
            loc,
            valid_loc,
            extra=(f" (the loc '{loc}' is not defined for '{target_type}' cells)"),
        )
        conn["loc"] = loc

        # `loc` specifies a group of sections, all must contain the synapse
        # specified by `receptor`
        if loc in target_sect_loc:
            for sec_name in target_sect_loc[loc]:
                valid_receptor = target_sections[sec_name].syns
                _check_option(
                    "receptor",
                    receptor,
                    valid_receptor,
                    extra=f" (the '{receptor}' receptor is not "
                    f"defined for the '{sec_name}' of"
                    f"'{target_type}' cells)",
                )
        # `loc` specifies an individual section
        else:
            valid_receptor = target_sections[loc].syns
            _check_option(
                "receptor",
                receptor,
                valid_receptor,
                extra=f"(the '{receptor}' receptor is not "
                f"defined for the '{loc}' of"
                f"'{target_type}' cells)",
            )

        conn["receptor"] = receptor

        # Create and validate nc_dict
        conn["nc_dict"] = dict()
        arg_names = ["delay", "weight", "lamtha", "threshold", "gain"]
        nc_dict_keys = ["A_delay", "A_weight", "lamtha", "threshold", "gain"]
        nc_conn_items = [delay, weight, lamtha, threshold, gain]
        for key, arg_name, item in zip(nc_dict_keys, arg_names, nc_conn_items):
            _validate_type(item, (int, float), arg_name, "int or float")
            if arg_name == "gain":
                if item < 0.0:
                    raise ValueError(
                        f"Synaptic gains must be non-negative."
                        f"Got {gain} for connection {conn['src_type']}->{conn['target_type']}."
                    )

            conn["nc_dict"][key] = item

        # Probabilistically define connections
        if probability != 1.0:
            _connection_probability(conn, probability, conn_seed)
        conn["probability"] = probability
        conn["allow_autapses"] = allow_autapses
        if isinstance(self.use_dataframe, bool) and not self.use_dataframe:
            self.connectivity.append(deepcopy(conn))
        rows = []
        for src_gid, target_gids in conn["gid_pairs"].items():
            for target_gid in target_gids:
                target_type = self.gid_to_type(target_gid)
                target_cell = self.cell_types[target_type]["cell_object"]

                if loc in target_cell.sect_loc:
                    valid_sections = target_cell.sect_loc[loc]
                else:
                    valid_sections = [loc]
                for section in valid_sections or [None]:
                    nc_dict = conn["nc_dict"]
                    rows.append(
                        {
                            "conn_idx": self._counter,
                            "src_gid": src_gid,
                            "target_gid": target_gid,
                            "src_type": self.gid_to_type(src_gids[0]),
                            "target_type": self.gid_to_type(target_gids[0]),
                            "receptor": receptor,
                            "template_loc": loc,
                            "actual_section": section,
                            "segX": 0.5 if section is not None else None,
                            "weight": nc_dict["A_weight"],
                            "delay": nc_dict["A_delay"],
                            "lamtha": nc_dict["lamtha"],
                            "threshold": nc_dict["threshold"],
                            "gain": nc_dict["gain"],
                            "probability": conn["probability"],
                        }
                    )
        if rows:
            self.connectivity_df = pd.concat(
                [self.connectivity_df, pd.DataFrame(rows)], ignore_index=True
            )
            self._counter += 1

    def _renumber_connection_groups(self):
        """Assign consecutive IDs to the remaining DataFrame groups."""
        self._counter = 0
        if not self.connectivity_df.empty:
            group_ids, groups = pd.factorize(self.connectivity_df["conn_idx"])
            self.connectivity_df["conn_idx"] = group_ids
            self._counter = len(groups)

    def clear_connectivity(self):
        """Remove all connections defined in Network.connectivity"""

        connectivity = list()

        for conn in self.connectivity:
            if conn["src_type"] in self.external_drives.keys():
                connectivity.append(conn)

        self.connectivity = connectivity

        # Keep only drive connections in connectivity_df
        self.connectivity_df = self.connectivity_df[
            self.connectivity_df["src_type"].isin(self.external_drives.keys())
        ].reset_index(drop=True)
        self._renumber_connection_groups()

    def clear_drives(self):
        """Remove all drives defined in Network.connectivity and Network.Connectivity"""

        self.connectivity = [
            conn
            for conn in self.connectivity
            if conn["src_type"] not in self.external_drives.keys()
        ]

        # Removing drive connections from connectivity DataFrame
        self.connectivity_df = self.connectivity_df[
            ~self.connectivity_df["src_type"].isin(self.external_drives.keys())
        ].reset_index(drop=True)
        self._renumber_connection_groups()

        for cell_name in list(self.gid_ranges.keys()):
            if cell_name in self.external_drives:
                self._n_gids -= len(self.gid_ranges[cell_name])
                del self.gid_ranges[cell_name]
                del self.pos_dict[cell_name]

        self.external_drives = dict()

    def add_electrode_array(
        self, name, electrode_pos, *, conductivity=0.3, method="psa", min_distance=0.5
    ):
        """Specify coordinates of electrode array for extracellular recording.

        Parameters
        ----------
        name : str
            Unique name of the array.
        electrode_pos : tuple | list of tuple
            Coordinates specifying the position for extracellular electrodes in
            the form of (x, y, z) (in um).
        conductivity : float
            Extracellular conductivity, in S/m, of the assumed infinite,
            homogeneous volume conductor that the cell and electrode are in.
        method : str
            Approximation to use. ``'psa'`` (point source approximation) treats
            each segment junction as a point extracellular current source.
            ``'lsa'`` (line source approximation) treats each segment as a line
            source of current, which extends from the previous to the next
            segment center point: /---x---/, where x is the current segment
            flanked by /.
        min_distance : float (default: 0.5; unit: um)
            To avoid numerical errors in calculating potentials, apply a
            minimum distance limit between the electrode contacts and the
            active neuronal membrane elements that act as sources of current.
            The default value of 0.5 um corresponds to 1 um diameter dendrites.
        """
        _validate_type(name, str, "name")
        if name in self.rec_arrays.keys():
            raise ValueError(f"{name} already exists, use another name!")

        # let ExtracellularArray perform all remaining argument checks
        self.rec_arrays.update(
            {
                name: ExtracellularArray(
                    electrode_pos,
                    conductivity=conductivity,
                    method=method,
                    min_distance=min_distance,
                )
            }
        )

    def set_global_synaptic_gains(
        self, e_e=None, e_i=None, i_e=None, i_i=None, copy=False
    ):
        """Change the synaptic gains of the celltypes in the Network.

        Parameters
        ----------
        e_e : float, default=None
            Synaptic gain of excitatory to excitatory connections
        e_i : float, default=None
            Synaptic gain of excitatory to inhibitory connections
        i_e : float, default=None
            Synaptic gain of inhibitory to excitatory connections
        i_i : float, default=None
            Synaptic gain of inhibitory to inhibitory connections
        copy : bool, default=False
            If True, returns a copy of the network. If False,
            the network is updated in place with a return of None.

        Returns
        -------
        net : instance of Network
            A copy of the instance with updated synaptic gains if copy=True.

        Notes
        -----
        Synaptic gains must be non-negative. The synaptic gains will only be
        updated if a float value is provided. If None is provided
        (the default), the synaptic gain will remain unchanged.

        This does **not** change the synaptic gains of external drives.
        """
        _validate_type(copy, bool, "copy")

        net = self.copy() if copy else self

        e_gids, i_gids = _get_cell_index_by_synapse_type(self)

        # Define the connection types to modify
        conn_types = {
            "e_e": (e_e, e_gids, e_gids),
            "e_i": (e_i, e_gids, i_gids),
            "i_e": (i_e, i_gids, e_gids),
            "i_i": (i_i, i_gids, i_gids),
        }

        for conn_type, (gain, src_gids, target_gids) in conn_types.items():
            if gain is None:
                continue

            _validate_type(gain, (int, float), conn_type, "int or float")
            if gain < 0.0:
                raise ValueError(
                    f"Synaptic gains must be non-negative. Got {gain} for '{conn_type}'."
                )

            if isinstance(net.use_dataframe, bool) and not net.use_dataframe:
                conn_indices = pick_connection(
                    net, src_gids=src_gids, target_gids=target_gids
                )
                for conn_idx in conn_indices:
                    net.connectivity[conn_idx]["nc_dict"]["gain"] = gain
            else:
                conn_indices = pick_connection_from_dataframe(
                    net, src_gids=src_gids, target_gids=target_gids
                )
                net.connectivity_df.loc[
                    net.connectivity_df["conn_idx"].isin(conn_indices), "gain"
                ] = gain

        if copy:
            return net

    def get_global_synaptic_gains(self):
        """Retrieve gain values for different celltype connections in the Network.

        This function identifies excitatory and inhibitory cells in the Network
        and retrieves the `gain` value for each type of synaptic connection:

            - excitatory to excitatory (e_e)
            - excitatory to inhibitory (e_i)
            - inhibitory to excitatory (i_e)
            - inhibitory to inhibitory (i_i)

        The gain is assumed to be uniform across all instances of each connection type
        (for example, between AMPA and NMDA, and between `L2_pyramidal->L2_pyramidal` and
        `L2_pyramidal->L5_pyramidal`, etc.). Only the first connection's gain value is
        used for each type.

        This does **not** return the synaptic gains of external drives.

        Returns
        -------
        values : dict
            A dictionary with the connection types ('e_e', 'e_i', 'i_e', 'i_i') as keys
            and their corresponding gain values.
        """
        e_gids, i_gids = _get_cell_index_by_synapse_type(self)

        # Define the connection types and source/target cell indexes
        conn_types = {
            "e_e": (e_gids, e_gids),
            "e_i": (e_gids, i_gids),
            "i_e": (i_gids, e_gids),
            "i_i": (i_gids, i_gids),
        }

        # Retrieve the gain value for each connection type
        values = {}
        for conn_type, (src_idxs, target_idxs) in conn_types.items():
            picks = pick_connection(self, src_gids=src_idxs, target_gids=target_idxs)

            if picks:
                # Extract the gain from the first connection
                values[conn_type] = self.connectivity[picks[0]]["nc_dict"]["gain"]

        # This writes the warning to stdout
        _check_global_synaptic_gains_uniformity(self)

        return values

    def plot_cells(self, ax=None, show=True, colors=None, markers=None):
        """Plot the cells using Network.pos_dict.

        Parameters
        ----------
        ax : instance of matplotlib Axes3D | None
            An axis object from matplotlib. If None,
            a new figure is created.
        show : bool
            If True, show the figure.
        colors : dict | None
            Dictionary mapping cell type names to colors. If None,
            colors are assigned automatically from the default color cycle.
        markers : dict | None
            Dictionary mapping cell type names to markers. If None,
            markers are assigned based on ``morpho_type`` in cell metadata.

        Returns
        -------
        fig : instance of matplotlib Figure
            The matplotlib figure handle.
        """
        return plot_cells(net=self, ax=ax, show=show, colors=colors, markers=markers)

    def to_dict(self, write_output=False):
        return network_to_dict(self, write_output=write_output)

    @copy_doc(write_network_configuration)
    def write_configuration(self, fname, overwrite=True):
        write_network_configuration(self, fname, overwrite)

    def filter_cell_types(self, **metadata_filters):
        """
        Filter cell types based on cell_metadata criteria
        """
        filtered_types = []
        for cell_type_name, cell_type_data in self.cell_types.items():
            cell_metadata = cell_type_data["cell_metadata"]
            match = True
            for key, value in metadata_filters.items():
                if key not in cell_metadata or cell_metadata[key] != value:
                    match = False
                    break
            if match:
                filtered_types.append(cell_type_name)
        return filtered_types

    def _standardize_spike_data(self, spike_data):
        """Standardize spike data to internal format with 'times' and 'gids' keys.

        Parameters
        ----------
        spike_data : dict or list or str
            Input spike data in one of three formats:
            - Format 1: Dictionary where keys are source identifiers and values are
              lists of spike times in ms.
              Example: {"NetA_L2_pyramidal_GID0": [10.2, 25.3], ...}
            - Format 2: List of (time, gid) tuples where time is the spike time in ms
              and gid identifies the source cell.
              Example: [(10.2, 0), (15.6, 1), (25.3, 0)]
            - Format 3: String path (or glob pattern) to spike files that can be loaded
              with hnn_core.read_spikes(), like "path/to/spk_*.txt"

        Returns
        -------
        standardized_data : dict
            Dictionary with 'times' and 'gids' keys containing spike information
            in standardized internal format
        n_drive_cells : int
            Number of unique source cells detected
        source_to_gid_map : dict or None
            Mapping from source identifiers to sequential GIDs (for Format 1),
            or None (for Format 2 or Format 3)
        """
        source_to_gid_map = None

        if isinstance(spike_data, dict):
            # Format 1: {source_id: [spike_times], ...}
            source_ids = list(spike_data.keys())
            n_drive_cells = len(source_ids)

            # Transform to standardized format
            all_times = []
            all_gids = []

            # Map source IDs to sequential gids
            source_to_gid_map = {src_id: i for i, src_id in enumerate(source_ids)}

            # Collect all spike times and corresponding gids
            for src_id, times in spike_data.items():
                gid = source_to_gid_map[src_id]
                if isinstance(times, (list, np.ndarray)):
                    all_times.extend(times)
                    all_gids.extend([gid] * len(times))
                else:
                    raise ValueError(
                        f"Spike times for source '{src_id}' must be a list or array. "
                        f"Got {type(times)}."
                    )

            standardized_data = {
                "times": all_times,
                "gids": all_gids,
            }

        elif isinstance(spike_data, list) and all(
            isinstance(x, tuple) and len(x) == 2 for x in spike_data
        ):
            # Format 2: List of (time, gid) tuples
            times = [pair[0] for pair in spike_data]
            gids = [pair[1] for pair in spike_data]

            # Count unique drive cells
            unique_gids = np.unique(gids)
            n_drive_cells = len(unique_gids)

            # Ensure gids are sequential from 0 to n-1
            if len(unique_gids) > 0:
                if (
                    np.min(unique_gids) != 0
                    or np.max(unique_gids) != len(unique_gids) - 1
                ):
                    # Reindex gids to be 0-based sequential integers
                    gid_map = {
                        old_gid: new_gid
                        for new_gid, old_gid in enumerate(sorted(unique_gids))
                    }
                    new_gids = [gid_map[gid] for gid in gids]
                    standardized_data = {
                        "times": times,
                        "gids": new_gids,
                    }
                else:
                    standardized_data = {
                        "times": times,
                        "gids": gids,
                    }
            else:
                standardized_data = {"times": [], "gids": []}

        elif isinstance(spike_data, str):
            # Format 3: Handle string input as file path
            try:
                # Read spike data from file
                cell_response = read_spikes(spike_data)
            except Exception as e:
                raise ValueError(
                    f"Error loading spike data from file '{spike_data}': {str(e)}"
                )

            # By default, use the first trial
            trial_idx = 0
            if trial_idx >= len(cell_response.spike_times):
                raise ValueError(
                    f"Trial index {trial_idx} exceeds available trials "
                    f"({len(cell_response.spike_times)})"
                )

            # Extract spike data from specified trial
            spike_times = cell_response.spike_times[trial_idx]
            spike_gids = cell_response.spike_gids[trial_idx]
            spike_types = cell_response.spike_types[trial_idx]

            # Convert to dictionary format (Format 1)
            spike_data_dict = {}
            for t, g, cell_type in zip(spike_times, spike_gids, spike_types):
                src_id = f"{cell_type}_GID{g}"
                if src_id not in spike_data_dict:
                    spike_data_dict[src_id] = []
                spike_data_dict[src_id].append(t)

            # Recursively call this function with the dictionary data
            return self._standardize_spike_data(spike_data_dict)

        else:
            raise ValueError(
                "spike_data must be either:\n"
                "1. A dictionary {source_id: [spike_times], ...}\n"
                "2. A list of (time, gid) tuples\n"
                "3. A file path string loadable with read_spikes()\n"
                f"Got {type(spike_data)}."
            )

        return standardized_data, n_drive_cells, source_to_gid_map


class _Connectivity(dict):
    """A class for containing the connectivity details of the network

    Class instances are essentially dictionaries, with the keys described below
    as 'attributes'.

    Attributes
    ----------
    src_type : str
        Cell type of source gids.
    target_type : str
        Cell type of target gids.
    gid_pairs : dict
        dict indexed by src gids with the format:
        {src_gid: [target_gids, ...], ...}
        where each src_gid indexes a list of all its targets.
    num_srcs : int
        Number of unique source gids.
    num_targets : int
        Number of unique target gids.
    src_gids : set of int
        Set of unique source gids in connection.
    target_gids : set of int
        Set of unique target gids in connection.
    loc : str
        Location of synapse on target cell. Must be
        'proximal', 'distal', or 'soma'. Note that inhibitory synapses
        (receptor='gabaa' or 'gabab') of L2 pyramidal neurons are only
        valid loc='soma'.
    receptor : str
        Synaptic receptor of connection. Must be one of:
        'ampa', 'nmda', 'gabaa', or 'gabab'.
    nc_dict : dict
        Dictionary containing details of synaptic connection.
        Elements include:
        A_weight : float
            Synaptic weight on target cell.
        A_delay : float
            Synaptic delay in ms.
        lamtha : float
            Space constant.
        threshold : float
            Firing threshold of cells for connection.
        gain : float
            Multiplicative factor for synaptic weight.
    probability : float
        Probability of connection between any src-target pair.
        Defaults to 1.0 producing an all-to-all pattern.

    Notes
    -----
    The len() of src_range or target_range will not match
    num_srcs and num_targets for probability < 1.0.
    """

    def __repr__(self):
        entr = f"{self['src_type']} -> {self['target_type']}"
        entr += f"\ncell counts: {self['num_srcs']} srcs, "
        entr += f"{self['num_targets']} targets"
        entr += f"\nconnection probability: {self['probability']} "
        entr += f"\nloc: '{self['loc']}'; receptor: '{self['receptor']}'"
        entr += f"\nweight: {self['nc_dict']['A_weight']}; "
        entr += f"delay: {self['nc_dict']['A_delay']}; "
        entr += f"lamtha: {self['nc_dict']['lamtha']}"
        entr += f"threshold: {self['nc_dict']['threshold']}"
        entr += f"gain: {self['nc_dict']['gain']}"
        entr += "\n "

        return entr


class ConnectivityList(list):
    """This is a temporary class used to warn users about an API change
    whenever they attempt to access or modify the connectivity."""

    DEPRECATION_MSG = """Direct access to net.connectivity will be deprecated in
        the next release and will be replaced by dataframe. To
        understand how to access connectivity go to tutorial x
        """

    def __getitem__(self, key):
        caller = inspect.stack()[1].filename

        if not (caller.endswith("network.py") or caller.endswith("network_builder.py")):
            warnings.warn(self.DEPRECATION_MSG, FutureWarning, stacklevel=2)

        return super().__getitem__(key)

    def __repr__(self):
        return """net.connectivity is deprecated - connection data now
            lives in net.connectivity_df. """ + super().__repr__()


class _NetworkDrive(dict):
    """A class for containing the parameters of external drives

    Class instances are essentially dictionaries, with keys described below
    as 'attributes'. For example, drive['events'] contains the spike times of
    exogeneous inputs.

    Attributes
    ----------
    name : str
        Name of drive (must be unique)
    location : str
        Target location of synapses ('distal' or 'proximal').
    type : str
        Examples: 'evoked', 'gaussian', 'poisson', 'bursty'
    events : list of lists
        List of spike time lists. First index is of length n_trials. Second
        index is over the 'artificial' cells associated with this drive.
    n_drive_cells : int
        The number of drive cells that contribute to this drive.
    cell_specific : bool
        Whether each cell has unique connection parameters (default: True)
        or all cells have common connections to a global (single) drive.
    event_seed : int
        Optional initial seed for random number generator used for event times.
        Each artificial drive cell has seed = event_seed + gid
    conn_seed : int
        Optional initial seed for random number generator.
        Used to randomly remove connections when probability < 1.0.
    target_types : set or list of str
        Names of cell types targeted by this drive (must be subset of
        net.cell_types.keys()).
    dynamics : dict
        Parameters describing how the temporal dynamics of spike trains in the
        drive. The keys are specific to the type of drive ('evoked', 'bursty',
        etc.). See the drive add-methods in Network for details.
    """

    def __repr__(self):
        entr = f"<External drive '{self['name']}'"
        if "type" in self.keys():
            entr += f"\ndrive class: {self['type']}"
            entr += f"\ntarget location: {self['location']}"
            entr += f"\ntarget cell types: {self['target_types']}"
            entr += f"\nnumber of drive cells: {self['n_drive_cells']}"
            entr += f"\ncell-specific: {self['cell_specific']}"
            entr += "\ndynamic parameters:"
            for key, val in self["dynamics"].items():
                entr += f"\n\t{key}: {val}"
        if len(self["events"]) > 0:
            plurl = "s" if len(self["events"]) > 1 else ""
            entr += f"\nevent times instantiated for {len(self['events'])} trial{plurl}"
        entr += ">"
        return entr


def _check_global_synaptic_gains_uniformity(net):
    """Check whether gain values are uniform within their type of connection.

    This function identifies excitatory and inhibitory cells in the Network
    and retrieves the gain value for each type of synaptic connection:

    - excitatory to excitatory (e_e)
    - excitatory to inhibitory (e_i)
    - inhibitory to excitatory (i_e)
    - inhibitory to inhibitory (i_i)

    The gain is then checked to see if it is uniform for all instances within each
    connection type (for example, between AMPA and NMDA, and between different
    connections like L2_pyramidal->L2_pyramidal and L2_pyramidal->L5_pyramidal). This
    does **not** check the synaptic gains of external drives.

    Returns
    -------
    output_indicator : bool
        A truth value indicating whether the synaptic gains are uniform within their
        connection type (True) or non-uniform (False).
    """
    e_gids, i_gids = _get_cell_index_by_synapse_type(net)

    # Define the connection types and source/target cell indexes
    conn_types = {
        "e_e": (e_gids, e_gids),
        "e_i": (e_gids, i_gids),
        "i_e": (i_gids, e_gids),
        "i_i": (i_gids, i_gids),
    }

    output_indicator = True
    # Retrieve the gain value for each connection type
    for conn_type, (src_idxs, target_idxs) in conn_types.items():
        if net.use_dataframe is False:
            picks = pick_connection(net, src_gids=src_idxs, target_gids=target_idxs)
            gains = [net.connectivity[idx]["nc_dict"]["gain"] for idx in picks]
        else:
            rows = net.connectivity_df
            gains = rows.loc[
                rows["src_gid"].isin(src_idxs) & rows["target_gid"].isin(target_idxs),
                "gain",
            ].to_numpy()

        if len(gains) == 0:
            continue
        first_value = gains[0]
        for gain in gains[1:]:
            if not bool(
                np.isclose(
                    gain,
                    first_value,
                )
            ):
                output_indicator = False
                print(
                    """
                    WARNING: Your imported Network uses custom synaptic gain values. Global synaptic gain values such as "Excitatory-to-Inhibitory" etc. will NOT be read or displayed properly. This is because Global synaptic gain values assume that initially, all gains are the same. If you continue to modify your Global synaptic gain values, double-check each connection's final synaptic gain value. To stop this warning, change your synaptic weights instead of your synaptic gains.
                    """
                )
                break

    return output_indicator
