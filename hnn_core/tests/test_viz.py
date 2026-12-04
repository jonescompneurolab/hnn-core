import os.path as op
import tempfile
from unittest.mock import patch

import matplotlib
from matplotlib import backend_bases
import matplotlib.pyplot as plt
from matplotlib.colorbar import Colorbar
import numpy as np
from numpy.testing import assert_allclose
import pytest

from hnn_core import read_spikes
from hnn_core import Dipole, CellResponse
from hnn_core.dipole import simulate_dipole
from hnn_core.viz import (
    plot_cells,
    plot_dipole,
    plot_psd,
    plot_tfr_morlet,
    plot_connectivity_matrix,
    plot_cell_connectivity,
    plot_drive_strength,
    _add_arrows_to_dipole,
    _collect_drive_arrow_markers,
    _rescale_drive_arrows,
    _get_drive_arrows,
    _get_drive_guides,
    _DRIVE_GUIDE_GID,
    NetworkPlotter,
)
from hnn_core.gui._viz_manager import _postprocess_template

matplotlib.use("agg")


@pytest.fixture(autouse=True)
def cleanup_matplotlib():
    # Code runs after the test finishes
    yield
    plt.close("all")


class TestDipoleViz:
    def test_decimation_time_options(self, fix_use_cached_sims):
        """Test basic dipole visualisations, decimation, and time args."""
        _, dpls, _, _ = fix_use_cached_sims
        fig = dpls[0].plot()  # plot the first dipole alone
        axes = fig.get_axes()[0]
        dpls[0].copy().smooth(window_len=10).plot(ax=axes)  # add smoothed versions
        dpls[0].copy().savgol_filter(h_freq=30).plot(ax=axes)  # on top

        # test decimation options
        plot_dipole(dpls[0], decim=2, show=False)
        for dec in [-1, [2, 2.0]]:
            with pytest.raises(
                ValueError, match="each decimation factor must be a positive"
            ):
                plot_dipole(dpls[0], decim=dec, show=False)

        with pytest.warns(FutureWarning, match="tmin and tmax are deprecated"):
            plot_dipole(dpls[0], show=False, tmin=10, tmax=100)

    def test_dipole_mutiple_layers(self, fix_use_cached_sims):
        """Test plotting dipoles across multiple trials and layers (L2, L5, agg) with matching axes."""
        _, dpls, _, _ = fix_use_cached_sims
        # test plotting multiple dipoles as overlay
        plot_dipole(dpls, show=False)

        # test plotting multiple dipoles with average
        plot_dipole(dpls, average=True, show=False)
        plt.close("all")

        # test plotting dipoles with multiple layers
        _, ax = plt.subplots()
        _ = plot_dipole(dpls, show=False, ax=[ax], layer=["L2"])
        _ = plot_dipole(dpls, show=False, layer=["L2", "L5", "agg"])
        _, axes = plt.subplots(nrows=3, ncols=1)
        _ = plot_dipole(dpls, show=False, ax=axes, layer=["L2", "L5", "agg"])
        _, axes = plt.subplots(nrows=3, ncols=1)
        _ = plot_dipole(
            dpls, show=False, ax=[axes[0], axes[1], axes[2]], layer=["L2", "L5", "agg"]
        )

        plt.close("all")

        with pytest.raises(
            AssertionError, match="ax and layer should have the same size"
        ):
            _, axes = plt.subplots(nrows=3, ncols=1)
            _ = plot_dipole(dpls, show=False, ax=axes, layer=["L2", "L5"])

    def test_multiple_tfr(self, fix_use_cached_sims):
        """Test TFR plotting of multiple dipoles and related scaling/sampling checks."""
        _, dpls, _, _ = fix_use_cached_sims
        # multiple TFRs get averaged
        fig = plot_tfr_morlet(
            dpls, freqs=np.arange(23, 26, 1.0), n_cycles=3, show=False
        )
        # when min_freq > max_freq (y-axis inversion)
        fig = plot_tfr_morlet(
            dpls, freqs=np.array([30, 20, 10]), n_cycles=3, show=False
        )
        ax = fig.get_axes()[0]
        y_limits = ax.get_ylim()
        assert y_limits[0] > y_limits[1], (
            "Y-axis should be inverted when min_freq > max_freq"
        )

        with pytest.raises(RuntimeError, match="All dipoles must be scaled equally!"):
            plot_dipole([dpls[0].copy().scale(10), dpls[1].copy().scale(20)])
        with pytest.raises(RuntimeError, match="All dipoles must be scaled equally!"):
            plot_psd([dpls[0].copy().scale(10), dpls[1].copy().scale(20)])
        with pytest.raises(RuntimeError, match="All dipoles must be sampled equally!"):
            dpl_sfreq = dpls[0].copy()
            dpl_sfreq.sfreq /= 10
            plot_psd([dpls[0], dpl_sfreq])

    def test_plot_drive_arrows(self, fix_use_cached_sims):
        net, dpls, net_customizations, _ = fix_use_cached_sims
        # The cached simulation's only evoked drive is the proximal "evprox1"
        evprox1_name = net_customizations["drive_names_map"]["evprox1"]
        drive_time = net.external_drives[evprox1_name]["dynamics"]["mu"]
        markers = _collect_drive_arrow_markers(net)
        assert any(marker["label"] == evprox1_name for marker in markers)

        _, ax = plt.subplots()
        plot_dipole(dpls[0], ax=ax, show=False, net=net, show_drive_arrows=True)
        annotations = [
            child
            for child in ax.get_children()
            if isinstance(child, matplotlib.text.Annotation)
        ]
        assert annotations
        proximal_arrows = [
            ann
            for ann in annotations
            if ann.get_color() == "r" or ann.arrow_patch.get_edgecolor()[0] > 0.9
        ]
        assert proximal_arrows
        assert all(ann.xy[1] > ann.xyann[1] for ann in proximal_arrows)
        assert proximal_arrows[0].arrow_patch.get_linewidth() == 3.0
        guide_lines = [
            line
            for line in ax.lines
            if line.get_linestyle() == "--" and line.get_color() in ("0.75", 0.75)
        ]
        assert guide_lines
        assert any(abs(line.get_xdata()[0] - drive_time) < 0.01 for line in guide_lines)
        assert evprox1_name not in [text.get_text() for text in ax.texts]
        plt.close("all")

        with pytest.raises(ValueError, match="net must be provided"):
            plot_dipole(dpls[0], show=False, show_drive_arrows=True)

        _, ax = plt.subplots()
        ax.set_xlim(0, 100)
        _add_arrows_to_dipole(ax, net)
        assert any(
            isinstance(child, matplotlib.text.Annotation) for child in ax.get_children()
        )
        custom_arrow_width = 3.5
        _, ax = plt.subplots()
        ax.set_xlim(0, 100)
        _add_arrows_to_dipole(ax, net, arrow_width=custom_arrow_width)
        ann = next(
            child
            for child in ax.get_children()
            if isinstance(child, matplotlib.text.Annotation)
        )
        assert ann.arrow_patch.get_linewidth() == custom_arrow_width

    def test_collect_drive_arrow_markers_evoked_only(self, fix_use_cached_sims):
        """Bursty and Poisson drives are not shown on dipole arrow overlays."""
        net, _, net_customizations, _ = fix_use_cached_sims
        evprox1_name = net_customizations["drive_names_map"]["evprox1"]
        drive_types = {drive["type"] for drive in net.external_drives.values()}
        assert {"evoked", "bursty", "poisson"} <= drive_types

        # Only the cached simulation's single evoked drive gets a marker
        markers = _collect_drive_arrow_markers(net)
        assert len(markers) == 1
        assert markers[0]["label"] == evprox1_name
        assert markers[0]["time"] == net.external_drives[evprox1_name]["dynamics"]["mu"]

        # Without the evoked drive, no arrows are drawn
        del net.external_drives[evprox1_name]
        assert _collect_drive_arrow_markers(net) == []

        _, ax = plt.subplots()
        ax.set_xlim(0.0, 100.0)
        ax.set_ylim(-1.0, 1.0)
        _add_arrows_to_dipole(ax, net)
        assert not any(
            isinstance(child, matplotlib.text.Annotation) for child in ax.get_children()
        )

    def test_add_arrows_to_dipole_default_time_window(self, fix_use_cached_sims):
        """Omitted tmin/tmax are taken from the axis x limits."""
        net, _, net_customizations, _ = fix_use_cached_sims
        # The cached simulation's only evoked drive is "evprox1"
        evprox1_name = net_customizations["drive_names_map"]["evprox1"]
        drive_time = net.external_drives[evprox1_name]["dynamics"]["mu"]

        def _n_annotations(ax):
            return sum(
                1
                for child in ax.get_children()
                if isinstance(child, matplotlib.text.Annotation)
            )

        _, ax = plt.subplots()
        ax.set_xlim(drive_time - 5.0, drive_time + 5.0)
        ax.set_ylim(-1.0, 1.0)
        _add_arrows_to_dipole(ax, net, tmin=None, tmax=None)
        assert _n_annotations(ax) == 1

        _, ax = plt.subplots()
        ax.set_xlim(0.0, 100.0)
        ax.set_ylim(-1.0, 1.0)
        _add_arrows_to_dipole(ax, net, tmin=drive_time + 1.0, tmax=None)
        assert _n_annotations(ax) == 0

        _, ax = plt.subplots()
        ax.set_xlim(0.0, 100.0)
        ax.set_ylim(-1.0, 1.0)
        _add_arrows_to_dipole(ax, net, tmin=None, tmax=drive_time - 1.0)
        assert _n_annotations(ax) == 0

    def test_add_arrows_to_dipole_flat_ylim(self, fix_use_cached_sims):
        """A zero-height y axis still gets drive arrows."""
        net, _, _, _ = fix_use_cached_sims

        _, ax = plt.subplots()
        ax.set_xlim(0.0, 100.0)
        with patch.object(ax, "get_ylim", return_value=(10.0, 10.0)):
            _add_arrows_to_dipole(ax, net)
        annotations = [
            child
            for child in ax.get_children()
            if isinstance(child, matplotlib.text.Annotation)
        ]
        assert annotations
        ymin, ymax = ax.get_ylim()
        assert ymin < 10.0
        assert ymax == 10.0

    def test_plot_drive_arrows_clipping(self, fix_use_cached_sims):
        """Test that drive arrows are clipped to axes boundaries during pan and zoom."""
        net, dpls, _, _ = fix_use_cached_sims
        _, ax = plt.subplots()
        ax.set_xlim(0, 100)
        ax.set_ylim(-10, 10)
        _add_arrows_to_dipole(ax, net)

        arrow_annotations = _get_drive_arrows(ax)
        assert arrow_annotations
        for ann in arrow_annotations:
            assert ann.get_clip_box() == ax.bbox
            assert ann.arrow_patch is not None
            assert ann.arrow_patch.get_clip_box() == ax.bbox
            assert ann.arrow_patch.get_clip_on() is True

        guide_lines = _get_drive_guides(ax)
        assert guide_lines
        for line in guide_lines:
            assert line.get_clip_on() is True

        # Changing view limits (pan/zoom) must maintain clipping
        ax.set_ylim(0, 20)
        fig = ax.figure
        fig.canvas.draw()
        for ann in arrow_annotations:
            assert ann.arrow_patch.get_clip_box() == ax.bbox

        # Pan down so distal arrows are outside view; verify 0 pixel bleed in Agg buffer
        ax.set_ylim(-20, 5)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        H, _, _ = rgba.shape
        bbox = ax.bbox
        y1_int = int(np.ceil(bbox.y1))
        top_strip = rgba[0 : H - y1_int - 5, int(bbox.x0) : int(bbox.x1), :3]
        assert not np.any(top_strip < 255)

    def test_plot_drive_arrows_idempotent(self, fix_use_cached_sims):
        """Test that repeated calls do not duplicate overlays or expand y-limits."""
        net, dpls, _, _ = fix_use_cached_sims
        _, ax = plt.subplots()
        ax.set_xlim(0, 100)
        ax.set_ylim(-10, 10)

        _add_arrows_to_dipole(ax, net)
        initial_ylim = ax.get_ylim()
        n_lines = len(_get_drive_guides(ax))
        n_arrows = len(_get_drive_arrows(ax))
        assert n_lines > 0
        assert n_arrows > 0

        # Repeated call with same network is a no-op
        _add_arrows_to_dipole(ax, net)
        assert len(_get_drive_guides(ax)) == n_lines
        assert len(_get_drive_arrows(ax)) == n_arrows
        assert ax.get_ylim() == initial_ylim

        # Calling via plot_dipole must also avoid duplicate overlays
        plot_dipole(dpls[0], ax=ax, net=net, show_drive_arrows=True, show=False)
        assert len(_get_drive_guides(ax)) == n_lines
        assert len(_get_drive_arrows(ax)) == n_arrows

        # Larger dipole data range triggers overlay update
        larger_dpl = dpls[0].copy()
        larger_dpl.data["agg"] = np.linspace(-50.0, 50.0, len(dpls[0].times))
        plot_dipole(larger_dpl, ax=ax, net=net, show_drive_arrows=True, show=False)
        assert len(_get_drive_guides(ax)) == n_lines
        assert len(_get_drive_arrows(ax)) == n_arrows
        new_ymin, new_ymax = ax.get_ylim()
        assert new_ymax > initial_ylim[1]
        assert new_ymin < initial_ylim[0]

    def test_plot_drive_arrows_empty_markers_cleanup(self, fix_use_cached_sims):
        """Test that networks without visible drive markers remove stale overlays."""
        from hnn_core import neymotin_2020_model

        net, dpls, _, _ = fix_use_cached_sims
        _, ax = plt.subplots()
        ax.set_xlim(0, 100)
        ax.plot([0, 50, 100], [0, 5, 0], label="dipole_trace")

        net_with_both = net.copy()
        net_with_both.external_drives["evdist_test"] = {
            "type": "evoked",
            "location": "distal",
            "dynamics": {"mu": 60.0},
        }
        _add_arrows_to_dipole(ax, net_with_both)

        assert _get_drive_arrows(ax)
        assert _get_drive_guides(ax)
        padded_ylim = ax.get_ylim()

        # Network without external drives clears existing overlays
        net_no_drives = neymotin_2020_model()
        net_no_drives.external_drives.clear()
        _add_arrows_to_dipole(ax, net_no_drives)

        assert len(_get_drive_arrows(ax)) == 0
        assert len(_get_drive_guides(ax)) == 0

        # Unrelated plot artists must be preserved
        traces = [line for line in ax.lines if line.get_gid() != _DRIVE_GUIDE_GID]
        assert len(traces) == 1
        assert traces[0].get_label() == "dipole_trace"

        # Base ylim must be restored and cached baseline removed
        restored_ylim = ax.get_ylim()
        assert not hasattr(ax, "_hnn_base_ylim")
        assert restored_ylim[0] > padded_ylim[0]
        assert restored_ylim[1] < padded_ylim[1]

        # Stale guide lines must be removed even if arrows were already detached
        _add_arrows_to_dipole(ax, net)
        for ann in _get_drive_arrows(ax):
            ann.remove()
        assert len(_get_drive_arrows(ax)) == 0
        assert len(_get_drive_guides(ax)) > 0
        _add_arrows_to_dipole(ax, net_no_drives)
        assert len(_get_drive_arrows(ax)) == 0
        assert len(_get_drive_guides(ax)) == 0

    def test_plot_drive_arrows_idempotency_repairs(self, fix_use_cached_sims):
        """Test that modified guide line positions or arrow linewidth trigger overlay repair."""
        net, dpls, _, _ = fix_use_cached_sims
        _, ax = plt.subplots()
        ax.set_xlim(0, 100)
        ax.set_ylim(-10, 10)
        _add_arrows_to_dipole(ax, net, arrow_width=3.0)

        # Perturb guide line position
        guides = _get_drive_guides(ax)
        assert len(guides) > 0
        original_x = guides[0].get_xdata()[0]
        guides[0].set_xdata([999.0, 999.0])

        _add_arrows_to_dipole(ax, net, arrow_width=3.0)
        repaired_guides = _get_drive_guides(ax)
        assert len(repaired_guides) == len(guides)
        assert any(
            np.isclose(line.get_xdata()[0], original_x) for line in repaired_guides
        )
        assert not any(
            np.isclose(line.get_xdata()[0], 999.0) for line in repaired_guides
        )

        # Perturb arrow linewidth
        arrows = _get_drive_arrows(ax)
        assert len(arrows) > 0
        arrows[0].arrow_patch.set_linewidth(1.0)

        _add_arrows_to_dipole(ax, net, arrow_width=3.0)
        repaired_arrows = _get_drive_arrows(ax)
        assert len(repaired_arrows) == len(arrows)
        assert all(
            np.isclose(ann.arrow_patch.get_linewidth(), 3.0) for ann in repaired_arrows
        )

    def test_plot_drive_arrows_rescale_template(self, fix_use_cached_sims):
        """Test that 3x1 template postprocessing unifies arrow geometry across subplots."""
        net, dpls, _, _ = fix_use_cached_sims
        fig, axes = plt.subplots(3, 1)

        # Simulate L2 (small), L5 (medium), and aggregate (large) subplots
        axes[0].set_ylim(-5, 5)
        axes[0].set_xlim(0, 100)
        axes[1].set_ylim(-30, 40)
        axes[1].set_xlim(0, 100)
        axes[2].set_ylim(-40, 60)
        axes[2].set_xlim(0, 100)

        for ax in axes:
            _add_arrows_to_dipole(ax, net)

        def get_arrow_lengths(ax):
            return [abs(c.xy[1] - c.xyann[1]) for c in _get_drive_arrows(ax)]

        def get_arrow_geom(ax):
            return [(c.xy, c.xyann) for c in _get_drive_arrows(ax)]

        # Empty axis handling in direct helper
        empty_fig, empty_ax = plt.subplots()
        _rescale_drive_arrows(empty_ax, (-10, 10))

        lengths_before = [get_arrow_lengths(ax) for ax in axes]
        assert lengths_before[0] != lengths_before[2]

        _postprocess_template("Dipole Layers (3x1)", fig, idx=0)

        y_lims = axes[0].get_ylim()
        for ax in axes:
            assert ax.get_ylim() == y_lims

        lengths_after = [get_arrow_lengths(ax) for ax in axes]
        assert len(lengths_after[0]) > 0
        for ax_idx in (1, 2):
            assert_allclose(lengths_after[ax_idx], lengths_after[0])

        for ax in axes:
            arrows = _get_drive_arrows(ax)
            for ann in arrows:
                if ann.xy[1] >= ann.xyann[1]:
                    assert_allclose(ann.xyann[1], y_lims[0])
                else:
                    assert_allclose(ann.xyann[1], y_lims[1])
                assert ann.arrow_patch.get_clip_box() == ax.bbox
                assert ann.arrow_patch.get_clip_on() is True
            assert len(_get_drive_guides(ax)) > 0

        # Repeated calls to _add_arrows_to_dipole must remain stable
        post_arrow_counts = [len(_get_drive_arrows(ax)) for ax in axes]
        post_guide_counts = [len(_get_drive_guides(ax)) for ax in axes]
        post_geom = [get_arrow_geom(ax) for ax in axes]

        for ax in axes:
            _add_arrows_to_dipole(ax, net)

        for i, ax in enumerate(axes):
            assert len(_get_drive_arrows(ax)) == post_arrow_counts[i]
            assert len(_get_drive_guides(ax)) == post_guide_counts[i]
            assert ax.get_ylim() == y_lims
            assert get_arrow_geom(ax) == post_geom[i]


class TestCellResponsePlotters:
    """Tests plotting methods of the CellResponse class"""

    def test_spikes_raster_trial_idx(self, fix_use_cached_sims):
        """Plotting with different index arguments"""
        net, _, _, spiking = fix_use_cached_sims

        # Bad index argument raises error
        with pytest.raises(TypeError, match="trial_idx must be an instance of"):
            net.cell_response.plot_spikes_raster(trial_idx="blah", show=False)

        # Test valid index arguments
        for index_arg in (0, [0, 1]):
            fig = net.cell_response.plot_spikes_raster(trial_idx=index_arg, show=False)
            # Check that collections contain data when they're supposed to
            if spiking == "yes_spikes":
                assert all(
                    [
                        collection.get_positions() != [-1]
                        for collection in fig.axes[0].collections
                    ]
                ), "No data plotted in raster plot when there should be some"
                # when there are spikes there should be more than 4 elements in the plot
                assert len(fig.axes[0].collections) > 4
            elif spiking == "no_spikes":
                assert all(
                    [
                        collection.get_positions() == [-1]
                        for collection in fig.axes[0].collections
                    ]
                ), "Data plotted in raster plot when there should be none"
                # when there are no spikes there should be exactly 4 elements in the plot
                assert len(fig.axes[0].collections) == 4

    def test_spikes_raster_colors(self, fix_use_cached_sims):
        """Plotting with different color arguments"""
        net, _, net_customizations, spiking = fix_use_cached_sims
        inh_name_suffix = net_customizations["inh_name_suffix"]

        def _get_line_hex_colors(fig):
            colors = [
                matplotlib.colors.to_hex(line.get_color())
                for line in fig.axes[0].legend_.get_lines()
            ]
            labels = [text.get_text() for text in fig.axes[0].legend_.get_texts()]
            return colors, labels

        metadata_colors = []
        if net.cell_response._cell_type_metadata:
            for cell_type in net.cell_response._cell_type_metadata:
                metadata_colors.append(
                    matplotlib.colors.to_hex(
                        net.cell_response._cell_type_metadata[cell_type]["color"]
                    )
                )
            # Default colors should be from the CellResponse metadata
            fig = net.cell_response.plot_spikes_raster(trial_idx=0, show=False)
            colors, _ = _get_line_hex_colors(fig)
            assert colors == metadata_colors

        # Custom hex colors as list
        custom_colors = ["#daf7a6", "#ffc300", "#ff5733", "#c70039"]
        fig = net.cell_response.plot_spikes_raster(
            trial_idx=0, show=False, colors=custom_colors
        )
        colors, _ = _get_line_hex_colors(fig)
        assert colors == custom_colors

        # Custom named colors as list
        custom_colors = ["skyblue", "maroon", "gold", "hotpink"]
        color_map = matplotlib.colors.get_named_colors_mapping()
        fig = net.cell_response.plot_spikes_raster(
            trial_idx=0, show=False, colors=custom_colors
        )
        colors, _ = _get_line_hex_colors(fig)
        assert colors == [color_map[color].lower() for color in custom_colors]

        # Incorrect number of colors as list
        too_few = ["r", "g", "b"]
        too_many = ["r", "g", "b", "y", "k"]
        for colors in [too_few, too_many]:
            with pytest.raises(ValueError, match="Number of colors must be equal to"):
                net.cell_response.plot_spikes_raster(
                    trial_idx=0, show=False, colors=colors
                )

        # Colors as dict mapping
        if spiking == "yes_spikes":
            dict_mapping = {
                f"L2_{inh_name_suffix}": "#daf7a6",
                "L2_pyramidal": "#ffc300",
                f"L5_{inh_name_suffix}": "#ff5733",
                "L5_pyramidal": "#c70039",
            }
        elif spiking == "no_spikes":
            dict_mapping = {
                "beta_dist": "#ffc300",
                "beta_prox": "#c70039",
            }
        fig = net.cell_response.plot_spikes_raster(
            trial_idx=0, show=False, colors=dict_mapping
        )
        colors, _ = _get_line_hex_colors(fig)
        if spiking == "yes_spikes":
            assert colors == list(dict_mapping.values())
        elif spiking == "no_spikes":
            # Default colors are always present for celltypes, but not necessarily for
            # drives
            assert set(dict_mapping.values()).issubset(set(colors))

        # Change color of only one cell type
        if spiking == "yes_spikes":
            dict_mapping = {"L2_pyramidal": "#daf7a6"}
        elif spiking == "no_spikes":
            dict_mapping = {"beta_dist": "#ffc300"}
        fig = net.cell_response.plot_spikes_raster(
            trial_idx=0, show=False, colors=dict_mapping
        )
        colors, cell_types = _get_line_hex_colors(fig)
        if spiking == "yes_spikes":
            assert colors[cell_types.index("L2_pyramidal Spikes")] == "#daf7a6"
        elif spiking == "no_spikes":
            assert colors[cell_types.index("beta_dist Spikes")] == "#ffc300"

        # Invalid key in dict mapping
        dict_mapping = {"bad_cell_type": "#daf7a6"}
        with pytest.raises(ValueError, match="Invalid cell types provided."):
            net.cell_response.plot_spikes_raster(
                trial_idx=0, show=False, colors=dict_mapping
            )

    def test_firing_rate_time_colors(self, fix_use_cached_sims):
        """Plotting firing rates over time with different color arguments"""
        net, _, net_customizations, _ = fix_use_cached_sims
        inh_name_suffix = net_customizations["inh_name_suffix"]
        cell_response = net.cell_response
        cell_types = cell_response._cell_type_names

        def _get_line_hex_colors(axes):
            """Return the legend line color and label from each subplot axis."""
            colors, labels = [], []
            for ax in np.atleast_1d(axes):
                for line in ax.get_legend().get_lines():
                    colors.append(matplotlib.colors.to_hex(line.get_color()))
                    labels.append(line.get_label())
            return colors, labels

        # Default colors should come from the CellResponse metadata (if present)
        if cell_response._cell_type_metadata:
            metadata_colors = [
                matplotlib.colors.to_hex(
                    cell_response._cell_type_metadata[cell_type]["color"]
                )
                for cell_type in cell_types
            ]
            axes = cell_response.plot_firing_rate_time(window_length=10, show=False)
            colors, labels = _get_line_hex_colors(axes)
            assert labels == cell_types
            assert colors == metadata_colors

        # Custom hex colors as a list, one per cell type
        custom_colors = ["#daf7a6", "#ffc300", "#ff5733", "#c70039"]
        axes = cell_response.plot_firing_rate_time(
            window_length=10, show=False, colors=custom_colors
        )
        colors, _ = _get_line_hex_colors(axes)
        assert colors == custom_colors

        # Custom named colors as a list
        custom_colors = ["skyblue", "maroon", "gold", "hotpink"]
        color_map = matplotlib.colors.get_named_colors_mapping()
        axes = cell_response.plot_firing_rate_time(
            window_length=10, show=False, colors=custom_colors
        )
        colors, _ = _get_line_hex_colors(axes)
        assert colors == [color_map[color].lower() for color in custom_colors]

        # Colors as a dict mapping every cell type
        dict_mapping = {
            f"L2_{inh_name_suffix}": "#daf7a6",
            "L2_pyramidal": "#ffc300",
            f"L5_{inh_name_suffix}": "#ff5733",
            "L5_pyramidal": "#c70039",
        }
        axes = cell_response.plot_firing_rate_time(
            window_length=10, show=False, colors=dict_mapping
        )
        colors, labels = _get_line_hex_colors(axes)
        assert colors == [dict_mapping[label] for label in labels]

        # Changing the color of only one cell type leaves the others untouched
        default_axes = cell_response.plot_firing_rate_time(window_length=10, show=False)
        default_colors, _ = _get_line_hex_colors(default_axes)
        axes = cell_response.plot_firing_rate_time(
            window_length=10, show=False, colors={"L2_pyramidal": "#daf7a6"}
        )
        colors, labels = _get_line_hex_colors(axes)
        assert colors[labels.index("L2_pyramidal")] == "#daf7a6"
        for i, label in enumerate(labels):
            if label != "L2_pyramidal":
                assert colors[i] == default_colors[i]

    def test_firing_rate_time_errors(self, fix_use_cached_sims):
        """ValueErrors/TypeErrors are raised for invalid arguments"""
        net, _, _, _ = fix_use_cached_sims
        cell_response = net.cell_response

        # Invalid trial_idx type raises a TypeError
        with pytest.raises(TypeError, match="trial_idx must be an instance of"):
            cell_response.plot_firing_rate_time(
                window_length=10, trial_idx="blah", show=False
            )

        # Invalid trial_idx value raises a ValueError
        with pytest.raises(
            ValueError, match="'trial_idx' must be a non-negative integer"
        ):
            cell_response.plot_firing_rate_time(
                window_length=10, trial_idx=-1, show=False
            )

        # Unknown cell type raises a ValueError
        with pytest.raises(ValueError, match="Invalid cell type provided"):
            cell_response.plot_firing_rate_time(
                window_length=10, cell_types=["bad_cell_type"], show=False
            )

        # Invalid colors type raises a TypeError
        with pytest.raises(TypeError, match="color must be an instance of"):
            cell_response.plot_firing_rate_time(
                window_length=10, colors="blue", show=False
            )

        # Wrong number of colors as a list raises a ValueError
        too_few = ["r", "g", "b"]
        too_many = ["r", "g", "b", "y", "k"]
        for colors in [too_few, too_many]:
            with pytest.raises(ValueError, match="Number of colors must be equal to"):
                cell_response.plot_firing_rate_time(
                    window_length=10, show=False, colors=colors
                )

        # An unknown cell type in a colors dict raises a ValueError
        with pytest.raises(ValueError, match="Invalid cell type provided"):
            cell_response.plot_firing_rate_time(
                window_length=10, show=False, colors={"bad_cell_type": "#daf7a6"}
            )

        # A single axis cannot hold multiple cell types
        _, ax = plt.subplots(1, 1)
        with pytest.raises(
            ValueError, match="ax and cell_types must have the same len"
        ):
            cell_response.plot_firing_rate_time(window_length=10, ax=ax, show=False)

        # An array of axes must match the number of cell types
        _, axes = plt.subplots(2, 1)
        with pytest.raises(
            ValueError, match="ax and cell_types must have the same len"
        ):
            cell_response.plot_firing_rate_time(window_length=10, ax=axes, show=False)

    def test_firing_rate_time_cell_types_axes_ticks(self, fix_use_cached_sims):
        """Plotting selected cell types, onto existing axes, with custom ticks"""
        net, _, _, _ = fix_use_cached_sims
        cell_response = net.cell_response

        def _get_labels(axes):
            return [
                line.get_label() for ax in axes for line in ax.get_legend().get_lines()
            ]

        # A single cell type, given as a str, can be plotted onto a single axis
        _, ax = plt.subplots(1, 1)
        axes = cell_response.plot_firing_rate_time(
            window_length=10, cell_types="L2_pyramidal", ax=ax, show=False
        )
        assert axes[0] is ax
        assert _get_labels(axes) == ["L2_pyramidal"]

        # A list of cell types gets one new subplot per cell type, in the given order
        cell_types = ["L5_pyramidal", "L2_pyramidal"]
        axes = cell_response.plot_firing_rate_time(
            window_length=10, cell_types=cell_types, show=False
        )
        assert _get_labels(axes) == cell_types

        # A 2D grid of axes must be flattened before it can be plotted onto
        _, axes_grid = plt.subplots(2, 2)
        with pytest.raises(ValueError, match=r"Use ax\.flatten\(\)"):
            cell_response.plot_firing_rate_time(
                window_length=10, ax=axes_grid, show=False
            )
        axes = cell_response.plot_firing_rate_time(
            window_length=10, ax=axes_grid.flatten(), show=False
        )
        assert _get_labels(axes) == cell_response._cell_type_names

        # Custom ticks are applied to every subplot
        xticks, yticks = [0.0, 50.0, 100.0], [0.0, 10.0, 20.0]
        axes = cell_response.plot_firing_rate_time(
            window_length=10, xticks=xticks, yticks=yticks, show=False
        )
        for ax in axes:
            assert_allclose(ax.get_xticks(), xticks)
            assert_allclose(ax.get_yticks(), yticks)

    def test_default_colors_without_metadata(self):
        """Without cell type metadata, colors come from the matplotlib color cycle"""
        cell_types = ["L2_pyramidal", "L5_pyramidal"]
        cell_response = CellResponse(
            cell_type_names=cell_types,
            spike_times=[[2.0, 8.0]],
            spike_gids=[[1, 5]],
            spike_types=[cell_types],
            times=np.arange(0.0, 20.0, 0.1),
        )
        color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        expected_colors = [
            matplotlib.colors.to_hex(color) for color in color_cycle[: len(cell_types)]
        ]

        fig = cell_response.plot_spikes_raster(show=False)
        colors = [
            matplotlib.colors.to_hex(line.get_color())
            for line in fig.axes[0].legend_.get_lines()
        ]
        assert colors == expected_colors

        axes = cell_response.plot_firing_rate_time(window_length=2.0, show=False)
        colors = [
            matplotlib.colors.to_hex(line.get_color())
            for ax in axes
            for line in ax.get_legend().get_lines()
        ]
        assert colors == expected_colors

    # For the below, we only use the "yes_spikes" variant, since if there are no spikes
    # but someone is trying to overlay dipoles, then our logic for scaling the dipoles
    # to fit breaks down.
    @pytest.mark.parametrize(
        "fix_use_cached_sims",
        [
            ("fix_net_neymotin_2020", "yes_spikes"),
            ("fix_net_duecker_ET", "yes_spikes"),
        ],
        ids=lambda param: f"{param[0]}-{param[1]}",
        indirect=True,
    )
    def test_spikes_raster_dipole_overlay(self, fix_use_cached_sims):
        net, dpls, _, _ = fix_use_cached_sims

        # Missing dipole argument raises error
        # --------------------------------------------------
        with pytest.raises(ValueError, match="Dipole object must be provided"):
            net.cell_response.plot_spikes_raster(
                overlay_dipoles=True,
                dpl=None,
            )

        # Confirm dipoles are scaled correctly
        # --------------------------------------------------
        # Get initial y-axis ticks for raster plot without dipole
        fig = net.cell_response.plot_spikes_raster()
        initial_raster_yrange = fig.axes[0].get_yticks()

        # Get initial y-axis range, including a small allowance for a single
        # increment expansion on either end of the axis
        increment = abs(initial_raster_yrange[1] - initial_raster_yrange[0])
        initial_raster_yrange = (
            abs(max(initial_raster_yrange) - min(initial_raster_yrange)) + increment * 2
        )

        # Ensure dipoles are initially out of the bounds of the raster plot
        for dipole in dpls:
            for layer in ["L2", "L5"]:
                dipole.data[layer] = dipole.data[layer] * initial_raster_yrange

        # Get y-axis range of raster plot with overlaid dipoles
        fig = net.cell_response.plot_spikes_raster(
            overlay_dipoles=True,
            dpl=dpls,
        )
        updated_raster_yrange = fig.axes[0].get_yticks()
        updated_raster_yrange = abs(
            max(updated_raster_yrange) - min(updated_raster_yrange)
        )

        assert updated_raster_yrange <= initial_raster_yrange

    def test_spikes_raster_ylim(self):
        """Raster y-axis spans the network gids, or the gids that spiked."""

        # generate some spike times for some example cells
        gid_ranges = {
            "L2_basket": range(0, 5),
            "L2_pyramidal": range(5, 15),
            "L5_basket": range(15, 20),
            "L5_pyramidal": range(20, 29),
        }

        times = np.linspace(0, 100, 101)

        # Hard-coded spikes, with the cell type associated with largest gids silent
        spike_times, spike_gids, spike_types = [], [], []
        for cell_type in ["L2_basket", "L2_pyramidal", "L5_basket"]:
            for gid in gid_ranges[cell_type]:
                spike_times.append(10.0 + gid)
                spike_gids.append(gid)
                spike_types.append(cell_type)

        # create cell_response object
        cell_response = CellResponse(
            cell_type_names=list(gid_ranges.keys()),
            spike_times=[spike_times],
            spike_gids=[spike_gids],
            spike_types=[spike_types],
            times=times,
        )

        marker_size = 1.0

        # case 1: no defined gid_ranges, y-axis ends at largest gid + marker_size
        fig = cell_response.plot_spikes_raster(show=False, marker_size=marker_size)
        assert fig.axes[0].get_ylim() == pytest.approx(
            (max(spike_gids) + marker_size, 0)
        )

        # case 2: gid_ranges added as input, y-axis spans largest gid + marker size
        fig = cell_response.plot_spikes_raster(
            show=False, marker_size=marker_size, gid_ranges=gid_ranges
        )
        assert fig.axes[0].get_ylim() == pytest.approx(
            (max(gid_ranges["L5_pyramidal"]) + marker_size, 0)
        )

        # case 3: plotting a subset of cell types spans the gids of those types only
        fig = cell_response.plot_spikes_raster(
            show=False,
            marker_size=marker_size,
            gid_ranges=gid_ranges,
            cell_types=["L2_basket", "L2_pyramidal"],
        )
        assert fig.axes[0].get_ylim() == pytest.approx(
            (
                max(gid_ranges["L2_pyramidal"]) + marker_size,
                min(gid_ranges["L2_basket"]),
            )
        )

        # case 4: same as case 3, except for a cell type that is silent
        with pytest.warns(UserWarning, match="No spikes found"):
            fig = cell_response.plot_spikes_raster(
                show=False,
                marker_size=marker_size,
                gid_ranges=gid_ranges,
                cell_types=["L5_pyramidal"],
            )
        assert fig.axes[0].get_ylim() == pytest.approx(
            (
                max(gid_ranges["L5_pyramidal"]) + marker_size,
                min(gid_ranges["L5_pyramidal"]),
            )
        )

        # case 5: test that overlay dipoles works correctly with gid_ranges
        # This test was written by Claude Opus 5.5, but Austin read it and it seems good.
        l2_data = np.sin(2 * np.pi * times / 50)
        l5_data = 2 * np.cos(2 * np.pi * times / 50)
        dpl = Dipole(times, np.column_stack([l2_data + l5_data, l2_data, l5_data]))

        def plot_dipole_lines(**kwargs):
            fig = cell_response.plot_spikes_raster(
                show=False, overlay_dipoles=True, dpl=dpl, **kwargs
            )
            lines = {line.get_label(): line for line in fig.axes[0].get_lines()}
            return fig.axes[0], lines["L2 Dipole"], lines["L5 Dipole"]

        ax, l2_line, l5_line = plot_dipole_lines(gid_ranges=gid_ranges)
        float_tol = 1e-8  # Managing y-data floating point precision

        # Each dipole is overlaid on the rows of its own layer's cells, which for
        # L5 includes the silent L5 pyramidal cells
        l2_gids = [*gid_ranges["L2_basket"], *gid_ranges["L2_pyramidal"]]
        l5_gids = [*gid_ranges["L5_basket"], *gid_ranges["L5_pyramidal"]]
        for line, gids in [(l2_line, l2_gids), (l5_line, l5_gids)]:
            y_data = line.get_ydata()
            assert (min(gids) - float_tol) <= np.mean(y_data) <= (max(gids) + float_tol)
            assert (min(gid_ranges["L2_basket"]) - float_tol) <= y_data.min()
            assert y_data.max() <= (max(gid_ranges["L5_pyramidal"]) + float_tol)
            assert (min(gids) - float_tol) <= y_data.min()
            assert y_data.max() <= (max(gids) + float_tol)

        # Both dipoles are drawn within the visible y-axis
        ylim_low, ylim_high = sorted(ax.get_ylim())
        for line in (l2_line, l5_line):
            assert (ylim_low - float_tol) <= line.get_ydata().min()
            assert line.get_ydata().max() <= (ylim_high + float_tol)

        # Without gid_ranges, the raster ends at the largest gid that spiked, so the
        # L5 dipole is placed higher up (at smaller gids) than with gid_ranges
        # Note that due to y-axis inversion, "higher up" is due to a lower mean y position
        # hence we test that y position of `l5_line_no_ranges` is *less than* `l5_line`
        _, _, l5_line_no_ranges = plot_dipole_lines()
        assert (np.mean(l5_line_no_ranges.get_ydata()) - float_tol) < np.mean(
            l5_line.get_ydata()
        )

    # smoke test for raster plot input arguments
    def test_spikes_raster_input_args(self, fix_use_cached_sims):
        net, _, _, _ = fix_use_cached_sims
        net.cell_response.plot_spikes_raster(xticks=np.arange(5), yticks=np.arange(5))
        net.cell_response.plot_spikes_raster(xticks=[1, 2, 3], yticks=[1, 2, 3])
        net.cell_response.plot_spikes_raster(
            xlabel="time", ylabel="cells ID", title="spikes raster"
        )
        with pytest.raises(ValueError, match="Invalid cell types provided"):
            net.cell_response.plot_spikes_raster(
                cell_types=["bad_cell_type"], show=False
            )

    def test_spikes_from_read_spikes(self, fix_use_cached_sims):
        """Test hist and raster plots on a CellResponse loaded via read_spikes"""
        net, dpls, net_customizations, _ = fix_use_cached_sims
        inh_name_suffix = net_customizations["inh_name_suffix"]
        cell_type_names = [
            f"L2_{inh_name_suffix}",
            "L2_pyramidal",
            f"L5_{inh_name_suffix}",
            "L5_pyramidal",
        ]
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            net.cell_response.write(
                op.join(tmp_dir_name, f"spk_{net._model_variant}_%d.txt")
            )
            # This is left using op instead of Path due to the inherent globbing already
            # present in read_spikes
            cell_response = read_spikes(op.join(tmp_dir_name, "spk_*.txt"))

        for trial_idx, trial_spike_types in enumerate(cell_response.spike_types):
            n_cell_spikes = sum(
                1 for spike_type in trial_spike_types if spike_type in cell_type_names
            )
            n_drive_spikes = sum(
                1
                for spike_type in trial_spike_types
                if spike_type not in cell_type_names
            )

            # By default, if any drive (input) spike types are present, the
            # histogram plots only those, not the real cell spikes
            fig_hist = cell_response.plot_spikes_hist(trial_idx=trial_idx, show=False)
            n_plotted_hist = sum(
                patch.get_height() for ax in fig_hist.axes for patch in ax.patches
            )
            assert n_plotted_hist == n_drive_spikes, (
                f"Trial {trial_idx}: expected {n_drive_spikes} spikes plotted in "
                f"histogram, got {n_plotted_hist}"
            )

            # By default, the raster plots the real cell spikes, not drive spikes.
            n_expected_raster = n_cell_spikes
            fig_raster = cell_response.plot_spikes_raster(
                trial_idx=trial_idx, show=False
            )
            n_plotted_raster = sum(
                len(collection.get_positions())
                for collection in fig_raster.axes[0].collections
            )
            assert n_plotted_raster == n_expected_raster, (
                f"Trial {trial_idx}: expected {n_expected_raster} spikes plotted in "
                f"raster, got {n_plotted_raster}"
            )

            fig_raster_overlay = cell_response.plot_spikes_raster(
                trial_idx=trial_idx,
                show=False,
                overlay_dipoles=True,
                dpl=dpls[trial_idx],
            )
            n_plotted_raster_overlay = sum(
                len(collection.get_positions())
                for collection in fig_raster_overlay.axes[0].collections
            )
            assert n_plotted_raster_overlay == n_expected_raster, (
                f"Trial {trial_idx}: expected {n_expected_raster} spikes plotted in "
                f"raster, got {n_plotted_raster_overlay}"
            )

    def test_spikes_hist_default(self, fix_use_cached_sims):
        """Test basic spike histogram plotting."""
        net, _, _, _ = fix_use_cached_sims
        net.cell_response.plot_spikes_hist()

    def test_spikes_hist_trial_idx(self, fix_use_cached_sims):
        """Test spike histogram with different trial arguments."""
        net, _, _, _ = fix_use_cached_sims

        with pytest.raises(TypeError, match="trial_idx must be an instance of"):
            net.cell_response.plot_spikes_hist(trial_idx="blah")
        net.cell_response.plot_spikes_hist(trial_idx=0, show=False)
        net.cell_response.plot_spikes_hist(trial_idx=[0, 1], show=False)

    def test_spikes_hist_color(self, fix_use_cached_sims):
        """Test spike histogram with different color arguments."""
        net, _, net_customizations, _ = fix_use_cached_sims
        # A color dict must define a color for every drive in the cached
        # simulation. These correspond to the drive names used in
        # `conftest.py::_base_simulation_cached`:
        drive_colors = {
            net_customizations["drive_names_map"]["evprox1"]: "b",
            "beta_prox": "r",
            "beta_dist": "g",
            "poisson": "k",
        }

        net.cell_response.plot_spikes_hist(color="r")
        net.cell_response.plot_spikes_hist(color=["C0", "C1"])
        net.cell_response.plot_spikes_hist(color=drive_colors)
        net.cell_response.plot_spikes_hist(
            spike_types={"group1": ["beta_prox", "beta_dist"]}, color={"group1": "r"}
        )
        net.cell_response.plot_spikes_hist(
            spike_types={"group1": ["beta"]}, color={"group1": "r"}
        )

        with pytest.raises(TypeError, match="color must be an instance of"):
            net.cell_response.plot_spikes_hist(color=123)
        with pytest.raises(ValueError):
            net.cell_response.plot_spikes_hist(color="z")
        with pytest.raises(ValueError):
            net.cell_response.plot_spikes_hist(color={**drive_colors, "beta_prox": "z"})
        with pytest.raises(TypeError, match="Dictionary values of color must"):
            net.cell_response.plot_spikes_hist(color={**drive_colors, "beta_prox": 123})
        with pytest.raises(ValueError, match="'beta_dist' must be"):
            net.cell_response.plot_spikes_hist(
                color={
                    drive: color
                    for drive, color in drive_colors.items()
                    if drive != "beta_dist"
                }
            )

    def test_spikes_hist_invert_spike_types(self, fix_use_cached_sims):
        """Test spike histogram with different invert_spike_types arguments."""
        net, _, _, _ = fix_use_cached_sims

        def _check_inverted_spike_axes(fig):
            # check that there are 2 y axes
            assert len(fig.axes) == 2

            # check for equivalency of both y axes
            y1 = fig.axes[0]
            y2 = fig.axes[1]

            y1_max = max(y1.get_ylim())
            y2_max = max(y2.get_ylim())

            assert y1_max == y2_max

            # check that data are plotted
            assert y1_max > 1

        # str input
        fig = net.cell_response.plot_spikes_hist(
            spike_types=["beta_prox", "beta_dist"],
            invert_spike_types="beta_prox",
            show=False,
        )
        _check_inverted_spike_axes(fig)

        # single-element list input
        fig = net.cell_response.plot_spikes_hist(
            spike_types=["beta_prox", "beta_dist"],
            invert_spike_types=["beta_prox"],
            show=False,
        )
        _check_inverted_spike_axes(fig)

        # test case where all inputs are flipped
        fig = net.cell_response.plot_spikes_hist(
            spike_types=["beta_prox", "beta_dist"],
            invert_spike_types=["beta_prox", "beta_dist"],
            show=False,
        )
        _check_inverted_spike_axes(fig)


def _fake_click(fig, ax, point, button=1):
    """Fake a click at a point within axes."""
    x, y = ax.transData.transform_point(point)
    button_press_event = backend_bases.MouseEvent(
        name="button_press_event", canvas=fig.canvas, x=x, y=y, button=button
    )
    fig.canvas.callbacks.process("button_press_event", button_press_event)


@pytest.mark.parametrize(
    "fix_net_model", ["fix_net_neymotin_2020", "fix_net_duecker_ET"]
)
def test_network_visualization(fix_net_model, request):
    """Test network visualisations."""
    net_model = request.getfixturevalue(fix_net_model)
    net, net_customizations = net_model(reduced=True)
    inh_name_suffix = net_customizations["inh_name_suffix"]
    plot_cells(net)
    ax = net.cell_types["L2_pyramidal"]["cell_object"].plot_morphology()
    assert len(ax.lines) == 8

    conn_idx = 0
    plot_connectivity_matrix(net, conn_idx, show=False)
    with pytest.raises(TypeError, match="net must be an instance of"):
        plot_connectivity_matrix("blah", conn_idx, show_weight=False)

    with pytest.raises(TypeError, match="conn_idx must be an instance of"):
        plot_connectivity_matrix(net, "blah", show_weight=False)

    with pytest.raises(TypeError, match="show_weight must be an instance of"):
        plot_connectivity_matrix(net, conn_idx, show_weight="blah")

    src_gid = 5
    plot_cell_connectivity(net, conn_idx, src_gid, show=False)
    with pytest.raises(TypeError, match="net must be an instance of"):
        plot_cell_connectivity("blah", conn_idx, src_gid=src_gid)

    with pytest.raises(TypeError, match="conn_idx must be an instance of"):
        plot_cell_connectivity(net, "blah", src_gid)

    with pytest.raises(TypeError, match="src_gid must be an instance of"):
        plot_cell_connectivity(net, conn_idx, src_gid="blah")

    with pytest.raises(ValueError, match="src_gid -1 not a valid cell ID"):
        plot_cell_connectivity(net, conn_idx, src_gid=-1)

    # Test morphology plotting
    for cell_type in net.cell_types.values():
        cell_type["cell_object"].plot_morphology()
        cell_type["cell_object"].plot_morphology(color="r")

        # FIX: Access sections through the cell object
        sections = list(cell_type["cell_object"].sections.keys())
        section_color = {sect_name: f"C{idx}" for idx, sect_name in enumerate(sections)}
        cell_type["cell_object"].plot_morphology(color=section_color)

    cell_type = net.cell_types[f"L2_{inh_name_suffix}"]
    with pytest.raises(ValueError):
        cell_type["cell_object"].plot_morphology(color="z")
    with pytest.raises(ValueError):
        cell_type["cell_object"].plot_morphology(color={"soma": "z"})
    with pytest.raises(TypeError, match="color must be"):
        cell_type["cell_object"].plot_morphology(color=123)

    # test for invalid Axes object to plot_cells
    fig, axes = plt.subplots(1, 1)
    with pytest.raises(
        TypeError, match="'ax' to be an instance of Axes3D, but got Axes"
    ):
        plot_cells(net, ax=axes, show=False)

    # Test that colors input works for valid cell types, and does not for invalid cell
    # types
    plot_cells(net, show=False, colors={"L2_pyramidal": "y"})
    with pytest.raises(ValueError, match="does not exist in given Network"):
        plot_cells(net, show=False, colors={"L3333_pyrdamial": "b"})
    # Test that markers input works for valid cell types, and does not for invalid cell
    # types
    plot_cells(net, show=False, markers={"L2_pyramidal": "+"})
    with pytest.raises(ValueError, match="does not exist in given Network"):
        plot_cells(net, show=False, markers={"L3333_pyrdamial": "x"})

    cell_type["cell_object"].plot_morphology(pos=(1.0, 2.0, 3.0))
    with pytest.raises(TypeError, match="pos must be"):
        cell_type["cell_object"].plot_morphology(pos=123)
    with pytest.raises(ValueError, match="pos must be a tuple of 3 elements"):
        cell_type["cell_object"].plot_morphology(pos=(1, 2, 3, 4))
    with pytest.raises(TypeError, match="pos\\[idx\\] must be"):
        cell_type["cell_object"].plot_morphology(pos=(1, "2", 3))

    plt.close("all")

    # test interactive clicking updates the position of src_cell in plot
    del net.connectivity[-1]
    conn_idx = len(net.connectivity) - 1
    net.add_connection(
        net.gid_ranges["L2_pyramidal"][::2],
        f"L5_{inh_name_suffix}",
        "soma",
        "ampa",
        0.00025,
        1.0,
        lamtha=3.0,
        probability=0.8,
    )
    fig = plot_cell_connectivity(net, conn_idx, show=False)
    ax_src, ax_target, _ = fig.axes

    pos = net.pos_dict["L2_pyramidal"][2]
    _fake_click(fig, ax_src, [pos[0], pos[1]])
    pos_in_plot = ax_target.collections[2].get_offsets().data[0]
    assert_allclose(pos[:2], pos_in_plot)


def test_plot_cells_default_markers(fix_net_neymotin_2020):
    """Test that plot_cells chooses each cell type's marker from its morpho_type."""
    net, _ = fix_net_neymotin_2020(reduced=True)

    def _marker_vertices(fig, cell_type):
        (collection,) = [
            coll for coll in fig.axes[0].collections if coll.get_label() == cell_type
        ]
        return collection.get_paths()[0].vertices

    triangles = _marker_vertices(
        plot_cells(net, show=False, markers={"L2_pyramidal": "^"}), "L2_pyramidal"
    )
    circles = _marker_vertices(
        plot_cells(net, show=False, markers={"L2_pyramidal": "o"}), "L2_pyramidal"
    )

    # pyramidal cells are plotted as triangles by default
    default = _marker_vertices(plot_cells(net, show=False), "L2_pyramidal")
    assert np.array_equal(default, triangles)

    # a cell type without a morpho_type is plotted as circles
    metadata = net.cell_types["L2_pyramidal"]["cell_metadata"]
    net.cell_types["L2_pyramidal"]["cell_metadata"] = {
        key: val for key, val in metadata.items() if key != "morpho_type"
    }
    fallback = _marker_vertices(plot_cells(net, show=False), "L2_pyramidal")
    assert np.array_equal(fallback, circles)


@pytest.mark.parametrize(
    "fix_net_model", ["fix_net_neymotin_2020", "fix_net_duecker_ET"]
)
def test_drive_strength(fix_net_model, request):
    """Adds empty external drives to check there strength across each cell types"""
    net_model = request.getfixturevalue(fix_net_model)
    net, net_customizations = net_model(reduced=True)
    inh_name_suffix = net_customizations["inh_name_suffix"]

    weights_ampa = {
        "L2_pyramidal": 0.0,
        "L5_pyramidal": 0.0,
        f"L2_{inh_name_suffix}": 0.0,
    }
    synaptic_delays = {
        "L2_pyramidal": 0.0,
        "L5_pyramidal": 0.0,
        f"L2_{inh_name_suffix}": 0.0,
    }
    rate_constant = {
        "L2_pyramidal": 140.0,
        "L5_pyramidal": 40.0,
        f"L2_{inh_name_suffix}": 100.0,
    }

    net.add_poisson_drive(
        "poisson",
        rate_constant=rate_constant,
        weights_ampa=weights_ampa,
        location="proximal",
        synaptic_delays=synaptic_delays,
        event_seed=1349,
    )

    net.add_bursty_drive(
        "beta_dist",
        tstart=0.0,
        burst_rate=25,
        burst_std=5,
        numspikes=1,
        spike_isi=0,
        n_drive_cells=11,
        location="distal",
        weights_ampa=weights_ampa,
        synaptic_delays=synaptic_delays,
        event_seed=14,
    )

    figure = plot_drive_strength(net)

    assert isinstance(figure, plt.Figure)
    assert len(figure.axes) > 0  # if there are any axes in the figure

    any_plot = any(ax.lines or ax.patches or ax.images for ax in figure.axes)
    assert any_plot  # At least one axis contains graphical elements


def test_network_plotter_init(fix_net_neymotin_2020):
    """Test init keywords of NetworkPlotter class."""
    net, _ = fix_net_neymotin_2020(reduced=True)
    # test NetworkPlotter class
    args = [
        "xlim",
        "ylim",
        "zlim",
        "elev",
        "azim",
        "vmin",
        "vmax",
        "trial_idx",
        "time_idx",
        "colorbar",
    ]
    for arg in args:
        with pytest.raises(TypeError, match=f"{arg} must be"):
            net_plot = NetworkPlotter(net, **{arg: "blah"})

    net_plot = NetworkPlotter(net)

    assert net_plot.vsec_array.shape == (159, 1)
    assert net_plot.color_array.shape == (159, 1, 4)
    assert net_plot._vsec_recorded is False


def test_network_plotter_simulation(fix_net_neymotin_2020):
    """Test NetworkPlotter class simulation warnings."""
    net, _ = fix_net_neymotin_2020(reduced=True)
    net_plot = NetworkPlotter(net)
    # Errors if vsec isn't recorded
    with pytest.raises(RuntimeError, match="Network must be simulated"):
        net_plot.export_movie("demo.gif", dpi=200)

    # Errors if vsec isn't recorded with record_vsec='all'
    _ = simulate_dipole(net, dt=0.5, tstop=40, record_vsec="soma")
    net_plot = NetworkPlotter(net)

    assert net_plot.vsec_array.shape == (159, 1)
    assert net_plot.color_array.shape == (159, 1, 4)
    assert net_plot._vsec_recorded is False

    with pytest.raises(RuntimeError, match="Network must be simulated"):
        net_plot.export_movie("demo.gif", dpi=200)

    net, _ = fix_net_neymotin_2020(reduced=True)
    _ = simulate_dipole(net, dt=0.5, tstop=40, record_vsec="all", n_trials=2)
    net_plot = NetworkPlotter(net)
    # setter/getter test for time_idx and trial_idx
    net_plot.time_idx = 5
    assert net_plot.time_idx == 5
    net_plot.trial_idx = 1
    assert net_plot.trial_idx == 1

    assert net_plot.vsec_array.shape == (159, 81)
    assert net_plot.color_array.shape == (159, 81, 4)
    assert net_plot._vsec_recorded is True
    assert isinstance(net_plot._cbar, Colorbar)


def test_network_plotter_setter(fix_net_neymotin_2020):
    """Test NetworkPlotter class setters and getters."""
    net, _ = fix_net_neymotin_2020(reduced=True)
    net_plot = NetworkPlotter(net)
    # Type check errors
    args = [
        "xlim",
        "ylim",
        "zlim",
        "elev",
        "azim",
        "vmin",
        "vmax",
        "trial_idx",
        "time_idx",
        "colorbar",
    ]
    for arg in args:
        with pytest.raises(TypeError, match=f"{arg} must be"):
            setattr(net_plot, arg, "blah")

    # Check that the setters and getters work
    arg_dict = {
        "xlim": (-100, 100),
        "ylim": (-100, 100),
        "zlim": (-100, 100),
        "elev": 10,
        "azim": 10,
        "vmin": 0,
        "vmax": 100,
        "bgcolor": "white",
        "voltage_colormap": "jet",
        "colorbar": False,
    }
    for arg, val in arg_dict.items():
        setattr(net_plot, arg, val)
        assert getattr(net_plot, arg) == val

    assert net_plot._cbar is None
    assert net_plot.fig.get_facecolor() == (1.0, 1.0, 1.0, 1.0)

    # time_idx setter should raise an error if network is not simulated
    with pytest.raises(RuntimeError, match="Network must be simulated"):
        net_plot.time_idx = 5

    with pytest.raises(RuntimeError, match="Network must be simulated"):
        net_plot.trial_idx = 1


def test_network_plotter_export(tmp_path, fix_net_neymotin_2020):
    """Test NetworkPlotter class export methods."""
    net, _ = fix_net_neymotin_2020(reduced=True)
    _ = simulate_dipole(net, dt=0.5, tstop=40, n_trials=1, record_vsec="all")
    net_plot = NetworkPlotter(net)

    # Check no file is already written
    path_out = tmp_path / "demo.gif"
    assert not path_out.is_file()

    # Test animation export and voltage plotting
    net_plot.export_movie(path_out, dpi=200, decim=100, writer="pillow")

    assert path_out.is_file()
