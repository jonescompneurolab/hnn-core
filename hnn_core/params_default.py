"""Master list of changeable params."""

# Authors: Mainak Jas <mjas@mgh.harvard.edu>
#          Sam Neymotin <samnemo@gmail.com>


def get_params_default(nprox=2, ndist=1):
    """Note that nearly all start times are set BEYOND tstop for this file
    Most values here are set to whatever default value
    inactivates them, such as 0 for conductance
    prng seed values are also set to 0 (non-random)
    flat file of default values
    will most often be overwritten
    """
    # set default params
    p = {
        "sim_prefix": "default",
        # simulation end time (ms)
        "tstop": 250.0,
        # numbers of cells making up the pyramidal grids
        "N_pyr_x": 1,
        "N_pyr_y": 1,
        # amplitudes of individual Gaussian random inputs to L2Pyr and L5Pyr
        # L2 Basket params
        "L2Basket_Gauss_A_weight": 0.0,
        "L2Basket_Gauss_mu": 2000.0,
        "L2Basket_Gauss_sigma": 3.6,
        "L2Basket_Pois_A_weight_ampa": 0.0,
        "L2Basket_Pois_A_weight_nmda": 0.0,
        "L2Basket_Pois_lamtha": 0.0,
        # L2 Pyr params
        "L2Pyr_Gauss_A_weight": 0.0,
        "L2Pyr_Gauss_mu": 2000.0,
        "L2Pyr_Gauss_sigma": 3.6,
        "L2Pyr_Pois_A_weight_ampa": 0.0,
        "L2Pyr_Pois_A_weight_nmda": 0.0,
        "L2Pyr_Pois_lamtha": 0.0,
        # L5 Pyr params
        "L5Pyr_Gauss_A_weight": 0.0,
        "L5Pyr_Gauss_mu": 2000.0,
        "L5Pyr_Gauss_sigma": 4.8,
        "L5Pyr_Pois_A_weight_ampa": 0.0,
        "L5Pyr_Pois_A_weight_nmda": 0.0,
        "L5Pyr_Pois_lamtha": 0.0,
        # L5 Basket params
        "L5Basket_Gauss_A_weight": 0.0,
        "L5Basket_Gauss_mu": 2000.0,
        "L5Basket_Gauss_sigma": 2.0,
        "L5Basket_Pois_A_weight_ampa": 0.0,
        "L5Basket_Pois_A_weight_nmda": 0.0,
        "L5Basket_Pois_lamtha": 0.0,
        # maximal conductances for all synapses
        # max conductances TO L2Pyrs
        "gbar_L2Pyr_L2Pyr_ampa": 0.0,
        "gbar_L2Pyr_L2Pyr_nmda": 0.0,
        "gbar_L2Basket_L2Pyr_gabaa": 0.0,
        "gbar_L2Basket_L2Pyr_gabab": 0.0,
        # max conductances TO L2Baskets
        "gbar_L2Pyr_L2Basket": 0.0,
        "gbar_L2Basket_L2Basket": 0.0,
        # max conductances TO L5Pyr
        "gbar_L5Pyr_L5Pyr_ampa": 0.0,
        "gbar_L5Pyr_L5Pyr_nmda": 0.0,
        "gbar_L2Pyr_L5Pyr": 0.0,
        "gbar_L2Basket_L5Pyr": 0.0,
        "gbar_L5Basket_L5Pyr_gabaa": 0.0,
        "gbar_L5Basket_L5Pyr_gabab": 0.0,
        # max conductances TO L5Baskets
        "gbar_L5Basket_L5Basket": 0.0,
        "gbar_L5Pyr_L5Basket": 0.0,
        "gbar_L2Pyr_L5Basket": 0.0,
        # Ongoing proximal alpha rhythm
        "distribution_prox": "normal",
        "t0_input_prox": 1000.0,
        "tstop_input_prox": 250.0,
        "f_input_prox": 10.0,
        "f_stdev_prox": 20.0,
        "events_per_cycle_prox": 2,
        "repeats_prox": 10,
        "t0_input_stdev_prox": 0.0,
        # Ongoing distal alpha rhythm
        "distribution_dist": "normal",
        "t0_input_dist": 1000.0,
        "tstop_input_dist": 250.0,
        "f_input_dist": 10.0,
        "f_stdev_dist": 20.0,
        "events_per_cycle_dist": 2,
        "repeats_dist": 10,
        "t0_input_stdev_dist": 0.0,
        # thalamic input amplitudes and delays
        "input_prox_A_weight_L2Pyr_ampa": 0.0,
        "input_prox_A_weight_L2Pyr_nmda": 0.0,
        "input_prox_A_weight_L5Pyr_ampa": 0.0,
        "input_prox_A_weight_L5Pyr_nmda": 0.0,
        "input_prox_A_weight_L2Basket_ampa": 0.0,
        "input_prox_A_weight_L2Basket_nmda": 0.0,
        "input_prox_A_weight_L5Basket_ampa": 0.0,
        "input_prox_A_weight_L5Basket_nmda": 0.0,
        "input_prox_A_delay_L2": 0.1,
        "input_prox_A_delay_L5": 1.0,
        # current values, not sure where these distal values come from, need to
        # check
        "input_dist_A_weight_L2Pyr_ampa": 0.0,
        "input_dist_A_weight_L2Pyr_nmda": 0.0,
        "input_dist_A_weight_L5Pyr_ampa": 0.0,
        "input_dist_A_weight_L5Pyr_nmda": 0.0,
        "input_dist_A_weight_L2Basket_ampa": 0.0,
        "input_dist_A_weight_L2Basket_nmda": 0.0,
        "input_dist_A_delay_L2": 5.0,
        "input_dist_A_delay_L5": 5.0,
        # times and stdevs for evoked responses
        "dt_evprox0_evdist": -1,  # not used in GUI
        "dt_evprox0_evprox1": -1,  # not used in GUI
        # whether evoked inputs arrive at same time to all cells
        "sync_evinput": 1,
        # increment (ms) for avg evoked input start (for trial n, avg start
        # time is n * evinputinc
        "inc_evinput": 0.0,
        # analysis
        "save_spec_data": 0,
        "f_max_spec": 40.0,
        "spec_cmap": "jet",  # only used in GUI
        "dipole_scalefctr": 30e3,  # scale factor for dipole - default at 30e3
        # based on scaling needed to match model ongoing rhythms from
        # jones 2009 - for ERPs can use 300
        # for ongoing rhythms + ERPs ... use ... ?
        # window for smoothing (box filter) - 15 ms from jones 2009; shorten
        "dipole_smooth_win": 15.0,
        # in case want to look at higher frequency activity
        "save_figs": 0,
        "save_dpl": 0,  # whether to write dipole output to a file
        "record_vsoma": 0,  # whether to record somatic voltages
        "record_isoma": 0,  # whether to record somatic currents
        "record_vsec": 0,  # whether to record voltages
        "record_isec": 0,  # whether to record currents
        "record_ca": 0,  # whether to record calcium concentration
        # numerics
        # N_trials of 1 means that seed is set by rank
        "N_trials": 1,
        # prng_state is a string for a filename containing the
        # random state one wants to use
        # prng seed cores are the base integer seed for the specific
        # prng object for a specific random number stream
        # 'prng_state': None,
        "prng_seedcore_input_prox": 0,
        "prng_seedcore_input_dist": 0,
        "prng_seedcore_extpois": 0,
        "prng_seedcore_extgauss": 0,
        # default end time for pois inputs
        "t0_pois": 0.0,
        "T_pois": -1,
        "dt": 0.025,
        "celsius": 37.0,
        "threshold": 0.0,  # firing threshold
    }

    # grab cell-specific params and update p accordingly
    p_L2Pyr = get_L2Pyr_params_default()
    p_L5Pyr = get_L5Pyr_params_default()
    p.update(p_L2Pyr)
    p.update(p_L5Pyr)

    # get evoked params and update p accordingly
    p_ev_prox = get_ev_params_default(nprox, True)
    p_ev_dist = get_ev_params_default(ndist, False)
    p.update(p_ev_prox)
    p.update(p_ev_dist)

    return p


# return dict with default params (empty) for evoked inputs;
# n is number of evoked inputs
# isprox == True iff proximal (otherwise distal)


def get_ev_params_default(n, isprox):
    dout = {}  # OrderedDict()
    if isprox:
        pref = "evprox"
    else:
        pref = "evdist"
    lty = ["L2Pyr", "L5Pyr", "L2Basket"]
    if isprox:
        lty.append("L5Basket")
    lsy = ["ampa", "nmda"]  # allow changing both ampa and nmda weights
    for i in range(n):
        tystr = pref + "_" + str(i + 1)  # this string includes input number
        for ty in lty:
            for sy in lsy:
                dout["gbar_" + tystr + "_" + ty + "_" + sy] = 0.0  # feed strength
        dout["t_" + tystr] = 0.0  # times and stdevs for evoked responses
        dout["sigma_t_" + tystr] = 0.0
        # random number generator seed for this input
        dout["prng_seedcore_" + tystr] = 0
        # number of presynaptic spikes (postsynaptic inputs)
        dout["numspikes_" + tystr] = 1
    return dout


def get_L2Pyr_params_default():
    """Returns default params for L2 pyramidal cell."""
    return {
        # Soma
        "L2Pyr_soma_L": 22.1,
        "L2Pyr_soma_diam": 23.4,
        "L2Pyr_soma_cm": 0.6195,
        "L2Pyr_soma_Ra": 200.0,
        # Dendrites
        "L2Pyr_dend_cm": 0.6195,
        "L2Pyr_dend_Ra": 200.0,
        "L2Pyr_apicaltrunk_L": 59.5,
        "L2Pyr_apicaltrunk_diam": 4.25,
        "L2Pyr_apical1_L": 306.0,
        "L2Pyr_apical1_diam": 4.08,
        "L2Pyr_apicaltuft_L": 238.0,
        "L2Pyr_apicaltuft_diam": 3.4,
        "L2Pyr_apicaloblique_L": 340.0,
        "L2Pyr_apicaloblique_diam": 3.91,
        "L2Pyr_basal1_L": 85.0,
        "L2Pyr_basal1_diam": 4.25,
        "L2Pyr_basal2_L": 255.0,
        "L2Pyr_basal2_diam": 2.72,
        "L2Pyr_basal3_L": 255.0,
        "L2Pyr_basal3_diam": 2.72,
        # Synapses
        "L2Pyr_ampa_e": 0.0,
        "L2Pyr_ampa_tau1": 0.5,
        "L2Pyr_ampa_tau2": 5.0,
        "L2Pyr_ampa_mechname": "Exp2Syn",
        "L2Pyr_nmda_e": 0.0,
        "L2Pyr_nmda_tau1": 1.0,
        "L2Pyr_nmda_tau2": 20.0,
        "L2Pyr_nmda_mechname": "Exp2Syn",
        "L2Pyr_gabaa_e": -80.0,
        "L2Pyr_gabaa_tau1": 0.5,
        "L2Pyr_gabaa_tau2": 5.0,
        "L2Pyr_gabaa_mechname": "Exp2Syn",
        "L2Pyr_gabab_e": -80.0,
        "L2Pyr_gabab_tau1": 1.0,
        "L2Pyr_gabab_tau2": 20.0,
        "L2Pyr_gabab_mechname": "Exp2Syn",
        # Biophysics soma
        "L2Pyr_soma_gkbar_hh2": 0.01,
        "L2Pyr_soma_gnabar_hh2": 0.18,
        "L2Pyr_soma_el_hh2": -65.0,
        "L2Pyr_soma_gl_hh2": 4.26e-5,
        "L2Pyr_soma_gbar_km": 250.0,
        # Biophysics dends
        "L2Pyr_dend_gkbar_hh2": 0.01,
        "L2Pyr_dend_gnabar_hh2": 0.15,
        "L2Pyr_dend_el_hh2": -65.0,
        "L2Pyr_dend_gl_hh2": 4.26e-5,
        "L2Pyr_dend_gbar_km": 250.0,
    }


def get_L5Pyr_params_default():
    """Returns default params for L5 pyramidal cell."""
    return {
        # Soma
        "L5Pyr_soma_L": 39.0,
        "L5Pyr_soma_diam": 28.9,
        "L5Pyr_soma_cm": 0.85,
        "L5Pyr_soma_Ra": 200.0,
        # Dendrites
        "L5Pyr_dend_cm": 0.85,
        "L5Pyr_dend_Ra": 200.0,
        "L5Pyr_apicaltrunk_L": 102.0,
        "L5Pyr_apicaltrunk_diam": 10.2,
        "L5Pyr_apical1_L": 680.0,
        "L5Pyr_apical1_diam": 7.48,
        "L5Pyr_apical2_L": 680.0,
        "L5Pyr_apical2_diam": 4.93,
        "L5Pyr_apicaltuft_L": 425.0,
        "L5Pyr_apicaltuft_diam": 3.4,
        "L5Pyr_apicaloblique_L": 255.0,
        "L5Pyr_apicaloblique_diam": 5.1,
        "L5Pyr_basal1_L": 85.0,
        "L5Pyr_basal1_diam": 6.8,
        "L5Pyr_basal2_L": 255.0,
        "L5Pyr_basal2_diam": 8.5,
        "L5Pyr_basal3_L": 255.0,
        "L5Pyr_basal3_diam": 8.5,
        # Synapses
        "L5Pyr_ampa_e": 0.0,
        "L5Pyr_ampa_tau1": 0.5,
        "L5Pyr_ampa_tau2": 5.0,
        "L5Pyr_ampa_mechname": "Exp2Syn",
        "L5Pyr_nmda_e": 0.0,
        "L5Pyr_nmda_tau1": 1.0,
        "L5Pyr_nmda_tau2": 20.0,
        "L5Pyr_nmda_mechname": "Exp2Syn",
        "L5Pyr_gabaa_e": -80.0,
        "L5Pyr_gabaa_tau1": 0.5,
        "L5Pyr_gabaa_tau2": 5.0,
        "L5Pyr_gabaa_mechname": "Exp2Syn",
        "L5Pyr_gabab_e": -80.0,
        "L5Pyr_gabab_tau1": 1.0,
        "L5Pyr_gabab_tau2": 20.0,
        "L5Pyr_gabab_mechname": "Exp2Syn",
        # Biophysics soma
        "L5Pyr_soma_gkbar_hh2": 0.01,
        "L5Pyr_soma_gnabar_hh2": 0.16,
        "L5Pyr_soma_el_hh2": -65.0,
        "L5Pyr_soma_gl_hh2": 4.26e-5,
        "L5Pyr_soma_gbar_ca": 60.0,
        "L5Pyr_soma_taur_cad": 20.0,
        "L5Pyr_soma_gbar_kca": 2e-4,
        "L5Pyr_soma_gbar_km": 200.0,
        "L5Pyr_soma_gbar_cat": 2e-4,
        "L5Pyr_soma_gbar_ar": 1e-6,
        # Biophysics dends
        "L5Pyr_dend_gkbar_hh2": 0.01,
        "L5Pyr_dend_gnabar_hh2": 0.14,
        "L5Pyr_dend_el_hh2": -71.0,
        "L5Pyr_dend_gl_hh2": 4.26e-5,
        "L5Pyr_dend_gbar_ca": 60.0,
        "L5Pyr_dend_taur_cad": 20.0,
        "L5Pyr_dend_gbar_kca": 2e-4,
        "L5Pyr_dend_gbar_km": 200.0,
        "L5Pyr_dend_gbar_cat": 2e-4,
        "L5Pyr_dend_gbar_ar": 1e-6,
    }


def get_L2Pyrhuman_params():
    return {  # Soma
        "L2Pyr_soma_L": 22.1,
        "L2Pyr_soma_diam": 23.4,
        "L2Pyr_soma_cm": 1.5,
        "L2Pyr_soma_Ra": 200.0,
        # Dendrites
        "L2Pyr_dend_cm": 1.5,
        "L2Pyr_dend_Ra": 200.0,
        "L2Pyr_apicaltrunk_L": 59.5,
        "L2Pyr_apicaltrunk_diam": 4.25,
        "L2Pyr_apical1_L": 306.0,
        "L2Pyr_apical1_diam": 4.08,
        "L2Pyr_apicaltuft_L": 238.0,
        "L2Pyr_apicaltuft_diam": 3.4,
        "L2Pyr_apicaloblique_L": 340.0,
        "L2Pyr_apicaloblique_diam": 3.91,
        "L2Pyr_basal1_L": 85.0,
        "L2Pyr_basal1_diam": 4.25,
        "L2Pyr_basal2_L": 255.0,
        "L2Pyr_basal2_diam": 2.72,
        "L2Pyr_basal3_L": 255.0,
        "L2Pyr_basal3_diam": 2.72,
        # Synapses
        "L2Pyr_ampa_e": 0.0,
        "L2Pyr_ampa_tau1": 0.5,
        "L2Pyr_ampa_tau2": 5.0,
        "L2Pyr_ampa_mechname": "Exp2Syn",
        "L2Pyr_nmda_e": 0.0,
<<<<<<< HEAD
        "L2Pyr_nmda_mechname": "NMDA_gao",
=======
        "L2Pyr_nmda_mechname": "NMDA_gao2021",
>>>>>>> 49f210fb ([MRG] Introduce Duecker ET model (revised history) (#1227))
        "L2Pyr_gabaa_e": -80.0,
        "L2Pyr_gabaa_tau1": 0.5,
        "L2Pyr_gabaa_tau2": 5.0,
        "L2Pyr_gabaa_mechname": "Exp2Syn",
        "L2Pyr_gabaa_slow_e": -80.0,
<<<<<<< HEAD
        "L2Pyr_gabaa_slow_tau1": 0.5,
        "L2Pyr_gabaa_slow_tau2": 5.0,
        "L2Pyr_gabaa_slow_mechname": "Exp2Syn",
        "L2Pyr_gabab_mechname": "gabab_destexhe",
=======
        "L2Pyr_gabaa_slow_tau1": 1.5,
        "L2Pyr_gabaa_slow_tau2": 20.0,
        "L2Pyr_gabaa_slow_mechname": "Exp2Syn",
        "L2Pyr_gabab_mechname": "gabab_neymotin2016",
>>>>>>> 49f210fb ([MRG] Introduce Duecker ET model (revised history) (#1227))
        # Biophysics soma
        "L2Pyr_soma_gbar_NaTs2_t_32d_hay2011": 2.448,
        "L2Pyr_soma_gbar_SKv3_1_hay2011": 1.0394999999999999,
        "L2Pyr_soma_gbar_Nap_Et2_hay2011": 0,
        "L2Pyr_soma_gbar_SK_E2_hay2011": 3.0e-05,
        "L2Pyr_soma_gbar_Ca_HVA_hay2011": 9.92e-04,
        "L2Pyr_soma_gbar_Ca_LVAst_hay2011": 34.3e-4,
        "L2Pyr_soma_gbar_Ih_hay2011": 2e-05,
        "L2Pyr_soma_gbar_Im_hay2011": 0.0004,
        "L2Pyr_soma_g_pas": 2.7027027027027027e-05,
        "L2Pyr_soma_e_pas": -75,
        "L2Pyr_soma_decay_CaDynamics_E2_hay2011": 90,
        "L2Pyr_soma_gamma_CaDynamics_E2_hay2011": 0.000533,
        # Biophysics basal
        "L2Pyr_basal_gbar_NaTs2_t_32d_hay2011": 0.008009,
        "L2Pyr_basal_gbar_SKv3_1_hay2011": 0.000513,
        "L2Pyr_basal_gbar_Ih_hay2011": 2e-05,
        "L2Pyr_basal_g_pas": 2.7027027027027027e-05,
        "L2Pyr_basal_e_pas": -75,
        "L2Pyr_basal_decay_CaDynamics_E2_hay2011": 70,
        "L2Pyr_basal_gamma_CaDynamics_E2_hay2011": 0.0013325000000000001,
        # Biophysics dends
        "L2Pyr_dend_gbar_NaTa_t_32d_hay2011": 8e-05,
        "L2Pyr_dend_gbar_SKv3_1_hay2011": 0.012,
        "L2Pyr_dend_gbar_Ca_HVA_hay2011": 0.00001,
        "L2Pyr_dend_gbar_Ca_LVAst_hay2011": 0.0000001,
        "L2Pyr_dend_gbar_Ih_hay2011": 4e-5,
        "L2Pyr_dend_gbar_Im_hay2011": 9e-08,
        "L2Pyr_dend_gbar_SK_E2_hay2011": 3.0e-06,
        "L2Pyr_dend_g_pas": 2.7027027027027027e-05,
        "L2Pyr_dend_e_pas": -75,
        "L2Pyr_dend_decay_CaDynamics_E2_hay2011": 70,
        "L2Pyr_dend_gamma_CaDynamics_E2_hay2011": 0.0013325,
    }


def get_L5PyrET_params():
    return {
        # Soma
        "L5Pyr_soma_L": 39.0,
        "L5Pyr_soma_diam": 28.9,
        "L5Pyr_soma_cm": 1,
        "L5Pyr_soma_Ra": 100,  # Rich 495.73, Hay: 100
        # Dendrite
        "L5Pyr_dend_cm": 1,
        "L5Pyr_dend_Ra": 100,  # Rich 495.73, Hay: 100
        "L5Pyr_basal_cm": 1,
        "L5Pyr_basal_Ra": 100,  # Rich 495.73, Hay: 100
        "L5Pyr_apicaltrunk_L": 102.0,
        "L5Pyr_apicaltrunk_diam": 10.2,
        "L5Pyr_apical1_L": 680.0,
        "L5Pyr_apical1_diam": 7.48,
        "L5Pyr_apical2_L": 680.0,
        "L5Pyr_apical2_diam": 4.93,
        "L5Pyr_apicaltuft_L": 425.0,
        "L5Pyr_apicaltuft_diam": 3.4,
        "L5Pyr_apicaloblique_L": 255.0,
        "L5Pyr_apicaloblique_diam": 5.1,
        "L5Pyr_basal1_L": 85.0,
        "L5Pyr_basal1_diam": 6.8,
        "L5Pyr_basal2_L": 255.0,
        "L5Pyr_basal2_diam": 8.5,
        "L5Pyr_basal3_L": 255.0,
        "L5Pyr_basal3_diam": 8.5,
        # Synapses
        "L5Pyr_ampa_e": 0.0,
        "L5Pyr_ampa_tau1": 0.5,
        "L5Pyr_ampa_tau2": 5.0,
        "L5Pyr_ampa_mechname": "Exp2Syn",
        "L5Pyr_nmda_e": 0.0,
<<<<<<< HEAD
        "L5Pyr_nmda_mechname": "NMDA_gao",
=======
        "L5Pyr_nmda_mechname": "NMDA_gao2021",
>>>>>>> 49f210fb ([MRG] Introduce Duecker ET model (revised history) (#1227))
        "L5Pyr_gabaa_e": -80.0,
        "L5Pyr_gabaa_tau1": 0.5,
        "L5Pyr_gabaa_tau2": 5.0,
        "L5Pyr_gabaa_mechname": "Exp2Syn",
        "L5Pyr_gabaa_slow_e": -80.0,
        "L5Pyr_gabaa_slow_tau1": 1.5,
        "L5Pyr_gabaa_slow_tau2": 20.0,
        "L5Pyr_gabaa_slow_mechname": "Exp2Syn",
<<<<<<< HEAD
        "L5Pyr_gabab_mechname": "gabab_destexhe",
=======
        "L5Pyr_gabab_mechname": "gabab_neymotin2016",
>>>>>>> 49f210fb ([MRG] Introduce Duecker ET model (revised history) (#1227))
        # Biophysics soma
        "L5Pyr_soma_gbar_NaTs2_t_hay2011": 1.53,
        "L5Pyr_soma_gbar_SKv3_1_hay2011": 0.3465,
        "L5Pyr_soma_gbar_Nap_Et2_hay2011": 9.46e-05,
        "L5Pyr_soma_gbar_SK_E2_hay2011": 0.6615,
        "L5Pyr_soma_gbar_Ca_HVA_hay2011": 0.000496,
        "L5Pyr_soma_gbar_Ca_LVAst_hay2011": 0.001715,
        "L5Pyr_soma_gbar_Ih_hay2011": 5e-05,
        "L5Pyr_soma_gbar_Im_hay2011": 1e-4,
        "L5Pyr_soma_gbar_K_Pst_hay2011": 0.001115,
        "L5Pyr_soma_gbar_K_Tst_hay2011": 0.0406,
        "L5Pyr_soma_g_pas": 8.45e-06,
        "L5Pyr_soma_e_pas": -90,
        "L5Pyr_soma_decay_CaDynamics_E2_hay2011": 460,
        "L5Pyr_soma_gamma_CaDynamics_E2_hay2011": 0.000501,  # *1e-10,
        # Biophysics basal
        "L5Pyr_basal_gbar_NaTs2_t_hay2011": 0.0102,
        "L5Pyr_basal_gbar_SKv3_1_hay2011": 0.0001305,
        "L5Pyr_basal_gbar_Ih_hay2011": 2.57e-05,
        "L5Pyr_basal_g_pas": 2.6249999999999998e-05,
        "L5Pyr_basal_e_pas": -90,
        "L5Pyr_basal_decay_CaDynamics_E2_hay2011": 50,
        "L5Pyr_basal_gamma_CaDynamics_E2_hay2011": 0.0005096,
        # Biophysics dends
        "L5Pyr_dend_gbar_NaTa_t_hay2011": 0.01065,
        "L5Pyr_dend_gbar_SKv3_1_hay2011": 0.000261,
        "L5Pyr_dend_gbar_SK_E2_hay2011": 0.0036,
        "L5Pyr_dend_gbar_Ca_HVA_hay2011": 1.39e-05,
        "L5Pyr_dend_gbar_Ca_LVAst_hay2011": 4.675e-05,
        "L5Pyr_dend_gbar_Ih_hay2011": 6e-05,
        "L5Pyr_dend_gbar_Im_hay2011": 3.375e-05,
        "L5Pyr_dend_gbar_K_Pst_hay2011": 0,
        "L5Pyr_dend_gbar_K_Tst_hay2011": 0,
        "L5Pyr_dend_g_pas": 3.926666666666667e-05,
        "L5Pyr_dend_e_pas": -85,
        "L5Pyr_dend_decay_CaDynamics_E2_hay2011": 122,
        "L5Pyr_dend_gamma_CaDynamics_E2_hay2011": 0.0005096,
    }


def get_Int_params():
    return {
        "Int_gbar_nas_golomb2007": 0.08335,
        "Int_gbar_kdr_golomb2007": 0.225,
        "Int_gbar_kd_golomb2007": 0.00039,
        "Int_gbar_Ih_hay2011": 2e-5,
        "Int_g_pas": 0.0001,
        "Int_e_pas": -70,
        # track calcium dynamics for new NMDA
        "Int_decay_CaDynamics_E2_hay2011": 50,
        "Int_gamma_CaDynamics_E2_hay2011": 0.0005096,
        # Synapses
        "Int_ampa_e": 0.0,
        # Interneuron rise and decay twice as fast as pyramidal! (Destexhe, Alain, Zachary F. Mainen, and Terrence J. Sejnowski. "Kinetic models of synaptic transmission." Methods in neuronal modeling 2 (1998): 1-25.)
        "Int_ampa_tau1": 0.35,
        "Int_ampa_tau2": 2.5,
        "Int_ampa_mechname": "Exp2Syn",
        "Int_nmda_e": 0.0,
<<<<<<< HEAD
        "Int_nmda_mechname": "NMDA_gao",
=======
        "Int_nmda_mechname": "NMDA_gao2021",
>>>>>>> 49f210fb ([MRG] Introduce Duecker ET model (revised history) (#1227))
        "Int_gabaa_e": -80.0,
        "Int_gabaa_tau1": 0.5,
        "Int_gabaa_tau2": 5.0,
        "Int_gabaa_mechname": "Exp2Syn",
<<<<<<< HEAD
        "Int_gabab_mechname": "gabab_destexhe",
=======
        "Int_gabab_mechname": "gabab_neymotin2016",
>>>>>>> 49f210fb ([MRG] Introduce Duecker ET model (revised history) (#1227))
    }
