import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib as mpl
import ROOT
import scipy
import os
import json
from matplotlib.colors import LogNorm
import matplotlib.cm as cm
import functools
from functools import reduce
import glob
from scipy.optimize import curve_fit
import argparse
import time

import pueoTALON.pueoPythonAnalyzer.eventSummary as summary
import pueoTALON.pueoPythonAnalyzer.waveform as waveform
import pueoTALON.pueoPythonAnalyzer.plotter as pltr
import pueoTALON.pueoPythonAnalyzer.antenna as antenna
import pueoTALON.pueoPythonAnalyzer.correlator as correlator
import antennaUtils.response as antResponse
import pueoTALON.pueoPythonAnalyzer.utils as utils
import pueoTALON.pueoPythonAnalyzer.geography as geography

ROOT.gSystem.Load("libpueoEvent.so")

def plot_all_antennas(times, all_wfs, channel_names, run, ev, ncols=8, savepath=None, x_lab = 'Time [ns]', y_lab = 'Voltage [mV]', x_lim = None, y_lim = None, vlines=None):
    channel_names = list(channel_names)
    ant_names = list(dict.fromkeys(c[:-1] for c in channel_names))
    n_ant = len(ant_names)
    nrows = int(np.ceil(n_ant / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 2 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    linestyles = ['-', '--', ':']

    for ax, ant in zip(axes, ant_names):
        for pol, color in [('H', 'tab:red'), ('V', 'tab:blue')]:
            name = ant + pol
            if name in channel_names:
                idx = channel_names.index(name)
                for w in range(len(all_wfs)):
                    wfs = all_wfs[w]
                    ax.plot(times, wfs[idx], color=color, lw=0.6, linestyle = linestyles[w],label=pol)
        if vlines is not None:
            for x in np.atleast_1d(vlines):
                ax.axvline(x, color='k', ls='--', lw=0.8, alpha=0.7)
        ax.set_title(ant, fontsize=7, pad=2)
        ax.tick_params(labelsize=6)

    for ax in axes[n_ant:]:
        ax.axis('off')

    axes[0].legend(fontsize=6, loc='upper right')
    fig.supxlabel(x_lab)
    fig.supylabel(y_lab)
    if x_lim is not None:
        axes[0].set_xlim(x_lim)
    if y_lim is not None:
        axes[0].set_ylim(y_lim)
    fig.suptitle(f'Run {run}, Entry {ev}', y=1.0)
    fig.tight_layout()

    if savepath:
        fig.savefig(savepath, dpi=150, bbox_inches='tight')
    return fig

def save_data(array, ev_per_array = 300, DEBUG_PLOTS = False):
    all_runs = []
    all_entries = []
    all_flags = []
    all_groundcal_pol = []
    all_groundcal_name = []

    ### get some ground cal events
    ground_cal_names = ['TD', 'S200', 'LDB']
    source_loc_names = ['taylor_dome', 'S+200', 'ldb']
    for g in range(len(ground_cal_names)):
        ground_cal_name = ground_cal_names[g]
        source_loc_name = source_loc_names[g]
        groundcal_events = np.genfromtxt(os.environ['PUEO_ANALYSIS_TOOLS'] + f'/pueoTALON/lookup/my{ground_cal_name}_list.csv', delimiter=',', names=True, dtype=None)
        groundcal_runs = np.asarray(groundcal_events['run'])
        groundcal_evs = np.asarray(groundcal_events['entry_number'])
        groundcal_pol = np.asarray(groundcal_events['pol'])
        total_groundcal_events = len(groundcal_runs)
        [all_runs.append(int(r)) for r in groundcal_runs]
        [all_entries.append(int(e)) for e in groundcal_evs]
        [all_flags.append(ground_cal_name) for x in range(len(groundcal_runs))]
        [all_groundcal_pol.append(p) for p in groundcal_pol]
        [all_groundcal_name.append(source_loc_name) for i in range(len(groundcal_runs))]

    print(f'total of {len(all_runs)} events to process!')
    
    ### let's chunk up run, entry for this array!
    all_runs = np.asarray(all_runs)
    all_entries = np.asarray(all_entries)
    all_flags = np.asarray(all_flags)
    all_groundcal_pol = np.asarray(all_groundcal_pol)
    all_groundcal_name = np.asarray(all_groundcal_name)
    start_idx = array * ev_per_array
    end_idx = (array + 1) * ev_per_array
    print(f'for array = {array}, processing {start_idx} to {end_idx}')

    if start_idx > len(all_runs):
        print(f'oops! start idx is more than total number of events! bye bye!')
        return

    this_array_runs = all_runs[start_idx:end_idx]
    this_array_entries = all_entries[start_idx:end_idx]
    this_array_flags = all_flags[start_idx:end_idx]
    this_array_groundcal_pol = all_groundcal_pol[start_idx:end_idx]
    this_array_groundcal_name = all_groundcal_name[start_idx:end_idx]

    ### some general things to save
    run = []
    entry = []
    flag = []
    groundcal_pol = []
    true_source_az = []
    true_source_el = []

    ### pointing things
    unfilt_reco_az_vpol = []
    unfilt_reco_el_vpol = []
    unfilt_reco_az_hpol = []
    unfilt_reco_el_hpol = []
    unfilt_csw_snr_vpol = []
    unfilt_csw_snr_hpol = []
    muosnotch_reco_az_vpol = []
    muosnotch_reco_el_vpol = []
    muosnotch_reco_az_hpol = []
    muosnotch_reco_el_hpol = []
    muosnotch_csw_snr_vpol = []
    muosnotch_csw_snr_hpol = []
    muostemplateremoval_reco_az_vpol = []
    muostemplateremoval_reco_el_vpol = []
    muostemplateremoval_reco_az_hpol = []
    muostemplateremoval_reco_el_hpol = []
    muostemplateremoval_csw_snr_vpol = []
    muostemplateremoval_csw_snr_hpol = []

    ### now loop over our data and compute things!
    prev_run = None
    polarizations = ['V', 'H']
    for r in range(len(this_array_runs)):
        this_run = int(this_array_runs[r])
        this_ev = int(this_array_entries[r])
        this_flag = this_array_flags[r]
        this_groundcal_pol = this_array_groundcal_pol[r]
        this_groundcal_name = this_array_groundcal_name[r]

        ### check if we have a correlator object
        if prev_run == None:
            ### set up correlator and our geography helper
            corr = correlator.Correlator(run = this_run)
            geography_helper = geography.GeographyHelper()
            prev_run = this_run
            
            ### get our channel names 
            channel_names = np.asarray(corr.ChannelGeo.MI_ringphipol)

        ### update our correlator object for this run
        if prev_run != this_run:
            corr.ChannelGeo.load_run_event(run = this_run, entry = this_ev)
            prev_run = this_run

        ### load this event
        corr.ChannelGeo.load_event(this_ev)
        
        ### update geography helper
        geography_helper.updatePosition(corr.ChannelGeo.dataset.gps())
        
        ### get source location
        this_groundcal_el, this_groundcal_az = geography_helper.get_expected_source_location(this_groundcal_name)

        ### get some flags
        this_event_summary = ROOT.PueoEventSummary()
        qual = corr.ChannelGeo.qualityCheck(this_event_summary)
        this_blast_flag = this_event_summary.flags.isPayloadBlast
        this_sat_flag = this_event_summary.flags.isSaturated
        this_deadtime_flag = this_event_summary.flags.isInDeadtime
        this_low_channel_rms_flag = this_event_summary.flags.lowChannelThermal

        if not any([this_blast_flag, this_sat_flag, this_deadtime_flag, this_low_channel_rms_flag]):
            ### get our filtered and un-filtered wfs
            unfilt_wfs, muosnotch_wfs, muostemplateremoval_wfs = corr.ChannelGeo.compare_muos_filtering()
            times = np.arange(unfilt_wfs.shape[-1]) * (1/3)
            
            if DEBUG_PLOTS:
                dt = times[1] - times[0]
                unfilt_f, unfilt_vf = utils.fourierTransform(times, unfilt_wfs)
                muosnotch_f, muosnotch_vf = utils.fourierTransform(times, muosnotch_wfs)
                muostemplateremoval_f, muostemplateremoval_vf = utils.fourierTransform(times, muostemplateremoval_wfs)
                fig = plot_all_antennas(times, [unfilt_wfs, muosnotch_wfs, muostemplateremoval_wfs], channel_names, this_run, this_ev,
                                        savepath=f'/scratch/midway3/darcynewmark/satellites/difffilteringcheck_time_run{this_run}_ev{this_ev}.png')
                plt.close(fig)
                fig = plot_all_antennas(unfilt_f, [utils.volt_to_dB(np.abs(unfilt_vf)), utils.volt_to_dB(np.abs(muosnotch_vf)), utils.volt_to_dB(np.abs(muostemplateremoval_vf))],
                                        channel_names, this_run, this_ev,
                                        savepath=f'/scratch/midway3/darcynewmark/satellites/difffilteringcheck_freq_run{this_run}_ev{this_ev}.png', x_lab = 'Frequency [GHz]', y_lab = 'Gain [dB]',
                                        x_lim = (0, 1.5), y_lim = (10, 80),)
                plt.close(fig)

            ### now let's get snr and reconstruction direction for h, v pol and all 3 wfs!
            for poli in polarizations:
                _, _, _, _, _, unfilt_zoomedpeak_zen, unfilt_zoomedpeak_az, _, _, _ = corr.reconstruct(poli, zoom_angle_range=7, N_peaks=1, manualWfms=unfilt_wfs)
                _, _, _, _, _, muosnotch_zoomedpeak_zen, muosnotch_zoomedpeak_az, _, _, _ = corr.reconstruct(poli, zoom_angle_range=7, N_peaks=1, manualWfms=muosnotch_wfs)
                _, _, _, _, _, muostemplateremoval_zoomedpeak_zen, muostemplateremoval_zoomedpeak_az, _, _, _ = corr.reconstruct(poli, zoom_angle_range=7, N_peaks=1, manualWfms=muostemplateremoval_wfs)
                unfilt_el = 90 - unfilt_zoomedpeak_zen[0][0]
                unfilt_az = unfilt_zoomedpeak_az[0][0]
                muosnotch_el = 90 - muosnotch_zoomedpeak_zen[0][0]
                muosnotch_az = muosnotch_zoomedpeak_az[0][0]
                muostemplateremoval_el = 90 - muostemplateremoval_zoomedpeak_zen[0][0]
                muostemplateremoval_az = muostemplateremoval_zoomedpeak_az[0][0]
             
                ### get coherent sum
                unfilt_cohsum, unfilt_overlap_start, unfilt_overlap_end = corr.coherent_sum(90-unfilt_el, unfilt_az, polarization=poli, return_overlap_boundaries=True, manualWfms=unfilt_wfs)
                unfilt_cohsum_snr = utils.SNR(unfilt_cohsum, dynamic_rms_window = True, valid_window = (unfilt_overlap_start, unfilt_overlap_end))
                muosnotch_cohsum, muosnotch_overlap_start, muosnotch_overlap_end = corr.coherent_sum(90-muosnotch_el, muosnotch_az, polarization=poli,
                                                                                                     return_overlap_boundaries=True, manualWfms=muosnotch_wfs)
                muosnotch_cohsum_snr = utils.SNR(muosnotch_cohsum, dynamic_rms_window = True, valid_window = (muosnotch_overlap_start, muosnotch_overlap_end))
                muostemplateremoval_cohsum, muostemplateremoval_overlap_start, muostemplateremoval_overlap_end = corr.coherent_sum(90-muostemplateremoval_el, muostemplateremoval_az, polarization=poli,
                                                                                                                                   return_overlap_boundaries=True, manualWfms=muostemplateremoval_wfs)
                muostemplateremoval_cohsum_snr = utils.SNR(muostemplateremoval_cohsum, dynamic_rms_window = True, valid_window = (muostemplateremoval_overlap_start, muostemplateremoval_overlap_end))

                ### now save everybody!
                if poli == 'V':
                    unfilt_reco_az_vpol.append(unfilt_az)
                    unfilt_reco_el_vpol.append(unfilt_el)
                    unfilt_csw_snr_vpol.append(unfilt_cohsum_snr)
                    muosnotch_reco_az_vpol.append(muosnotch_az)
                    muosnotch_reco_el_vpol.append(muosnotch_el)
                    muosnotch_csw_snr_vpol.append(muosnotch_cohsum_snr)
                    muostemplateremoval_reco_az_vpol.append(muostemplateremoval_az)
                    muostemplateremoval_reco_el_vpol.append(muostemplateremoval_el)
                    muostemplateremoval_csw_snr_vpol.append(muostemplateremoval_cohsum_snr)
                else: 
                    unfilt_reco_az_hpol.append(unfilt_az)
                    unfilt_reco_el_hpol.append(unfilt_el)
                    unfilt_csw_snr_hpol.append(unfilt_cohsum_snr)
                    muosnotch_reco_az_hpol.append(muosnotch_az)
                    muosnotch_reco_el_hpol.append(muosnotch_el)
                    muosnotch_csw_snr_hpol.append(muosnotch_cohsum_snr)
                    muostemplateremoval_reco_az_hpol.append(muostemplateremoval_az)
                    muostemplateremoval_reco_el_hpol.append(muostemplateremoval_el)
                    muostemplateremoval_csw_snr_hpol.append(muostemplateremoval_cohsum_snr)

            ### save general info
            run.append(this_run)
            entry.append(this_ev)
            flag.append(this_flag)
            groundcal_pol.append(this_groundcal_pol)
            true_source_az.append(this_groundcal_az)
            true_source_el.append(this_groundcal_el)

    ### now save this all to a json!
    saving_path = f'/scratch/midway3/darcynewmark/satellites/jsons/smallerbatchmuospointingreco_{array}.json'
    data = {
            'run' : np.asarray(run).tolist(),
            'entry' : np.asarray(entry).tolist(),
            'flag' : np.asarray(flag).tolist(),
            'groundcal_pol' : np.asarray(groundcal_pol).tolist(),
            'true_source_az' : np.asarray(true_source_az).tolist(),
            'true_source_el' : np.asarray(true_source_el).tolist(),
            'unfilt_reco_az_vpol' : np.asarray(unfilt_reco_az_vpol).tolist(),
            'unfilt_reco_el_vpol' : np.asarray(unfilt_reco_el_vpol).tolist(),
            'unfilt_reco_az_hpol' : np.asarray(unfilt_reco_az_hpol).tolist(),
            'unfilt_reco_el_hpol' : np.asarray(unfilt_reco_el_hpol).tolist(),
            'unfilt_csw_snr_vpol' : np.asarray(unfilt_csw_snr_vpol).tolist(),
            'unfilt_csw_snr_hpol' : np.asarray(unfilt_csw_snr_hpol).tolist(),
            'muosnotch_reco_az_vpol' : np.asarray(muosnotch_reco_az_vpol).tolist(),
            'muosnotch_reco_el_vpol' : np.asarray(muosnotch_reco_el_vpol).tolist(),
            'muosnotch_reco_az_hpol' : np.asarray(muosnotch_reco_az_hpol).tolist(),
            'muosnotch_reco_el_hpol' : np.asarray(muosnotch_reco_el_hpol).tolist(),
            'muosnotch_csw_snr_vpol' : np.asarray(muosnotch_csw_snr_vpol).tolist(),
            'muosnotch_csw_snr_hpol' : np.asarray(muosnotch_csw_snr_hpol).tolist(),
            'muostemplateremoval_reco_az_vpol' : np.asarray(muostemplateremoval_reco_az_vpol).tolist(),
            'muostemplateremoval_reco_el_vpol' : np.asarray(muostemplateremoval_reco_el_vpol).tolist(),
            'muostemplateremoval_reco_az_hpol' : np.asarray(muostemplateremoval_reco_az_hpol).tolist(),
            'muostemplateremoval_reco_el_hpol' : np.asarray(muostemplateremoval_reco_el_hpol).tolist(),
            'muostemplateremoval_csw_snr_vpol' : np.asarray(muostemplateremoval_csw_snr_vpol).tolist(),
            'muostemplateremoval_csw_snr_hpol' : np.asarray(muostemplateremoval_csw_snr_hpol).tolist(),
    }
    with open(saving_path, 'w') as f:
        json.dump(data, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--array", type = int, default = 0)
    args = parser.parse_args()

    save_data(args.array)
