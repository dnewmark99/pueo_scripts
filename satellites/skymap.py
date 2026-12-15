import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import scipy
import ROOT
import os
import json
from tqdm import tqdm
import time
import argparse

import pueoTALON.pueoPythonAnalyzer.waveform as waveform
import pueoTALON.pueoPythonAnalyzer.plotter as pltr
import pueoTALON.pueoPythonAnalyzer.antenna as antenna
import pueoTALON.pueoPythonAnalyzer.correlator as correlator
import antennaUtils.response as antResponse
import pueoTALON.pueoPythonAnalyzer.utils as utils
import pueoTALON.pueoPythonAnalyzer.geography as geography
import pueoTALON.pueoPythonAnalyzer.plotter as pltr

ROOT.gSystem.Load("libpueoEvent.so")

def plot_all_antennas(times, wfs, channel_names, run, ev,
                     savepath=None, x_lab='Time [ns]',
                     y_lab='Voltage [mV]', x_lim=None,
                     y_lim=None, vlines=None):

    channel_names = list(channel_names)

    ant_names = list(dict.fromkeys(c[:-1] for c in channel_names))

    # Group antennas by phi sector (last two digits)
    phi_groups = {
        phi: [ant for ant in ant_names if int(ant[-2:]) == phi]
        for phi in range(1, 25)
    }

    nrows = max(len(ants) for ants in phi_groups.values())
    ncols = 24

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(3 * ncols, 2 * nrows),
        sharex=True, sharey=True,
        squeeze=False
    )

    for col, (phi, ants) in enumerate(phi_groups.items()):

        for row, ant in enumerate(ants):

            ax = axes[row, col]

            for pol, color in [('H', 'tab:red'), ('V', 'tab:blue')]:
                name = ant + pol

                if name in channel_names:
                    idx = channel_names.index(name)
                    ax.plot(times, wfs[idx], color=color,
                            lw=0.6, label=pol)

            if vlines is not None:
                for x in np.atleast_1d(vlines):
                    ax.axvline(x, color='k', ls='--',
                               lw=0.8, alpha=0.7)

            ax.set_title(ant, fontsize=7, pad=2)
            ax.tick_params(labelsize=6)

    # Hide unused subplots
    for ax in axes.flat:
        if not ax.has_data():
            ax.axis('off')

    axes[0, 0].legend(fontsize=6, loc='upper right')

    fig.supxlabel(x_lab, y=0.02)
    fig.supylabel(y_lab, x=0.005)

    if x_lim is not None:
        axes[0, 0].set_xlim(x_lim)

    if y_lim is not None:
        axes[0, 0].set_ylim(y_lim)

    fig.suptitle(f'Run {run}, Entry {ev} Raw Wfs', y=0.995)
    fig.tight_layout(rect=[0.02, 0.04, 1, 0.97])

    if savepath:
        fig.savefig(savepath, dpi=150, bbox_inches='tight')

    return fig

def plot_skys(run, max_evs = 10, N_peaks=1):
    ### get runs, entries for force triggers in this desired run
    all_runs = []
    all_entries = []

    path = f'/scratch/midway3/darcynewmark/useful/nonrftriggers_run783_run1402.json'
    with open(path) as f:
        rf_dict = json.load(f)
    rf_runs = np.asarray(rf_dict['run'])
    rf_evs = np.asarray(rf_dict['entry'])
    this_run_mask = rf_runs == run
    rf_runs = rf_runs[this_run_mask]
    rf_evs = rf_evs[this_run_mask]
    total_rftrigger_events = len(rf_evs)
    [all_runs.append(int(r)) for r in rf_runs]
    [all_entries.append(int(e)) for e in rf_evs]

    #all_runs = [int(902), int(902), int(902)]
    #all_entries = [int(3373), int(3441), int(3513)]
    all_runs = [int(902), ]
    all_entries = [int(3441),]

    ### now let's go through our runs and make skymaps
    prev_run = None
    skys_plotted = 0
    polarizations = ['V', 'H']
    min_freq, max_freq = 0.25, 1.4
    for r in range(len(all_runs)):
        if skys_plotted >= max_evs:
            break
        this_run = int(all_runs[r])
        this_ev = int(all_entries[r])

        ### check if we have a correlator object for this run
        if prev_run == None or prev_run != this_run:
            ### set up correlator and our geography helper
            corr = correlator.Correlator(run = this_run, entry = this_ev)
            muos_file = ROOT.TFile.Open(os.environ['PUEO_ROOT_DATA'] + "muos.root")
            geography_helper = geography.GeographyHelper(muosRootTree=muos_file)
            prev_run = this_run
            channel_names = np.asarray(corr.ChannelGeo.MI_ringphipol) ### get our channel names

        ### load this event
        corr.ChannelGeo.load_event(this_ev)

        ### update geography helper
        geography_helper.updatePosition(corr.ChannelGeo.dataset.gps())

        ### get sun position
        event_time = corr.ChannelGeo.triggerTime()
        expected_sun_el_az = geography_helper.get_sun_position(event_time)

        ### get muos locations
        muos_locs = np.asarray(geography_helper.get_expected_MUOS_location(corr.ChannelGeo.dataset.gps(), event_time))
        muos = [(loc[1], loc[0], f'MUOS {i+1}') for i, loc in enumerate(muos_locs)]

        ### get some flags
        this_event_summary = ROOT.PueoEventSummary()
        qual = corr.ChannelGeo.qualityCheck(this_event_summary)
        this_blast_flag = this_event_summary.flags.isPayloadBlast
        this_sat_flag = this_event_summary.flags.isSaturated
        this_deadtime_flag = this_event_summary.flags.isInDeadtime
        this_low_channel_rms_flag = this_event_summary.flags.lowChannelThermal

        if not any([this_blast_flag, this_sat_flag, this_deadtime_flag, this_low_channel_rms_flag]):
            ### load our wfs
            unfilt_wfs = corr.ChannelGeo.waveforms_unfilt
            unfilt_times = np.arange(unfilt_wfs.shape[-1]) * (1/3)

            ### let's also set up csw plot
            fig, (ax, ax_freq) = plt.subplots(2, 1, figsize=(10, 12))
            ax.minorticks_on()
            ax_freq.minorticks_on()
            colors = ['#1e90ff', '#d62728']
            plotting_max_gain = 0

            ### now let's get csw per polarization!
            for poli_idx, poli in enumerate(polarizations):
                ### make our skymap!
                skymap, peak_el, peak_az, _, zskymap, peak_zel, peak_zaz, _, all_zel, all_zaz  = corr.reconstruct(poli, zoom_angle_range=7, N_peaks=N_peaks)
                pltr.plot_skymap(skymap, [peak_el, peak_az], corr.az, corr.el, title=f'Skymap, Run = {this_run}, Ev = {this_ev} ({poli}-Pol)',
                        filename=f'/scratch/midway3/darcynewmark/satellites/debugskysFILT_run{this_run}_ev{this_ev}_{poli}', locations=[(expected_sun_el_az[1], expected_sun_el_az[0], 'Sun')], muos=muos)
                el = 90 - peak_zel[0][0]
                az = peak_zaz[0][0]

                ### now get coherent sum
                cohsum, overlap_start, overlap_end = corr.coherent_sum(90-el, az, polarization=poli, return_overlap_boundaries=True)
                cohsum_snr = utils.SNR(cohsum, dynamic_rms_window = True, valid_window = (overlap_start, overlap_end))
                cohsum = cohsum[overlap_start:overlap_end]
                times = np.arange(cohsum.size)*corr.dt

                ### get fft
                dt = times[1] - times[0]
                f, vf = utils.fourierTransform(times, cohsum)
                gain = utils.volt_to_dB(np.abs(vf))

                ### mask around our main freq bands
                freq_mask = np.logical_and(f > min_freq, f < max_freq)
                f = f[freq_mask]
                gain = gain[freq_mask]

                ### plot our csw time and freq domain!
                ax.plot(times, cohsum, color = colors[poli_idx], label = f'CSW {poli}-pol')
                ax_freq.plot(f, gain, color = colors[poli_idx], label = f'CSW FFT {poli}-pol')
                if np.amax(gain) > plotting_max_gain:
                    plotting_max_gain = np.amax(gain)

            ### save our plot!
            ax.set_title(f'Run = {this_run}, Ev = {this_ev}')
            ax.set_xlabel(f'Times [ns]', fontsize = 20)
            ax.set_ylabel(f'Voltage [mV]', fontsize = 20)
            ax_freq.set_xlabel(f'Frequency [GHz]', fontsize = 20)
            ax_freq.set_ylabel(f'Gain [dB]', fontsize = 20)
            ax.tick_params(axis='both', which='both', labelsize=20)
            ax_freq.tick_params(axis='both', which='both', labelsize=20)
            ax.legend(fontsize=16, frameon=False)
            ax_freq.legend(fontsize=16, frameon=False)
            ax_freq.set_ylim(0,plotting_max_gain*1.1)
            ax_freq.set_xlim(min_freq, max_freq)
            fig.tight_layout()
            fig.savefig(f'/scratch/midway3/darcynewmark/satellites/debugskysFILT_csw_run{this_run}_ev{this_ev}.png', dpi=100)
            plt.close(fig)

            #### now let's plot raw wfs as well!!!
            #dt = unfilt_times[1] - unfilt_times[0]
            #unfilt_f, unfilt_vf = utils.fourierTransform(unfilt_times, unfilt_wfs)
            #fig = plot_all_antennas(unfilt_f, utils.volt_to_dB(np.abs(unfilt_vf)), channel_names, this_run, this_ev,
            #                        savepath=f'/scratch/midway3/darcynewmark/satellites/debugskys_rawwfs_run{this_run}_ev{this_ev}.png', x_lab = 'Frequency [GHz]', y_lab = 'Gain [dB]',
            #                        x_lim = (0.3, 0.42), y_lim = (10, 80), vlines=[0.36,0.38])
            #plt.close(fig)

            skys_plotted += 1

if __name__ == "__main__":
    plot_skys(run=902, max_evs=20)
