import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import scipy
import ROOT
import os
import json
from tqdm import tqdm
import time

import pueoTALON.pueoPythonAnalyzer.waveform as waveform
import pueoTALON.pueoPythonAnalyzer.plotter as pltr
import pueoTALON.pueoPythonAnalyzer.antenna as antenna
import pueoTALON.pueoPythonAnalyzer.correlator as correlator
import antennaUtils.response as antResponse
import pueoTALON.pueoPythonAnalyzer.utils as utils
import pueoTALON.pueoPythonAnalyzer.geography as geography
import pueoTALON.pueoPythonAnalyzer.plotter as pltr

ROOT.gSystem.Load("libpueoEvent.so")

def plot_all_antennas(times, wfs, channel_names, run, ev, ncols=8, savepath=None, x_lab = 'Time [ns]', y_lab = 'Voltage [mV]', x_lim = None, y_lim = None, vlines=None):
    channel_names = list(channel_names)
    ant_names = list(dict.fromkeys(c[:-1] for c in channel_names))
    n_ant = len(ant_names)
    nrows = int(np.ceil(n_ant / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 2 * nrows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()

    for ax, ant in zip(axes, ant_names):
        for pol, color in [('H', 'tab:red'), ('V', 'tab:blue')]:
            name = ant + pol
            if name in channel_names:
                idx = channel_names.index(name)
                ax.plot(times, wfs[idx], color=color, lw=0.6, label=pol)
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
    fig.suptitle(f'Run {run}, Entry {ev} Raw Wfs', y=1.0)
    fig.tight_layout()

    if savepath:
        fig.savefig(savepath, dpi=150, bbox_inches='tight')
    return fig

def process_data(run, n_evs = 1000):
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

    print(f'total of {len(all_entries)} events!')

    ### now let's go through our runs and plot events 
    prev_run = None
    plotted_events = 0
    for r in range(len(all_runs)):
        if plotted_events >= n_evs:
            break
        this_run = int(all_runs[r])
        this_ev = int(all_entries[r])

        ### check if we have a correlator object for this run
        if prev_run == None or prev_run != this_run:
            ### set up correlator per run
            corr = correlator.Correlator(run = this_run)
            prev_run = this_run

            ### get our channel names 
            channel_names = np.asarray(corr.ChannelGeo.MI_ringphipol)

        ### load this event
        corr.ChannelGeo.load_event(this_ev)

        ### get some flags
        this_event_summary = ROOT.PueoEventSummary()
        qual = corr.ChannelGeo.qualityCheck(this_event_summary)
        this_blast_flag = this_event_summary.flags.isPayloadBlast
        this_sat_flag = this_event_summary.flags.isSaturated
        this_deadtime_flag = this_event_summary.flags.isInDeadtime
        this_low_channel_rms_flag = this_event_summary.flags.lowChannelThermal

        if not any([this_blast_flag, this_sat_flag, this_deadtime_flag, this_low_channel_rms_flag]):
            ### get our un-filtered wfs
            corr.ChannelGeo.load_waveforms()
            unfilt_wfs = np.asarray(corr.ChannelGeo.waveforms_unfilt)
            times = np.arange(unfilt_wfs.shape[-1]) * (1/3)

            ### now let's get the fft
            dt = times[1] - times[0]
            unfilt_f, unfilt_vf = utils.fourierTransform(times, unfilt_wfs)

            ### now let's plot !!!
            fig = plot_all_antennas(times, unfilt_wfs, channel_names, this_run, this_ev, savepath=f'/scratch/midway3/darcynewmark/satellites/spikey_check_time_run{this_run}_ev{this_ev}.png')
            plt.close(fig)
            fig = plot_all_antennas(unfilt_f, utils.volt_to_dB(np.abs(unfilt_vf)), channel_names, this_run, this_ev,
                                    savepath=f'/scratch/midway3/darcynewmark/satellites/spikey_check_freq_run{this_run}_ev{this_ev}.png', x_lab = 'Frequency [GHz]', y_lab = 'Gain [dB]',
                                    x_lim = (0, 1.5), y_lim = (10, 80), vlines=0.375)
            plt.close(fig)
            plotted_events += 1

if __name__ == "__main__":
    process_data(run=1383, n_evs=100)

