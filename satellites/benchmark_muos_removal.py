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

def waterfalls(run = 832, n_evs = 1000):
    ### make waterfall plots to understand our filtering better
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

    ### now let's go through our runs and make waterfall plot
    prev_run = None
    passed_events = 0
    pbar = tqdm(total=n_evs, desc="Good events", unit="event")
    for r in range(len(all_runs)):
        if passed_events >= n_evs:
            break
        this_run = int(all_runs[r])
        this_ev = int(all_entries[r])

        ### check if we have a correlator object for this run
        if prev_run == None or prev_run != this_run:
            ### set up correlator per run
            corr = correlator.Correlator(run = this_run)
            prev_run = this_run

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
            ### get our filtered and un-filtered wfs
            corr.ChannelGeo.load_waveforms()

            passed_events += 1
            pbar.update(1)

    pbar.close()

    ### now get our debugging spectragrams
    non_subtracted_ch_summed_spect = corr.satellite.non_subtracted_ch_summed_spect
    subtracted_ch_summed_spect_pre = corr.satellite.subtracted_ch_summed_spect_pre
    subtracted_ch_summed_spect_post = corr.satellite.subtracted_ch_summed_spect_post
    signal_f = corr.satellite.signal_f

    ### plert
    one_d_data = [non_subtracted_ch_summed_spect, subtracted_ch_summed_spect_pre, subtracted_ch_summed_spect_post]
    freq_mask = np.logical_and(signal_f > 0, signal_f < 1.5)
    labels = ['Non-Sub. Ch.', 'Sub. Ch. Pre', 'Sub. Ch. Post']
    colors = ['black', '#1e90ff', '#d62728',]

    fig, ax = plt.subplots(figsize=(10, 6))

    for d in range(len(one_d_data)):
        ax.plot(signal_f[freq_mask], one_d_data[d][freq_mask]/passed_events, color = colors[d], label = labels[d])

    ax.set_title(f'ForceTriggers, Run{run}, {int(passed_events)} Total Events', fontsize = 20)
    ax.set_xlabel(f'Frequency [GHz]', fontsize = 20)
    ax.set_ylabel(f'Average Gain [dB]', fontsize = 20)
    ax.legend(fontsize=14, frameon=False)
    ax.minorticks_on()
    ax.tick_params(axis='both', which='both', labelsize=20)
    ax.set_xlim(0,1.5)
    fig.tight_layout()
    fig.savefig(f'/scratch/midway3/darcynewmark/satellites/debugwaterfall_oned_ForceTriggers_run{run}.png', dpi=300)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--array", type = int, default = 0)
    args = parser.parse_args()
    runs = [int(793), int(813), int(832), int(1000), int(1381)]
    this_run = runs[args.array]
    waterfalls(run=this_run, n_evs=100)

