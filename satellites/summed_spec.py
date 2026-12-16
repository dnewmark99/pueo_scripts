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

def waterfalls(array, ev_per_array = 6000):
    ### make waterfall plots to understand our filtering better
    all_runs = []
    all_entries = []

    path = f'/scratch/midway3/darcynewmark/useful/nonrftriggers_run783_run1402.json'
    with open(path) as f:
        rf_dict = json.load(f)
    rf_runs = np.asarray(rf_dict['run'])
    rf_evs = np.asarray(rf_dict['entry'])
    [all_runs.append(int(r)) for r in rf_runs]
    [all_entries.append(int(e)) for e in rf_evs]
   
    print(f'total of {len(all_entries)} events!')
    
    ### let's chunk up run, entry for this array!
    all_runs = np.asarray(all_runs)
    all_entries = np.asarray(all_entries)
    start_idx = array * ev_per_array
    end_idx = (array + 1) * ev_per_array
    print(f'for array = {array}, processing {start_idx} to {end_idx}')

    if start_idx > len(all_runs):
        print(f'oops! start idx is more than total number of events! bye bye!')
        return

    this_array_runs = all_runs[start_idx:end_idx]
    this_array_entries = all_entries[start_idx:end_idx]

    ### now let's go through our runs and make waterfall plot
    prev_run = None
    unfilt_dict = {}
    filt_dict = {}
    unfilt_spec = None
    filt_spec = None
    n_evs = len(this_array_runs)
    pbar = tqdm(total=n_evs, desc="Good events", unit="event")
    n_evs_this_run = 0
    for r in range(len(this_array_runs)):
        this_run = int(this_array_runs[r])
        this_ev = int(this_array_entries[r])

        ### check if we have a correlator object
        if prev_run is None:
            ### set up correlator
            corr = correlator.Correlator(run = this_run, entry = this_ev)
            prev_run = this_run

        ### update our correlator object for this run
        if prev_run != this_run:
            ### let's save our spec to the dict!
            unfilt_dict[int(prev_run)] = unfilt_spec.copy() / n_evs_this_run
            filt_dict[int(prev_run)] = filt_spec.copy() / n_evs_this_run
            unfilt_spec = None
            filt_spec = None
            n_evs_this_run = 0
            
            ### now update correlator
            corr.ChannelGeo.load_run_event(run = this_run, entry = this_ev)
            prev_run = this_run

        ### update our counter
        n_evs_this_run += 1

        ### load this event
        corr.ChannelGeo.load_event(this_ev)
        corr.ChannelGeo.load_waveforms()

        ### get our filtered and un-filtered wfs
        unfilt_wfs = np.asarray(corr.ChannelGeo.waveforms_unfilt)
        filt_wfs = np.asarray(corr.ChannelGeo.waveforms)
        times = np.arange(unfilt_wfs.shape[-1]) * (1/3)

        ### now let's get the fft
        unfilt_f, unfilt_vf = utils.fourierTransform(times, unfilt_wfs)
        unfilt_power = np.abs(unfilt_vf)**2
        filt_f, filt_vf = utils.fourierTransform(times, filt_wfs)
        filt_power = np.abs(filt_vf)**2

        ### now let's save!!!
        if unfilt_spec is None:
            unfilt_spec = unfilt_power.copy()
            filt_spec = filt_power.copy()
        else:
            unfilt_spec += unfilt_power
            filt_spec += filt_power

        pbar.update(1)

    pbar.close()
    
    ### save again
    unfilt_dict[int(this_run)] = unfilt_spec.copy() / n_evs_this_run
    filt_dict[int(this_run)] = filt_spec.copy() / n_evs_this_run

    ### now convert to gain
    unfilt_gain_dict = {}
    filt_gain_dict = {}
    for key in unfilt_dict:
        unfilt_gain_dict[key] = np.asarray(10 * np.log10(unfilt_dict[key])).tolist()
        filt_gain_dict[key] = np.asarray(10 * np.log10(filt_dict[key])).tolist()
    
    ### save to json!
    saving_path = f'/scratch/midway3/darcynewmark/satellites/jsons/muosfiltspecs_{array}_0.45corr_2nsmaxlag_oneborephi_wfp2pscaling.json'
    data = {
            'unfilt_gain_dict' : unfilt_gain_dict,
            'filt_gain_dict' : filt_gain_dict,
            'frequency' : np.asarray(filt_f).tolist(),
    }
    with open(saving_path, 'w') as f:
        json.dump(data, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--array", type = int, default = 0)
    args = parser.parse_args()

    waterfalls(args.array, ev_per_array=10)
