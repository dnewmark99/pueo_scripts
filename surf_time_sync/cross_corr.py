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

redacted = os.environ["REDACTED"]
os.environ["PUEO_ROOT_DATA"] = (f"https://pueo:{redacted}@pueo.uchicago.edu/data/pueo/postflight/rootified")
ROOT.gSystem.Load("libpueoEvent.so")

def process_data(run, orig_dt = 1/3.0, upsample_factor=10):
    
    channels = waveform.Channels(run, 0) ### make channels object
    N_entry = channels.dataset.N() ### get total number of entries per run
    channel_names = np.asarray(channels.MI_ringphipol) ### get our channel names
    
    ### get our desired channels
    desired_ch = np.asarray(['0109V', '0111V', '0113V', '0115V',
                             '0117V', '0119V', '0121V', '0123V',])
    ref_ch = desired_ch[0]
    dt = orig_dt/upsample_factor 
    
    run_num = []
    entry_num = []
    max_lags = []
    max_corrs = []
    for ev in range(N_entry):
        channels.load_event(ev) ### load our event
        channels.load_waveforms(filter = False) ### load waveforms
        unfilt_wfs = channels.waveforms_unfilt
        upsampled_unfilt_wfs = scipy.signal.resample(unfilt_wfs, len(unfilt_wfs[0])*upsample_factor, axis=-1)  
        times = np.arange(upsampled_unfilt_wfs.shape[-1]) * dt 

        ### cross correlate each channel with the reference
        ref_ch_mask = np.isin(channels.MI_ringphipol, np.asarray([ref_ch])) ### mask out our special channel
        ref_ch_wf = upsampled_unfilt_wfs[ref_ch_mask].flatten()
        normalized_ref_ch_wf = (ref_ch_wf - np.mean(ref_ch_wf)) / np.sqrt(np.sum(np.abs(ref_ch_wf - np.mean(ref_ch_wf))**2))
            
        this_max_lags = []
        this_max_corrs = []
        for c in desired_ch:
            this_ch_mask = np.isin(channels.MI_ringphipol, np.asarray([c]))
            this_ch_wf = upsampled_unfilt_wfs[this_ch_mask].flatten()
            
            normalized_this_ch_wf = (this_ch_wf - np.mean(this_ch_wf)) / np.sqrt(np.sum(np.abs(this_ch_wf - np.mean(this_ch_wf))**2))
            normalized_correlation = scipy.signal.correlate(normalized_ref_ch_wf, normalized_this_ch_wf, mode='full', method='fft')
            lags = scipy.signal.correlation_lags(len(normalized_ref_ch_wf), len(normalized_this_ch_wf), mode='full')
            max_lag = lags[np.argmax(normalized_correlation)]
            max_lag_ns = max_lag * dt
            max_corr = np.amax(normalized_correlation)
            
            this_max_lags.append(max_lag_ns)
            this_max_corrs.append(max_corr)

        ### save!
        run_num.append(int(run))
        entry_num.append(int(ev))
        max_lags.append(np.asarray(this_max_lags).tolist())
        max_corrs.append(np.asarray(this_max_corrs).tolist())

    ### save to json
    saving_path = f'/scratch/midway3/darcynewmark/surf_time_sync/jsons/crosscorr_run{run}.json'
    data = {
        'run': run_num,
        'entry': entry_num,
        'max_lags': max_lags,
        'max_corrs': max_corrs,
    }
    with open(saving_path, 'w') as f:
        json.dump(data, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--array", type = int, default = 0)
    args = parser.parse_args()
    
    ### make list of runs
    runs = list(range(1807, 1827))
    this_run = runs[args.array]
    
    print(f'total of {len(runs)} runs, for array = {args.array}, processing {this_run}')
    process_data(run=int(this_run))

