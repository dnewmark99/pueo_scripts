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
from scipy.ndimage import median_filter
from scipy.stats import theilslopes
from scipy.signal import find_peaks

import pueoTALON.pueoPythonAnalyzer.eventSummary as summary
import pueoTALON.pueoPythonAnalyzer.waveform as waveform
import pueoTALON.pueoPythonAnalyzer.plotter as pltr
import pueoTALON.pueoPythonAnalyzer.antenna as antenna
import pueoTALON.pueoPythonAnalyzer.correlator as correlator
import antennaUtils.response as antResponse
import pueoTALON.pueoPythonAnalyzer.utils as utils
import pueoTALON.pueoPythonAnalyzer.geography as geography

ROOT.gSystem.Load("libpueoEvent.so")

def reduce_runs(runs, evs, max_evs=2000):
    mask = np.zeros(len(runs), dtype=bool)
    rng = np.random.default_rng(seed=42)

    for run in np.unique(runs):
        run_idx = np.where(runs == run)[0]

        if len(run_idx) <= max_evs:
            mask[run_idx] = True
        else:
            selected = rng.choice(run_idx, max_evs, replace=False)
            mask[selected] = True

    return mask

def robust_linear_baseline(f, gain, win_ghz=0.1, n_iter=10, clip_db=8.0, mask=None):
    """
    Robust line fit of gain (dB) vs f (GHz). Returns baseline (dB), bool array of bins used.
    mask: True = allowed in fit (set False for e.g. MUOS 0.36-0.38).
    """
    ok = np.ones(len(f), bool) if mask is None else mask.copy()

    ### seed: wide running median, edges trimmed, Theil-Sen line (tolerates ~29% outliers)
    df = np.median(np.diff(f))
    w = max(3, int(round(win_ghz / df)) | 1)
    w = min(w, len(f) - 1 | 1)
    med = median_filter(gain, size=w, mode='nearest')
    seed = ok.copy()
    seed[:w // 2] = False
    seed[len(f) - w // 2:] = False
    step = max(1, w // 2)                       # med is correlated over w bins; thin it
    sl, ic = theilslopes(med[seed][::step], f[seed][::step])[:2]

    ### refine on RAW gain: least squares, clip only upward outliers
    use = ok.copy()
    for _ in range(n_iter):
        res = gain - (sl * f + ic)
        new = ok & (res < clip_db)              # spikes only add power
        if new.sum() < 10 or np.array_equal(new, use):
            break
        use = new
        sl, ic = np.polyfit(f[use], gain[use], 1)
        ### re-center so the line sits at the noise MEDIAN, not the clipped mean
        ic += np.median(gain[ok] - (sl * f[ok] + ic))

    return sl * f + ic, use

def find_cw_peaks(f, residual, min_cw_gain=10.0, min_prominence=None, max_width_ghz=None, distance=3):
    """
    f, residual : 1D arrays (residual = gain - baseline, in dB)
    min_cw_gain : minimum height above the baseline (dB)
    min_prominence : minimum rise above the surrounding local floor (dB).
                     Defaults to ~min_cw_gain * 0.7
    max_width_ghz  : optional, reject features wider than this (not CW-like)
    Returns dict with peak indices, frequencies, heights, prominences, widths.
    """
    if min_prominence is None:
        min_prominence = 0.7 * min_cw_gain

    df = np.median(np.diff(f))
    kwargs = dict(height=min_cw_gain, prominence=min_prominence)
    if max_width_ghz is not None:
        kwargs['width'] = (None, max_width_ghz / df)   # width is in bins
    if distance is not None:
        kwargs['distance'] = distance

    idx, props = find_peaks(residual, **kwargs)

    # width at half prominence, in GHz
    if len(idx):
        from scipy.signal import peak_widths
        widths_bins = peak_widths(residual, idx, rel_height=0.5)[0]
    else:
        widths_bins = np.array([])

    return dict(idx=idx,
                freq=f[idx],
                height=residual[idx],
                prominence=props['prominences'],
                width_ghz=widths_bins * df)

def save_cw_metrics(array, ev_per_array = 2000, DEBUG_PLOTS = False):
    all_runs = []
    all_entries = []
    all_flags = []
    all_groundcal_pol = []

    ### get some ground cal events
    ground_cal_names = ['TD', 'S200', 'LDB']
    source_loc_names = ['taylor_dome', 'S+200', 'ldb']
    #for g in range(len(ground_cal_names)):
    for g in range(1):
        ground_cal_name = ground_cal_names[g]
        source_loc_name = source_loc_names[g]
        groundcal_events = np.genfromtxt(os.environ['PUEO_ANALYSIS_TOOLS'] + f'/pueoTALON/lookup/my{ground_cal_name}_list.csv', delimiter=',', names=True, dtype=None)
        groundcal_runs = np.asarray(groundcal_events['run'])
        groundcal_evs = np.asarray(groundcal_events['entry_number'])
        groundcal_pol = np.asarray(groundcal_events['pol'])
        ### down sample for testing
        groundcal_runs = groundcal_runs[:20]
        groundcal_evs = groundcal_evs[:20]
        groundcal_pol = groundcal_pol[:20]
        total_groundcal_events = len(groundcal_runs)
        [all_runs.append(int(r)) for r in groundcal_runs]
        [all_entries.append(int(e)) for e in groundcal_evs]
        [all_flags.append(ground_cal_name) for x in range(len(groundcal_runs))]
        [all_groundcal_pol.append(p) for p in groundcal_pol]

    ### use some force triggers from ALL runs!
    path = f'/scratch/midway3/darcynewmark/useful/nonrftriggers_run783_run1402.json'
    with open(path) as f:
        force_dict = json.load(f)
    force_runs = np.asarray(force_dict['run'])
    force_evs = np.asarray(force_dict['entry'])
    ### down sample
    mask = reduce_runs(force_runs, force_evs)
    force_runs = force_runs[mask]
    force_evs = force_evs[mask]
    total_forcetrigger_events = len(force_evs)
    [all_runs.append(int(r)) for r in force_runs]
    [all_entries.append(int(e)) for e in force_evs]
    [all_flags.append('Force') for x in range(len(force_runs))]
    [all_groundcal_pol.append(0) for x in range(len(force_runs))]

    print(f'total of {len(all_runs)} events to process!')
    print(f'total of {total_groundcal_events} ground cal and {total_forcetrigger_events} force triggers events !')
    
    ### let's chunk up run, entry for this array!
    all_runs = np.asarray(all_runs)
    all_entries = np.asarray(all_entries)
    all_flags = np.asarray(all_flags)
    all_groundcal_pol = np.asarray(all_groundcal_pol)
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

    ### some general things to save
    run = []
    entry = []
    flag = []
    groundcal_pol = []

    ### cw things
    max_median_ratio = [] 

    ### now loop over our data and check!
    prev_run = None
    polarizations = ['V', 'H']
    min_freq, max_freq = 0.25, 1.4
    smaller_min_freq, smaller_max_freq = 0.3, 1.2
    min_cw_gain = 10 ### minimum gain (in dB) above expectation to consider "CW"
    for r in range(len(this_array_runs)):
        this_run = int(this_array_runs[r])
        this_ev = int(this_array_entries[r])
        this_flag = this_array_flags[r]
        this_groundcal_pol = this_array_groundcal_pol[r]
        print(f'on run = {this_run} and ev = {this_ev}')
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

        ### get some flags
        this_event_summary = ROOT.PueoEventSummary()
        qual = corr.ChannelGeo.qualityCheck(this_event_summary)
        this_blast_flag = this_event_summary.flags.isPayloadBlast
        this_sat_flag = this_event_summary.flags.isSaturated
        this_deadtime_flag = this_event_summary.flags.isInDeadtime
        this_low_channel_rms_flag = this_event_summary.flags.lowChannelThermal

        if not any([this_blast_flag, this_sat_flag, this_deadtime_flag, this_low_channel_rms_flag]):
            ### load our wfs
            corr.ChannelGeo.load_waveforms()

            ### set up plot (if using)
            if DEBUG_PLOTS:
                fig, (ax, ax_freq) = plt.subplots(2, 1, figsize=(10, 12))
                ax.minorticks_on()
                ax_freq.minorticks_on()
                colors = ['#1e90ff', '#d62728']
                plotting_max_gain = 0

            ### now let's get csw per polarization!
            for poli_idx, poli in enumerate(polarizations):
                ### reconstruct our sky map
                _, _, _, _, _, zoomedpeak_zen, zoomedpeak_az, _, _, _ = corr.reconstruct(poli, zoom_angle_range=7, N_peaks=1)
                el = 90 - zoomedpeak_zen[0][0]
                az = zoomedpeak_az[0][0]
             
                ### now get coherent sum
                cohsum, overlap_start, overlap_end = corr.coherent_sum(90-el, az, polarization=poli, return_overlap_boundaries=True)
                cohsum_snr = utils.SNR(cohsum, dynamic_rms_window = True, valid_window = (overlap_start, overlap_end))
                cohsum = cohsum[overlap_start:overlap_end]
                times = np.arange(cohsum.size)*corr.dt

                ### get fft
                dt = times[1] - times[0]
                f, vf = utils.fourierTransform(times, cohsum)
                gain = utils.volt_to_dB(np.abs(vf))    

                ### let's look for "spikes" in the frequency domain!
                ### first, let's only consider within our primary frequnecy range (0.25-1.4)
                freq_mask = np.logical_and(f > min_freq, f < max_freq)
                f = f[freq_mask]
                gain = gain[freq_mask]
                
                ### now let's try to find some peaks in frequency!
                ### first, cut off the edges of frequency spectrum to avoid biasing things
                narrow_band_freq_mask = np.logical_and(f > smaller_min_freq, f < smaller_max_freq)
                narrow_band_f = f[narrow_band_freq_mask]
                narrow_band_gain = gain[narrow_band_freq_mask]

                ### now let's try to fit for the baseline of the frequency -- then can look for things min_cw_gain dB above baseline!
                base, used = robust_linear_baseline(narrow_band_f, narrow_band_gain)
                residual = narrow_band_gain - base
                peaks = find_cw_peaks(narrow_band_f, residual, min_cw_gain=min_cw_gain)
                n_peaks = len(peaks['idx'])
                max_resid = residual.max()
                max_resid_freq = narrow_band_f[np.argmax(residual)]

                if DEBUG_PLOTS:
                    ### plot our csw time and freq domain!
                    ax.plot(times, cohsum, color = colors[poli_idx], label = f'CSW {poli}-pol')
                    ax_freq.plot(f, gain, color = colors[poli_idx], label = f'CSW FFT {poli}-pol, {n_peaks} Peaks Found')
                    ax_freq.plot(narrow_band_f, base, color = colors[poli_idx], linestyle = '--', linewidth = 3)
                    ax_freq.plot(narrow_band_f[peaks['idx']], narrow_band_gain[peaks['idx']], 'v', color=colors[poli_idx], markersize=10)
                    if np.amax(gain) > plotting_max_gain:
                        plotting_max_gain = np.amax(gain)

            ### save our plot!
            if DEBUG_PLOTS:
                ax.set_title(f'Run = {this_run}, Ev = {this_ev}')
                ax.set_xlabel(f'Times [ns]', fontsize = 20)
                ax.set_ylabel(f'Voltage [mV]', fontsize = 20)
                ax_freq.axvspan(min_freq, smaller_min_freq, color="black", alpha=0.3)
                ax_freq.axvspan(smaller_max_freq, max_freq, color="black", alpha=0.3)
                ax_freq.set_xlabel(f'Frequency [GHz]', fontsize = 20)
                ax_freq.set_ylabel(f'Gain [dB]', fontsize = 20)
                ax.tick_params(axis='both', which='both', labelsize=20)
                ax_freq.tick_params(axis='both', which='both', labelsize=20)
                ax.legend(fontsize=16, frameon=False)
                ax_freq.legend(fontsize=16, frameon=False)
                ax_freq.set_ylim(0,plotting_max_gain*1.1)
                ax_freq.set_xlim(min_freq, max_freq)
                fig.tight_layout()
                fig.savefig(f'/scratch/midway3/darcynewmark/satellites/cwmetricsdebug_run{this_run}_ev{this_ev}.png', dpi=100)
                plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--array", type = int, default = 0)
    args = parser.parse_args()

    save_cw_metrics(args.array, ev_per_array = 40, DEBUG_PLOTS = True)
