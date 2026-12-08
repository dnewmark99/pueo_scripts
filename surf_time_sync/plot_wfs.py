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

redacted = os.environ["REDACTED"]
os.environ["PUEO_ROOT_DATA"] = (f"https://pueo:{redacted}@pueo.uchicago.edu/data/pueo/postflight/rootified")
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
    ### now let's go through our runs and plot events 
    plotted_events = 0
    channels = waveform.Channels(run, 0) ### make channels object
    N_entry = channels.dataset.N() ### get total number of entries per run
    channel_names = np.asarray(channels.MI_ringphipol) ### get our channel names

    for ev in range(N_entry):
        if plotted_events >= n_evs:
            break
        
        channels.load_event(ev) ### load our event
        channels.load_waveforms(filter = False) ### load waveforms
        unfilt_wfs = channels.waveforms_unfilt
        times = np.arange(unfilt_wfs.shape[-1]) * (1/3)

        ### now let's plot !!!
        fig = plot_all_antennas(times, unfilt_wfs, channel_names, run, ev, savepath=f'/scratch/midway3/darcynewmark/surf_time_sync/rawwfs_time_run{run}_ev{ev}.png')
        plt.close(fig)
        plotted_events += 1

if __name__ == "__main__":
    process_data(run=1807, n_evs=3)

