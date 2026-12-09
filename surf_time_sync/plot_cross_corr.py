import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib as mpl
import scipy
import os
import json
from matplotlib.colors import LogNorm
import matplotlib.cm as cm
import glob
import functools
from functools import reduce

def plot_all_runs(all_runs):
    ### get our desired channels
    desired_ch = np.asarray(['0109V', '0111V', '0113V', '0115V',
                             '0117V', '0119V', '0121V', '0123V',])
    ref_ch = desired_ch[0]
    cmap = plt.get_cmap('Spectral_r')
    norm = mpl.colors.Normalize(vmin=0, vmax=len(desired_ch) - 1)
    nbins = 200
    min_bin_range = -0.4
    max_bin_range = 0.2

    ### loop over runs
    for run in all_runs:
        ### get data
        f = f'/scratch/midway3/darcynewmark/surf_time_sync/jsons/crosscorr_run{run}.json'
        with open(f) as ff:
            json_data = json.load(ff)

        max_lag_per_ch = np.asarray(json_data["max_lags"]).T
        
        ### plot !
        fig, ax = plt.subplots(figsize=(10, 6))
        for c in range(len(desired_ch)):
            ax.hist(max_lag_per_ch[c], color = cmap(norm(c)), bins = nbins, range = (min_bin_range, max_bin_range), linewidth = 1.5, histtype='step', linestyle = '-', label = f'{desired_ch[c]}')

        ax.set_title(f'SURF Timing, Run {run}', fontsize = 20)
        ax.set_xlabel(f'Max Lag Relative to {ref_ch} [ns]', fontsize = 20)
        ax.set_ylabel(f'Number of Events', fontsize = 20)
        ax.legend(fontsize=14, frameon=False)
        ax.tick_params(axis='both', which='both', labelsize=20)
        fig.tight_layout()
        fig.savefig(f'/scratch/midway3/darcynewmark/surf_time_sync/maxlagdistro_r{run}.png', dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    
    ### make list of runs
    all_runs = list(range(1807, 1827))
    plot_all_runs(all_runs)

