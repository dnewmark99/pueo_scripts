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

import pueoTALON.pueoPythonAnalyzer.waveform as waveform
import pueoTALON.pueoPythonAnalyzer.plotter as pltr
import pueoTALON.pueoPythonAnalyzer.antenna as antenna
import pueoTALON.pueoPythonAnalyzer.correlator as correlator
import antennaUtils.response as antResponse
import pueoTALON.pueoPythonAnalyzer.utils as utils
import pueoTALON.pueoPythonAnalyzer.geography as geography

ROOT.gSystem.Load("libpueoEvent.so")

def get_muos_locs_per_run(runs):
    muos_locs_per_run = []

    ### loop over all runs to get times per force trigger
    prev_run = None
    for run in runs:
        this_run_muos_locs = [] ### save all muos locs for this run
        channels = waveform.Channels(run, 0) ### make channels object
        N_entry = channels.dataset.N() ### get total number of entries per run

        ### initialize geography helper
        muos_file = ROOT.TFile.Open(os.environ['PUEO_ROOT_DATA'] + "muos.root")
        geography_helper = geography.GeographyHelper(muosRootTree=muos_file)

        print(f'for run = {run}, N_entry = {N_entry}')

        for ev in range(N_entry):
            if len(this_run_muos_locs)>10:
                break
            channels.load_event(ev) ### load our event
            trigger_type = channels.dataset.header().trigType

            ### select only non-RF triggers (ie force triggers)
            if trigger_type != 1:
                ### update geography helper
                geography_helper.updatePosition(channels.dataset.gps())

                ### get event time to look up muos locations
                event_time = channels.triggerTime()

                ### get location of all 5 muos satellites at this event time
                muos_locs = np.asarray(geography_helper.get_expected_MUOS_location(channels.dataset.gps(), event_time))
                muos_el = muos_locs[:, 0]
                print(f'at event time = {event_time}, muos el = {muos_el}')

                ### save!
                this_run_muos_locs.append(muos_el)

        ### save
        print(f'done w run = {run}, this_run_muos_locs.shape = {np.asarray(this_run_muos_locs).shape}')
        muos_locs_per_run.append(this_run_muos_locs)

    return muos_locs_per_run

def plot_muos_loc_per_run(runs, muos_locs_per_run):
    ### now lets plot el per run!
    for idx, run in enumerate(runs):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.minorticks_on()

        this_run_muos_el = np.asarray(muos_locs_per_run[idx]).T ### shape = n muos x n evs

        cmap = plt.get_cmap('Spectral_r')
        norm = mpl.colors.Normalize(vmin=0, vmax=len(this_run_muos_el) - 1)
        for m in range(len(this_run_muos_el)):
            this_color = cmap(norm(m))
            this_muos_els = this_run_muos_el[m]
            this_muos_evs = np.arange(len(this_muos_els))

            ### now ploot!
            ax.plot(this_muos_evs, this_muos_els, color = this_color, linewidth = 2, label = f'MUOS #{m+1}')

        ax.set_title(f'MUOS Locations, Run {run}', fontsize = 20)
        ax.set_xlabel(f'Event Number', fontsize = 20)
        ax.set_ylabel(f'Elevation [deg]', fontsize = 20)
        ax.legend(fontsize=14, frameon=False)
        ax.tick_params(axis='both', which='both', labelsize=20)
        fig.tight_layout()
        fig.savefig(f'/scratch/midway3/darcynewmark/satellites/muoselevations_run{run}.png', dpi=300)
        plt.close(fig)

def plot_all_muos_locs():

if __name__ == "__main__":
    runs = [813, 1000]
    #muos_locs_per_run = get_muos_locs_per_run(runs)
    #plot_muos_loc_per_run(runs, muos_locs_per_run)
    plot_all_muos_locs()

