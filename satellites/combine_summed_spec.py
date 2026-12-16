import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import os
import json
import glob
import ROOT

import pueoTALON.pueoPythonAnalyzer.waveform as waveform
import pueoTALON.pueoPythonAnalyzer.plotter as pltr
import pueoTALON.pueoPythonAnalyzer.antenna as antenna
import pueoTALON.pueoPythonAnalyzer.correlator as correlator
import antennaUtils.response as antResponse
import pueoTALON.pueoPythonAnalyzer.utils as utils
import pueoTALON.pueoPythonAnalyzer.geography as geography
import pueoTALON.pueoPythonAnalyzer.plotter as pltr

ROOT.gSystem.Load("libpueoEvent.so")

def plot_one_d_specs():
    runs = list(range(783, 1403))
    runs = [783]
    json_path = f'/scratch/midway3/darcynewmark/satellites/jsons/muosfiltspecs_0.json' 
    fnames = [name for name in glob.glob(json_path)]
    fnames = sorted(fnames)
   
    ### loop over json files until we get all the data for each run
    for run in runs:
        with open(json_path) as f:
            data = json.load(f)

        print(f'reading in data from {json_path}')
        unfilt_gain_dict = data['unfilt_gain_dict']
        filt_gain_dict = data['filt_gain_dict']
        frequency = np.asarray(data['frequency'])

        for key in unfilt_gain_dict:
            this_run = int(key)
            this_run_unfilt_specs = unfilt_gain_dict[key]
            this_run_filt_specs = filt_gain_dict[key]
            
            n_ch = len(this_run_unfilt_specs)

            for c in range(n_ch):
                fig, ax = plt.subplots(figsize=(10, 6))
                ax.plot(frequency, this_run_unfilt_specs[c], color = 'black', label = 'Unfiltered')
                ax.plot(frequency, this_run_filt_specs[c], color = 'red', label = 'MUOS Filtered')
                ax.set_title(f'Run{this_run}, Ch #{c}', fontsize = 20)
                ax.set_xlabel(f'Frequency [GHz]', fontsize = 20)
                ax.set_ylabel(f'Average Gain [dB]', fontsize = 20)
                ax.legend(fontsize=14, frameon=False)
                ax.minorticks_on()
                ax.tick_params(axis='both', which='both', labelsize=20)
                ax.set_xlim(0,1.5)
                fig.tight_layout()
                fig.savefig(f'/scratch/midway3/darcynewmark/satellites/summedspec_run{this_run}_ch{c}.png', dpi=100)
                plt.close(fig)

def compare_one_d_specs():
    files = [
             '/scratch/midway3/darcynewmark/satellites/jsons/muosfiltspecs_0_0.45corr_2nsmaxlag.json',
             '/scratch/midway3/darcynewmark/satellites/jsons/muosfiltspecs_0_0.45corr_2nsmaxlag_oneborephi.json',
            ]
    names = ['9 Ch Template', '3 Ch Template',]
    colors = ['#1e90ff', '#21b2aa', '#c71585',]

    ### read in our data
    all_filt_gain_dicts = []
    
    for json_path in files:
        print(f'reading in data from {json_path}')
        
        with open(json_path) as f:
            data = json.load(f)
            unfilt_gain_dict = data['unfilt_gain_dict']
            filt_gain_dict = data['filt_gain_dict']
            frequency = np.asarray(data['frequency'])

            all_filt_gain_dicts.append(filt_gain_dict)

    ### now plert time
    pueo = ROOT.pueo
    pueo.GeomTool.setDefaultGeometry(1, 'jan26')
    geomTool = pueo.GeomTool.Instance()
    
    for key in unfilt_gain_dict:
        this_run = int(key)
        this_run_unfilt_specs = unfilt_gain_dict[key]
        
        n_ch = len(this_run_unfilt_specs)

        for c in range(n_ch):
            this_ring = geomTool.getRingFromChanIndex(c)
            this_phi = geomTool.getPhiSector(c)
            ant_name = f'{this_ring:02d}{this_phi:02d}'
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(frequency, this_run_unfilt_specs[c], color = 'black', label = 'Unfiltered')
            
            for f in range(len(all_filt_gain_dicts)):
                ax.plot(frequency, all_filt_gain_dicts[f][key][c], color = colors[f], label = f'{names[f]}')
            
            ax.set_title(f'Run{this_run}, Ch #{c}, {ant_name}', fontsize = 20)
            ax.set_xlabel(f'Frequency [GHz]', fontsize = 20)
            ax.set_ylabel(f'Average Gain [dB]', fontsize = 20)
            ax.legend(fontsize=14, frameon=False)
            ax.minorticks_on()
            ax.tick_params(axis='both', which='both', labelsize=20)
            ax.set_xlim(0,1.5)
            fig.tight_layout()
            fig.savefig(f'/scratch/midway3/darcynewmark/satellites/summedspec_run{this_run}_ch{c}.png', dpi=100)
            plt.close(fig)

if __name__ == "__main__":
    #plot_one_d_specs()
    compare_one_d_specs()
