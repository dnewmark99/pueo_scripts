import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import scipy
import ROOT
import os
import json
from matplotlib.colors import LogNorm
import matplotlib.cm as cm
import glob

def grab_data_json(base_path = '/scratch/midway3/darcynewmark/satellites/jsons'):

    data = {}
    path = f'{base_path}/smallerbatchmuospointingreco_*.json'
    fnames = [name for name in glob.glob(path)]
    fnames = sorted(fnames)

    ### read in our data
    for f in fnames:
        with open(f) as ff:
            temp_data = json.load(ff)

            ### check if this is the first dict we're loading in
            if len(data) == 0:
                ### save keys to our dict
                for key in temp_data:
                    data[key] = []

            ### now let's combine our dicts
            for key in data:
                data[key].extend(temp_data[key])

    return data

def two_d_plots(this_x_data, this_y_data, x_label, y_label, saving_name, title, log_space = False, x_min = -2, x_max = 2):
    nbins = 100

    ### set up bin edges
    if x_min is None:
        x_min, x_max = np.amin(this_x_data), np.amax(this_x_data)
    y_min, y_max = np.amin(this_y_data), np.amax(this_y_data)

    if log_space:
        x_data_bin_edges = np.logspace(np.log10(x_min), np.log10(x_max), nbins + 1)
    else:
        x_data_bin_edges = np.linspace(x_min, x_max, nbins + 1)
    
    y_data_bin_edges = np.linspace(y_min, y_max, nbins + 1)

    ### make our matrix
    M, _, _ = np.histogram2d(this_x_data, this_y_data, bins=[x_data_bin_edges, y_data_bin_edges],)

    ### plot!
    cm = plt.get_cmap("Spectral_r")
    lin_norm = matplotlib.colors.LogNorm(vmin=np.amin(M.T[M.T>0]), vmax=np.amax(M.T))

    fig, ax = plt.subplots(figsize=(10, 7))
    mesh = ax.pcolormesh(x_data_bin_edges, y_data_bin_edges, M.T, cmap=cm, norm = lin_norm)
    cb = fig.colorbar(mesh, ax=ax)
    cb.ax.set_ylabel("Number of Events", fontsize=20)
    cb.ax.minorticks_off()
    if log_space:
        ax.set_xscale('log')
    ax.set_title(title, fontsize = 20)
    ax.set_xlabel(x_label, fontsize = 20)
    ax.set_ylabel(y_label, fontsize = 20)
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.tick_params(axis='both', which='minor', labelsize=14)
    fig.tight_layout()
    plt.savefig(f'/scratch/midway3/darcynewmark/satellites/muospointing_twod_{saving_name}.png', dpi=200)
    plt.close(fig)

def plot_vars():
    ### let's read in our json data
    data = grab_data_json()
    
    ### unpack it all
    run = np.asarray(data['run'])
    entry = np.asarray(data['entry'])
    flag = np.asarray(data['flag'])
    groundcal_pol = np.asarray(data['groundcal_pol'])
    true_source_az = np.asarray(data['true_source_az'])
    true_source_el = np.asarray(data['true_source_el'])
    unfilt_reco_az_vpol = np.asarray(data['unfilt_reco_az_vpol'])
    unfilt_reco_el_vpol = np.asarray(data['unfilt_reco_el_vpol'])
    unfilt_reco_az_hpol = np.asarray(data['unfilt_reco_az_hpol'])
    unfilt_reco_el_hpol = np.asarray(data['unfilt_reco_el_hpol'])
    unfilt_csw_snr_vpol = np.asarray(data['unfilt_csw_snr_vpol'])
    unfilt_csw_snr_hpol = np.asarray(data['unfilt_csw_snr_hpol'])
    muosnotch_reco_az_vpol = np.asarray(data['muosnotch_reco_az_vpol'])
    muosnotch_reco_el_vpol = np.asarray(data['muosnotch_reco_el_vpol'])
    muosnotch_reco_az_hpol = np.asarray(data['muosnotch_reco_az_hpol'])
    muosnotch_reco_el_hpol = np.asarray(data['muosnotch_reco_el_hpol'])
    muosnotch_csw_snr_vpol = np.asarray(data['muosnotch_csw_snr_vpol'])
    muosnotch_csw_snr_hpol = np.asarray(data['muosnotch_csw_snr_hpol'])
    muostemplateremoval_reco_az_vpol = np.asarray(data['muostemplateremoval_reco_az_vpol'])
    muostemplateremoval_reco_el_vpol = np.asarray(data['muostemplateremoval_reco_el_vpol'])
    muostemplateremoval_reco_az_hpol = np.asarray(data['muostemplateremoval_reco_az_hpol'])
    muostemplateremoval_reco_el_hpol = np.asarray(data['muostemplateremoval_reco_el_hpol'])
    muostemplateremoval_csw_snr_vpol = np.asarray(data['muostemplateremoval_csw_snr_vpol'])
    muostemplateremoval_csw_snr_hpol = np.asarray(data['muostemplateremoval_csw_snr_hpol'])

    ### get some delta azimuth and elevation distributions
    unfilt_delta_az_vpol = true_source_az - unfilt_reco_az_vpol
    unfilt_delta_el_vpol = true_source_el - unfilt_reco_el_vpol
    unfilt_delta_az_hpol = true_source_az - unfilt_reco_az_hpol
    unfilt_delta_el_hpol = true_source_el - unfilt_reco_el_hpol
    muosnotch_delta_az_vpol = true_source_az - muosnotch_reco_az_vpol
    muosnotch_delta_el_vpol = true_source_el - muosnotch_reco_el_vpol
    muosnotch_delta_az_hpol = true_source_az - muosnotch_reco_az_hpol
    muosnotch_delta_el_hpol = true_source_el - muosnotch_reco_el_hpol
    muostemplateremoval_delta_az_vpol = true_source_az - muostemplateremoval_reco_az_vpol
    muostemplateremoval_delta_el_vpol = true_source_el - muostemplateremoval_reco_el_vpol
    muostemplateremoval_delta_az_hpol = true_source_az - muostemplateremoval_reco_az_hpol
    muostemplateremoval_delta_el_hpol = true_source_el - muostemplateremoval_reco_el_hpol

    ### mask our events now
    TD_vpol_mask = np.logical_and(flag == 'TD', groundcal_pol == 'V')
    TD_hpol_mask = np.logical_and(flag == 'TD', groundcal_pol == 'H')
    S200_vpol_mask = np.logical_and(flag == 'S200', groundcal_pol == 'V')
    S200_hpol_mask = np.logical_and(flag == 'S200', groundcal_pol == 'H')
    LDB_vpol_mask = np.logical_and(flag == 'LDB', groundcal_pol == 'V')
    LDB_hpol_mask = np.logical_and(flag == 'LDB', groundcal_pol == 'H')
    print(f'have {np.sum(TD_vpol_mask)} TD v-pol events, {np.sum(TD_hpol_mask)} TD h-pol events') 
    print(f'have {np.sum(S200_vpol_mask)} S200 v-pol events, {np.sum(S200_hpol_mask)} S200 h-pol events') 
    print(f'have {np.sum(LDB_vpol_mask)} LDB v-pol events, {np.sum(LDB_hpol_mask)} LDB h-pol events') 
    
    ### now let's make some  plots!!
    plotting_x_vars = [
                       unfilt_delta_az_vpol, unfilt_delta_el_vpol,
                       unfilt_delta_az_hpol, unfilt_delta_el_hpol,
                       muosnotch_delta_az_vpol, muosnotch_delta_el_vpol,
                       muosnotch_delta_az_hpol, muosnotch_delta_el_hpol,
                       muostemplateremoval_delta_az_vpol, muostemplateremoval_delta_el_vpol,
                       muostemplateremoval_delta_az_hpol, muostemplateremoval_delta_el_hpol,
                      ]
    plotting_y_vars = [
                       unfilt_csw_snr_vpol, unfilt_csw_snr_vpol,
                       unfilt_csw_snr_hpol, unfilt_csw_snr_hpol,
                       muosnotch_csw_snr_vpol, muosnotch_csw_snr_vpol,
                       muosnotch_csw_snr_hpol, muosnotch_csw_snr_hpol,
                       muostemplateremoval_csw_snr_vpol, muostemplateremoval_csw_snr_vpol,
                       muostemplateremoval_csw_snr_hpol, muostemplateremoval_csw_snr_hpol,
                      ]
    plotting_x_saving_name = [
                              'unfilt_delta_az_vpol', 'unfilt_delta_el_vpol',
                              'unfilt_delta_az_hpol', 'unfilt_delta_el_hpol',
                              'muosnotch_delta_az_vpol', 'muosnotch_delta_el_vpol',
                              'muosnotch_delta_az_hpol', 'muosnotch_delta_el_hpol',
                              'muostemplateremoval_delta_az_vpol', 'muostemplateremoval_delta_el_vpol',
                              'muostemplateremoval_delta_az_hpol', 'muostemplateremoval_delta_el_hpol',
                             ] 
    plotting_y_saving_name = [
                              'unfilt_csw_snr_vpol', 'unfilt_csw_snr_vpol',
                              'unfilt_csw_snr_hpol', 'unfilt_csw_snr_hpol',
                              'muosnotch_csw_snr_vpol', 'muosnotch_csw_snr_vpol',
                              'muosnotch_csw_snr_hpol', 'muosnotch_csw_snr_hpol',
                              'muostemplateremoval_csw_snr_vpol', 'muostemplateremoval_csw_snr_vpol',
                              'muostemplateremoval_csw_snr_hpol', 'muostemplateremoval_csw_snr_hpol',
                             ]
    plotting_titles = [
                       'No MUOS Filtering, V-Pol', 'No MUOS Filtering, V-Pol',
                       'No MUOS Filtering, H-Pol', 'No MUOS Filtering, H-Pol',
                       'MUOS Notched, V-Pol', 'MUOS Notched, V-Pol',
                       'MUOS Notched, H-Pol', 'MUOS Notched, H-Pol',
                       'MUOS Template Removal, V-Pol', 'MUOS Template Removal, V-Pol',
                       'MUOS Template Removal, H-Pol', 'MUOS Template Removal, H-Pol',
                      ]
    plotting_x_labels = [
                         'Delta Az', 'Detla El',
                         'Delta Az', 'Detla El',
                         'Delta Az', 'Detla El',
                         'Delta Az', 'Detla El',
                         'Delta Az', 'Detla El',
                         'Delta Az', 'Detla El',
                        ]
    plotting_y_labels = [
                         'CSW SNR', 'CSW SNR',
                         'CSW SNR', 'CSW SNR',
                         'CSW SNR', 'CSW SNR',
                         'CSW SNR', 'CSW SNR',
                         'CSW SNR', 'CSW SNR',
                         'CSW SNR', 'CSW SNR',
                        ]

    all_masks = [
                 TD_vpol_mask, TD_hpol_mask,
                 S200_vpol_mask, S200_hpol_mask,
                 LDB_vpol_mask, LDB_hpol_mask,
                ]
    all_masks_names = [
                       'TD (Tagged V-Pol)', 'TD (Tagged H-Pol)',
                       'S200 (Tagged V-Pol)', 'S200 (Tagged H-Pol)',
                       'LDB (Tagged V-Pol)', 'LDB (Tagged H-Pol)',
                      ]
    all_masks_saving_names = [
                              'TD_tagged_vpol', 'TD_tagged_hpol',
                              'S200_tagged_vpol', 'S200_tagged_hpol',
                              'LDB_tagged_vpol', 'LDB_tagged_hpol',
                             ]

    for p in range(len(plotting_x_vars)):
        this_x = plotting_x_vars[p]
        this_x_name = plotting_x_saving_name[p]
        this_y = plotting_y_vars[p]
        this_y_name = plotting_y_saving_name[p]
        this_plot_title = plotting_titles[p]

        ### loop over our masks
        for m in range(len(all_masks)):
            this_mask = all_masks[m]
            this_mask_name = all_masks_names[m]
            this_mask_saving_name = all_masks_saving_names[m]
            this_saving_name = f'{this_x_name}_{this_y_name}_{this_mask_saving_name}'

            ### now make 2D plots!!!
            two_d_plots(this_x[this_mask], this_y[this_mask], plotting_x_labels[p], plotting_y_labels[p], this_saving_name, f'{plotting_titles[p]}, {all_masks_names[m]}')
        
if __name__ == "__main__":
    plot_vars()
