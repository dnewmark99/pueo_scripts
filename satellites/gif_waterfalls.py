import numpy as np
import os
import json
import glob
from PIL import Image
import re

def make_gif(fig_name, saving_name, base_path = '/scratch/midway3/darcynewmark/satellites'):
    ### get all our images
    path = f'{base_path}/{fig_name}'
    fnames = glob.glob(path)
    fnames = sorted(fnames, key=lambda f: int(re.search(r'run(\d+)', f).group(1)))

    ### now load
    images = [Image.open(f).convert('RGB') for f in fnames]

    ### save as gif
    images[0].save(f'{base_path}/{saving_name}.gif', save_all=True, append_images=images[1:], duration=100, loop=0)

if __name__ == "__main__":
    ### we've already saved a bunch of waterfalls and spectorgram plots -- let's combine into gif!
    fig_names = ['waterfall_oned_ForceTriggers_run*_vpol_V2.png' , 'waterfall_oned_ForceTriggers_run*_hpol_V2.png',]
    saving_names = ['waterfall_oned_ForceTriggers_vpol_V2','waterfall_oned_ForceTriggers_hpol_V2', ]

    for f in range(len(fig_names)):
        make_gif(fig_names[f], saving_names[f])

