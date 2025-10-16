import json
import fsspec
import re
import hist
import dask
import awkward as ak
import hist.dask as hda
import dask_awkward as dak
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math

from coffea import util, processor
from coffea.nanoevents import NanoEventsFactory, NanoAODSchema
from coffea.analysis_tools import Weights
from coffea.dataset_tools import (
    apply_to_fileset,
    max_chunks,
    preprocess,
)

import dask
from dask.diagnostics import ProgressBar
from fastparquet import ParquetFile

import warnings
warnings.filterwarnings('ignore')

params_list = ['FatJet0_pt','FatJet0_phi','FatJet0_eta','FatJet0_msd','FatJet0_n2b1',
               'FatJet0_n3b1','FatJet0_tau1','FatJet0_tau2','FatJet0_tau3','FatJet0_pnetMass',
               'FatJet0_pnetWithMassQCD','FatJet0_pnetWithMassTvsQCD','FatJet0_pnetWithMassWvsQCD',
               'FatJet0_pnetWithMassZvsQCD','FatJet0_pnetQCD','FatJet0_pnetQCD0HF',
               'FatJet0_pnetQCD1HF','FatJet0_pnetQCD2HF','FatJet0_pnetTXbb','FatJet0_pnetTXcc',
               'FatJet0_pnetTXqq','FatJet0_pnetTXgg','FatJet0_pnetTXte','FatJet0_pnetTXtm',
               'FatJet0_pnetTXtt','FatJet1_pt','FatJet1_phi','FatJet1_eta','FatJet1_msd',
               'FatJet1_n2b1','FatJet1_n3b1','FatJet1_tau1','FatJet1_tau2','FatJet1_tau3',
               'FatJet1_pnetMass','FatJet1_pnetWithMassQCD','FatJet1_pnetWithMassTvsQCD',
               'FatJet1_pnetWithMassWvsQCD','FatJet1_pnetWithMassZvsQCD','FatJet1_pnetQCD',
               'FatJet1_pnetQCD0HF','FatJet1_pnetQCD1HF','FatJet1_pnetQCD2HF','FatJet1_pnetTXbb',
               'FatJet1_pnetTXcc','FatJet1_pnetTXqq','FatJet1_pnetTXgg','FatJet1_pnetTXte',
               'FatJet1_pnetTXtm','FatJet1_pnetTXtt','weight','Jet0_pt','Jet0_eta','Jet0_phi',
               'Jet0_mass','Jet1_pt','Jet1_eta','Jet1_phi','Jet1_mass','Jet2_pt','Jet2_eta',
               'Jet2_phi','Jet2_mass','JetClosestFatJet0_pt','JetClosestFatJet0_eta',
               'JetClosestFatJet0_phi','JetClosestFatJet0_mass']

def readInPrelim(namestxt, lengthstxt):
    data_names = np.genfromtxt(namestxt,dtype='str')
    data_lengths = np.genfromtxt(lengthstxt,dtype='int')
    return data_names, data_lengths

# Read in files prepared on EOS that I copied
def readInFiles(data_names, data_lengths, names_to_combine):
    filesets = {f"{name}": [f"/uscms/home/kkrzyzan/nobackup/ww/2022/{name}/parquet/signal-all/part"
            #+str(i).zfill(math.ceil(math.log10(data_lengths[j]))) + ".parquet" for i in range(data_lengths[j])]
                        + str(i)+ ".parquet" for i in range(data_lengths[j])]
            for j, name in enumerate(data_names)}
    
    filesets = combineSets(names_to_combine, filesets)
    return filesets

def combineSets(names_to_combine, filesets):
    for com in names_to_combine:
        r = re.compile(com)
        matched = list(filter(r.match, list(filesets.keys())))
        filesets[com.replace(".*", "")] = []
        for sample in matched:
            filesets[com.replace(".*", "")] = filesets[com.replace(".*", "")] + filesets[sample]
            del(filesets[sample])
    return filesets # is it necessary to retun this?

def getDictofFrames(filesets, params=['FatJet0_msd', 'Jet0_mass', 'Jet1_mass']):
    dict_of_frames = {}
    for key in list(filesets.keys()):
        print(key)
        frames = []
        for i in range(len(filesets[key])):
            pf_temp = ParquetFile(filesets[key][i])
            df_temp = pf_temp.to_pandas()
            frames.append(df_temp[params])
        df = pd.concat(frames)
        dict_of_frames[key] = df
    return dict_of_frames

def compressDict(dict_of_frames):
    dict_of_frames['Tops'] = pd.concat([dict_of_frames['Tbar'],dict_of_frames['TT'], dict_of_frames['TWminus']])
    dict_of_frames.pop('Tbar', None)
    dict_of_frames.pop('TT', None)
    dict_of_frames.pop('TWminus', None)
    
    dict_of_frames['ggF'] = pd.concat([dict_of_frames['ggZH'],dict_of_frames['GluGluH']])
    dict_of_frames.pop('ggZH', None)
    dict_of_frames.pop('GluGluH', None)
    
    dict_of_frames['VBFV'] = pd.concat([dict_of_frames['VBFW'], dict_of_frames['VBFZ']])
    dict_of_frames.pop('VBFW', None)
    dict_of_frames.pop('VBFZ', None)
    
    dict_of_frames['VH'] = pd.concat([dict_of_frames['ZH'], dict_of_frames['WH']])
    dict_of_frames.pop('ZH', None)
    dict_of_frames.pop('WH', None)
    return dict_of_frames

def processFiles(namestxt, lengthstxt, names_to_combine, 
                 params=['FatJet0_msd', 'Jet0_mass', 'Jet1_mass'], compress=True):
    data_names, data_lengths = readInPrelim(namestxt, lengthstxt)
    filesets = readInFiles(data_names, data_lengths, names_to_combine)
    dict_of_frames = getDictofFrames(filesets, params)
    if(compress):
        dict_of_frames = compressDict(dict_of_frames)
    return dict_of_frames


# Making plots
    
def plotSourcesStacked(dict_of_what, names, parameter, bins = np.arange(0,500,10), 
                title="", cm=0, color=None, log=True):
    n, bins0, patches = plt.hist([[x for xs in list(dict_of_what[name][parameter]) for x in xs] 
                                  for name in names],
                                 bins = bins, log = log, label = names, stacked=True,
                                 color=color)
    if(cm!=0):
        for c, p in zip(np.arange(0, len(names))/(len(names)-1), patches):
            plt.setp(p, 'facecolor', cm(c))

    plt.legend(bbox_to_anchor=(1, 1))
    plt.ylabel("Frequency")
    plt.xlabel(parameter)
    plt.title(title)

def plotSources(dict_of_what, names, parameter, bins = np.arange(0,500,10), title="", stacked=True, cm=0, color=None, log=True, show=False):
    if(not stacked):
        for name in names:
            plt.hist(dict_of_what[name][parameter], bins = bins,
                     log = log, histtype='step', label = name)
    else:
        n, bins0, patches = plt.hist([dict_of_what[name][parameter] for name in names],
                                     bins = bins, log = log, label = names, stacked=True,
                                     color=color)
        if(cm!=0):
            for c, p in zip(np.arange(0, len(names))/(len(names)-1), patches):
                plt.setp(p, 'facecolor', cm(c))

    plt.legend(bbox_to_anchor=(1, 1))
    plt.ylabel("Frequency")
    plt.xlabel(parameter)
    plt.title(title)
    if(show):
        plt.show()
    if(not show): 
        plt.savefig("1D/stacked/" + parameter + ".png", bbox_inches='tight')
        plt.clf()

def plotSourcesNotStacked(dict_of_what, names, parameter, bins = np.arange(0,500,10), title="", log=True):
    n = len(names)
    colors = plt.cm.Spectral(np.linspace(0,1,n))
    for i, name in enumerate(names):
        plt.hist(dict_of_what[name][parameter], bins = bins, density=True,
                 log = log, histtype='step', label = name, color=colors[i])

    plt.legend(bbox_to_anchor=(1, 1))
    plt.ylabel("Frequency")
    plt.xlabel(parameter)
    plt.title(title)
    plt.savefig("1D/shape/" + parameter + ".png", bbox_inches='tight')
    plt.clf()

def plotCut(dict_of_what, names, parameter, bins = np.arange(0,500,10), lower_lim = 0, 
            upper_lim= np.inf, title="", cm=0, color=None, log=True, show=True):

    n, bins0, patches = plt.hist([dict_of_what[name][parameter]
                                    [np.logical_and(dict_of_what[name][parameter]>lower_lim, 
                                  dict_of_what[name][parameter]<upper_lim)] for name in names],
                                 bins = bins, log = log, label = names, stacked=True,
                                 color=color)
    if(cm!=0):
        for c, p in zip(np.arange(0, len(names))/(len(names)-1), patches):
            plt.setp(p, 'facecolor', cm(c))

    plt.legend(bbox_to_anchor=(1, 1))
    plt.ylabel("Frequency")
    plt.xlabel(parameter)
    plt.title(title)
    if(show):
        plt.show()
    if(not show): 
        plt.savefig("1D/stacked/" + parameter + ".png", bbox_inches='tight')
        plt.clf()

# "Shaped" and "Not Stacked" are the same.
def plotCutShaped(dict_of_what, names, parameter, bins = np.arange(0,500,10), lower_lim = 0, 
            upper_lim= np.inf, title="", cm=0, color=None, log=True, show=True):

    n = len(names)
    colors = plt.cm.Spectral(np.linspace(0,1,n))
    for i, name in enumerate(names):
        plt.hist(dict_of_what[name][parameter][np.logical_and(dict_of_what[name][parameter]>lower_lim,
                                                              dict_of_what[name][parameter]<upper_lim)], 
                 bins = bins, density=True,
                 log = log, histtype='step', label = name, color=colors[i])

    plt.legend(bbox_to_anchor=(1, 1))
    plt.ylabel("Frequency")
    plt.xlabel(parameter)
    plt.title(title)
    if(show):
        plt.show()
    if(not show): 
        plt.savefig("1D/shape/" + parameter + ".png", bbox_inches='tight')
        plt.clf()

# Making cuts 
def makeMask(cut_mask, par_list, lower_lim, upper_lim):
    return np.logical_and(cut_mask, np.logical_and(par_list>= lower_lim, par_list<= upper_lim))

def makeCut(dict_of_what, name, parameter, limits):
    if(type(parameter) == str):
        temp = parameter
        parameter = [temp]

    weights = np.array(list(dict_of_what[name]['weight']))

    # cut_mask = np.logical_and(par_list>= lower_lim, par_list<= upper_lim)
    cut_mask = [True for x in weights]

    for i, par in enumerate(parameter):
        par_list = np.array(list(dict_of_what[name][par].fillna(-999)))
        cut_mask = makeMask(cut_mask, par_list, limits[i][0], limits[i][1])
    
    return np.sum(weights[cut_mask])
