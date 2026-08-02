# FAST-ABM Co-Evolutionary Network Extension

This repository contains the code developed for the MSc thesis:

"Co-Evolutionary Social Network Dynamics in Household Flood Adaptation"

## Overview

This project extends the Flood Adaptation via Social Transformation
(FAST-ABM) framework with co-evolutionary social network dynamics.
This original model can be found at:
https://github.com/thoridw/FAST-ABM

FAST-ABM has been used in the work by Wagenblast, Thorid and Warnier, Martijn and Filatova, Tatiana, Evolving social norm perceptions create potential tipping points for transformational climate change adaptation (May 01, 2026). Available at SSRN: https://ssrn.com/abstract=6751340 or http://dx.doi.org/10.2139/ssrn.6751340

The extension introduces:

- Dynamic tie formation
- Dynamic tie breaking
- Dynamic edge weights
- Micro-level logging for agent trajectory analysis

The objective is to investigate how changing social network structures
influence the diffusion of household flood adaptation behavior.

## Thesis

This repository accompanies the MSc thesis of Marijn Min. The thesis can be found at:
https://resolver.tudelft.nl/uuid:c3e3c519-936b-49fc-bbab-a5f92b22514d

Main research question:

> How can the co-evolutionary restructuring of social networks be modeled
> to better understand the diffusion of household flood adaptation behavior?

## Repository Structure

```text
├── LICENSE.txt               # Legal open-source license for the repository
├── README.md                 # Project overview and info
├── requirements.txt          # Python dependencies required to run the project
├── setup.py                  # Package installation script
├── .gitignore                # Files and directories ignored by Git
├── data                      # Project datasets
│   ├── processed             # Cleaned and transformed data ready for modeling
│   │   ├── logistic_regression_PMT  # Processed data for PMT logistic regression models
│   │   └── network_structures       # Processed network graph data
│   └── raw                   # Original survey data
├── experiments               # Scripts and configurations for running experiments and collecting data
├── notebooks                 # Jupyter notebooks for analysis
│   ├── Experiments analysis  # Notebooks evaluating experimental outcomes
│   └── Preliminary data analysis # Initial analyses to understand model mechanics
├── reports                   # Formal experiment logs and documentation
│   ├── EXP1 results          # Figures for Experiment 1
│   ├── EXP2 results          # Figures for Experiment 2
│   ├── EXP3 results          # Figures for Experiment 3
│   └── EXP4 results          # Figures for Experiment 4
├── results                   # Generated output files from experiments and preliminary analysis
│   ├── ANOVA                 # ANOVA statistical test outputs
│   ├── Old results           # Archived/legacy experiment outputs
│   └── regression_outputs    # Regression outputs
├── src                       # Source code folder, containing the files to run the model
    ├── agent.py              # Python file containing the agent class  
    ├── batch_run_model.py    # Setup for paralellised model runs
    ├── datacollection_district.py          # Sets up datacollection to collect data within districts   
    ├── datacollection.py     # Allows data collection in paralellised model runs
    ├── functions.py          # Additional functions used  
    ├── model.py              # Python file containing the model class
    ├── run_model.py          # Setup for non-parallelised model runs 
```

## Notes

- Data/raw folder is empty, as the raw data is not used in this research
- src/delftblue includes an additional set of agent and model python files that were used specifically to run experiments on the DHPC.