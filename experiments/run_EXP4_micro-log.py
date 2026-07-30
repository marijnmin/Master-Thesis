"""
EXP4 - Micro-level agent analysis

Purpose:
Investigate adaptation dynamics at the individual household
level. This experiment focuses on identifying influential
agents, adaptation triggers, and the role of network
connectivity in adaptation decisions.

Research questions:
- SQ2.4: Relationship between connectivity and adaptation behavior

Main outputs:
- Agent trajectories
- Adaptation trigger classifications
- Influential agent rankings
- Connectivity statistics
- Micro-level network dynamics

Note:
Uses custom micro-level logging instead of the standard
Mesa DataCollector.
"""

from src.model import AdaptationModel
import pandas as pd

if __name__ == '__main__':

    seeds = range(12345, 12345+3)
    steps = 50

    all_agent_results = []

    for seed in seeds:

        print(f"Running seed {seed}...")

        model = AdaptationModel(
            seed=seed,
            nr_households=1000,
            set_hh_adapted_at_start=0.25,
            opinion_dynamics_model='similarity_biased',
            social_norm_calculation='connections',
            weight_opinion_others=0.5,
            weight_SN_vs_PMT='empirical',
            per_HH_adapted_to_SN_prob_midpoint=0.5,
            consider_measure_every_x_steps=1,
            network_structure_file_path='data/processed/network_structures/network_empirical.graphml',
            formation_probability=0.015,
            breaking_probability=0.0175,
            sever_threshold=0.3,
            enable_tie_dynamics=True,
            enable_weight_dynamics=True,
            collect_agent_data=1,
            enable_micro_logging=True
        )

        # run model
        for _ in range(steps):
            model.step()

        # export micro logs
        model.export_micro_logs(prefix=f"results/run_{seed}_base-empirical")

        # collect agent data from manual log
        agent_df = pd.DataFrame(model.agent_history)

        all_agent_results.append(agent_df)

    agent_results = pd.concat(all_agent_results, ignore_index=True)

    agent_results.to_csv(
        'results/agent_data_micro_log_test_base-empirical.csv',
        index=False
    )