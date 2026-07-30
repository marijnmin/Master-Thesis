"""
EXP2 - Network topology evolution

Purpose:
Analyze how tie formation, tie breaking, and dynamic weights
reshape network topology and how these structural changes
relate to household adaptation behavior.

Research questions:
- SQ2.1: Effect of network dynamism
- SQ2.2: Sensitivity of different topologies to co-evolution

Main outputs:
- Network density
- Degree distributions
- Clustering
- Connected components
- Adaptation uptake
"""

from src.model import AdaptationModel
import pandas as pd
from mesa.batchrunner import batch_run

def q1(x):
    return x.quantile(0.25)

def q3(x):
    return x.quantile(0.75)

if __name__ == '__main__':
    parameter_sweep = {'seed': range(12345, 12345+50),
                       'nr_households': [1000],
                       'set_hh_adapted_at_start': [False], 
                       'opinion_dynamics_model': ['similarity_biased'],
                       'weight_opinion_others': [0.5],
                       'weight_SN_vs_PMT': ['empirical'],
                       'consider_measure_every_x_steps': [1],
                       'minimum_intention_to_consider_measure': [0.0001],
                       'threshold_similarity_bias': [0.4],
                       'flood_depth_in_m': [[99, 3, 1, 1, 1]],
                       'flood_time':  [[15]],
                       'network_structure_file_path': ['data/processed/network_structures/network_empirical.graphml'],
                       'flood_remembrance_period': [5],
                        'formation_probability': [0.005, 0.0075, 0.01, 0.0125, 0.015, 0.0175, 0.02, 0.0225],
                        'breaking_probability': [0.005, 0.0075, 0.01, 0.0125, 0.015, 0.0175, 0.02, 0.0225],
                        'sever_threshold': [0.3],
                        'base_family': [1.0],
                        'base_neighbor': [0.7],
                        'base_other': [0.5],
                        'enable_tie_dynamics': [True],
                        'enable_weight_dynamics': [False],
                        'collect_agent_data': [0],
                        'enable_micro_logging': [False]
                       }
    
    num_iterations = 1
    steps = 50

    results = batch_run(AdaptationModel,
                        number_processes=None,
                        parameters=parameter_sweep,
                        display_progress=True,
                        iterations = num_iterations,
                        max_steps=steps,
                        data_collection_period=5)
    
    results_df = pd.DataFrame(results)
    results_df['RunID'] = (results_df['Step'] == 0).cumsum() - 1
    
    input_params = ['formation_probability', 'breaking_probability']
    output_metrics = ['edges', 'net_edge_change', 'avg_degree', 'degree_centrality', 'betweenness_centrality', 
                        'density_nw', 'avg_clustering', 'fraction_adapted_any', 'avg_intention_SN', 'avg_intention_PMT_DP', 'avg_intention_PMT_WP']

    keep_model_data = ['seed', 'Step', 'RunID'] + input_params + output_metrics
    model_results = results_df[keep_model_data]
    
    model_results.to_csv('results/model_data_EXP2_tie_empirical.csv', index=False)
