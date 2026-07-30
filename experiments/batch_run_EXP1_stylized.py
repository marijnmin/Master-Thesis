"""
EXP1 - Baseline behavior analysis

Purpose:
Establish baseline model behavior across static and co-evolutionary
network configurations. This experiment provides the reference
scenarios used throughout the thesis for comparison and sensemaking.

Research questions:
- SQ2.2: Effect of initial network topology
- SQ2.3: Effect of dynamic weights
- SQ2.4: Relationship between connectivity and adaptation

Main outputs:
- Adaptation uptake
- PMT and social norm intentions
- Network metrics
- Baseline comparison datasets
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
                       'set_hh_adapted_at_start': [False, 0.5, 0.75], 
                       'opinion_dynamics_model': ['similarity_biased'],
                       'weight_opinion_others': [0.5],
                       'weight_SN_vs_PMT': ['empirical'],
                       'consider_measure_every_x_steps': [1],
                       'minimum_intention_to_consider_measure': [0.0001],
                       'threshold_similarity_bias': [0.4],
                       'flood_depth_in_m': [[99, 3, 1, 1, 1]],
                       'flood_time':  [[15]],
                       'network_structure_file_path': ['data/processed/network_structures/barabasi_albert_1000.graphml'],
                       'flood_remembrance_period': [5],
                        'formation_probability': [0.01],
                        'breaking_probability': [0.009],
                        'sever_threshold': [0.3],
                        'base_family': [1.0],
                        'base_neighbor': [0.7],
                        'base_other': [0.5],
                        'enable_tie_dynamics': [True, False],
                        'enable_weight_dynamics': [True, False],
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
                        data_collection_period=1)
    
    results_df = pd.DataFrame(results)
    results_df['RunID'] = (results_df['Step'] == 0).cumsum() - 1
    
    input_params = ['set_hh_adapted_at_start', 'enable_tie_dynamics', 'enable_weight_dynamics']
    output_metrics = ['edges', 'net_edge_change', 'avg_degree', 'degree_centrality', 'betweenness_centrality', 
                        'density_nw', 'avg_clustering', 'fraction_adapted_any', 'avg_intention_SN', 'avg_intention_PMT_DP', 'avg_intention_PMT_WP',
                        'avg_perceived_severity', 'avg_perceived_probability', 'avg_cost_dp', 'avg_cost_wp', 'avg_re_dp', 'avg_re_wp']

    keep_model_data = ['seed', 'Step', 'RunID'] + input_params + output_metrics
    model_results = results_df[keep_model_data]
    
    model_results.to_csv('results/model_data_EXP1_stylized.csv', index=False)