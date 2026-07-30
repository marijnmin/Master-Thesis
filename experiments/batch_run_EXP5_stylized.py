"""
EXP5 - High-adaptation scenario analysis

Purpose:
Compare static and co-evolutionary model configurations
under conditions where adaptation uptake is already known
to be relatively high. The goal is to identify whether
co-evolution provides additional explanatory power when
adaptation is prevalent.

Research questions:
- SQ2 (overall)

Main outputs:
- Adaptation trajectories
- Adaptation gains over static baseline
- Social norm evolution
- Comparison of local and global norm calculations
"""

from src.model import AdaptationModel
import pandas as pd
from mesa.batchrunner import batch_run

def q1(x):
    return x.quantile(0.25)

def q3(x):
    return x.quantile(0.75)

if __name__ == '__main__':
    parameter_sweep = {'seed': range(12345, 12345+30),
                       'nr_households': [1000],
                       'set_hh_adapted_at_start': [0.25], 
                       'opinion_dynamics_model': ['similarity_biased'],
                       'social_norm_calculation': ['all', 'connections'],
                       'weight_opinion_others': [0.5],
                       'weight_SN_vs_PMT': [0.5, 0.8],
                       'per_HH_adapted_to_SN_prob_midpoint': [0.3, 0.5],
                       'consider_measure_every_x_steps': [5],
                       'minimum_intention_to_consider_measure': [0.0001],
                       'threshold_similarity_bias': [0.4],
                       'flood_depth_in_m': [[99, 3, 1, 1, 1]],
                       'flood_time':  [[15]],
                       'network_structure_file_path': ['data/processed/network_structures/barabasi_albert_1000.graphml'],
                       'flood_remembrance_period': [5],
                        'formation_probability': [0.015],
                        'breaking_probability': [0.015],
                        'sever_threshold': [0.3],
                        'weight_action_vs_opinion': [0.5],
                        'base_family': [1.0],
                        'base_neighbor': [0.7],
                        'base_other': [0.5],
                        'enable_tie_dynamics': [True, False],
                        'enable_weight_dynamics': [False],
                        'collect_agent_data': [0],
                        'enable_micro_logging': [False],
                        'scenario_id': [None]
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
    
    input_params = ['enable_tie_dynamics', 'opinion_dynamics_model', 'social_norm_calculation', 'weight_SN_vs_PMT', 'per_HH_adapted_to_SN_prob_midpoint']
    output_metrics = ['edges', 'net_edge_change', 'fraction_adapted_any', 'avg_intention_SN', 'avg_intention_PMT_DP', 'avg_intention_PMT_WP']

    keep_model_data = ['seed', 'Step', 'RunID'] + input_params + output_metrics
    model_results = results_df[keep_model_data]
    
    model_results.to_csv('results/model_data_SN_test_stylized.csv', index=False)