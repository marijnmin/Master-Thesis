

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
                       'set_hh_adapted_at_start': [0.25], 
                       'opinion_dynamics_model': ['similarity_biased'],
                       'social_norm_calculation': ['connections'],
                       'weight_opinion_others': [0.5],
                       'weight_SN_vs_PMT': ['empirical'],
                       'per_HH_adapted_to_SN_prob_midpoint': [0.5],
                       'consider_measure_every_x_steps': [1],
                       'minimum_intention_to_consider_measure': [0.0001],
                       'threshold_similarity_bias': [0.4],
                       'flood_depth_in_m': [[99, 3, 1, 1, 1]],
                       'flood_time':  [[15]],
                       'network_structure_file_path': ['data/processed/network_structures/network_empirical.graphml'],
                       'flood_remembrance_period': [5],
                        'formation_probability': [0.015],
                        'breaking_probability': [0.015],
                        'sever_threshold': [0.3],
                        'weight_action_vs_opinion': [0.5],
                        'base_family': [1.0],
                        'base_neighbor': [0.7],
                        'base_other': [0.5],
                        'enable_tie_dynamics': [True],
                        'enable_weight_dynamics': [True],
                        'enable_micro_logging': [False],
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
    
    input_params = ['formation_probability', 'sever_threshold', 'opinion_dynamics_model', 'social_norm_calculation', 'weight_SN_vs_PMT', 'per_HH_adapted_to_SN_prob_midpoint']
    output_metrics = []

    keep_model_data = ['seed', 'Step', 'run_id'] + input_params + output_metrics
    model_results = results_df[keep_model_data]
    
    model_results.to_csv('results/model_data_test.csv', index=False)

    agent_data = ['savings', 'risk_perception', 'worry', 'perceived_severity', 'perceived_probability', 'flood_experience', 'self_efficacy_DP',
                  'self_efficacy_WP', 'perceived_re_DP', 'perceived_re_WP', 'perceived_cost_DP', 'perceived_cost_WP', 'PMT_intention_DP',
                  'PMT_intention_WP', 'nr_connections', 'SN_intention', 'overall_intention_DP', 'overall_intention_WP', 'DP_taken',
                  'WP_taken', 'initial_degree', 'initial_connectivity_class', 'betweenness', 'weighted_degree']
    keep_agent_data = ['seed', 'Step', 'run_id', 'AgentID'] + input_params + agent_data
    agent_results = results_df[keep_agent_data]
    agent_results.to_csv('results/agent_data_test.csv', index=False)