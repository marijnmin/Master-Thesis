"""
EXP3 - Dynamic weight analysis

Purpose:
Investigate whether changes in tie strength influence
adaptation behavior and network evolution. This experiment
isolates the role of dynamic edge weights and social influence
configurations.

Research questions:
- SQ2.2: Topology sensitivity
- SQ2.3: Impact of dynamic edge weights

Main outputs:
- Adaptation uptake
- PMT intentions
- Social norm intentions
- Weight evolution statistics
"""

from src.model import AdaptationModel
import pandas as pd
from mesa.batchrunner import batch_run

def q1(x):
    return x.quantile(0.25)

def q3(x):
    return x.quantile(0.75)

weight_scenarios = {
    "base": (1.0, 0.7, 0.5),
    "neighbor_focus": (0.6, 1.0, 0.6),
    "other_focus": (0.6, 0.6, 1.0),
    "indifferent": (0.7, 0.7, 0.7),
}

decision_scenarios = {    
    "low_SN": (0.25, 0.25),    
    "balanced": (0.5, 0.5),    
    "high_SN": (0.75, 0.75)
}

base_parameters = {'seed': range(12345, 12345+50),
                    'nr_households': [1000],
                    'set_hh_adapted_at_start': [False, 0.5, 0.75], 
                    'opinion_dynamics_model': ['similarity_biased'],
                    'weight_opinion_others': [0.25, 0.5, 0.75],
                    'consider_measure_every_x_steps': [1],
                    'minimum_intention_to_consider_measure': [0.0001],
                    'threshold_similarity_bias': [0.4],
                    'flood_depth_in_m': [[99, 3, 1, 1, 1]],
                    'flood_time':  [[15]],
                    'network_structure_file_path': ['data/processed/network_structures/network_empirical.graphml'],
                    'flood_remembrance_period': [5],
                    'formation_probability': [0.01],
                    'breaking_probability': [0.009],
                    'sever_threshold': [0.3],
                    'enable_tie_dynamics': [True],
                    'enable_weight_dynamics': [True],
                    'collect_agent_data': [0],
                    'enable_micro_logging': [False]
}
if __name__ == "__main__":
    all_results = []

    for weight_name, (bf, bn, bo) in weight_scenarios.items():
        for decision_name, (wa, ws) in decision_scenarios.items():

            params = base_parameters.copy()

            params.update({
                "base_family": [bf],
                "base_neighbor": [bn],
                "base_other": [bo],
                "weight_action_vs_opinion": [wa],
                "weight_SN_vs_PMT": [ws]
            })

            results = batch_run(
                AdaptationModel,
                number_processes=None,
                parameters=params,
                display_progress=True,
                iterations=1,
                max_steps=50,
                data_collection_period=5
            )

            df = pd.DataFrame(results)

            df["scenario"] = weight_name + "_" + decision_name

            df["weight_scenario"] = weight_name
            df["decision_scenario"] = decision_name

            all_results.append(df)


    results_df = pd.concat(all_results, ignore_index=True)

    results_df['RunID'] = results_df.groupby('scenario')['Step'] \
        .transform(lambda x: (x == 0).cumsum() - 1)

    input_params = ['set_hh_adapted_at_start', 'weight_opinion_others']
    output_metrics = ['net_edge_change', 'avg_degree', 'betweenness_centrality', 'fraction_adapted_any', 'avg_intention_SN', 'avg_intention_PMT_DP', 
                      'avg_intention_PMT_WP', 'avg_perceived_severity', 'avg_perceived_probability', 'avg_cost_dp', 
                      'avg_cost_wp', 'avg_re_dp', 'avg_re_wp']
    
    keep_model_data = ['scenario', 'seed', 'Step', 'RunID'] + input_params + output_metrics
    model_results = results_df[keep_model_data]

    model_results.to_csv('results/model_data_EXP3_tie+weight_empirical.csv', index=False)