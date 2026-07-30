#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: thoridwagenblast

Stores the model and agent variables for the datacollection.

"""

def household_datacollector(nr_households):
    """
    Function for the datacollection of the household agent parameters.
    Comment/uncomment those lines / parameters that you do (not) want to collect.
    Data collection happens each step for every household (depending on the number of 
    agents these can be huge datasets, so select what you want to collect with caution).
    
    Parameters
    ----------
    nr_households: number of household agents
    
    Returns
    -------
    agent_datacollector    
    """
    agent_datacollector = {
        # Money
        'savings': lambda x: x.savings,
        'income': lambda x: x.income, # does not change

        # PMT related
        'risk_perception': lambda x: float(x.perceived_risk),
        'worry': lambda x: float(x.worry),
        'perceived_severity': lambda x: float(x.perceived_severity),
        'perceived_probability': lambda x: float(x.perceived_probability),
        'flood_experience': lambda x: float(x.flood_experience),
        'self_efficacy_DP': lambda x: float(x.self_efficacy['dry-proofing']),
        'self_efficacy_WP': lambda x: float(x.self_efficacy['wet-proofing']),
        'perceived_re_DP': lambda x: float(x.perceived_response_efficacy['dry-proofing']),
        'perceived_re_WP': lambda x: float(x.perceived_response_efficacy['wet-proofing']),
        'perceived_cost_DP': lambda x: float(x.perceived_cost['dry-proofing']),
        'perceived_cost_WP': lambda x: float(x.perceived_cost['wet-proofing']),
        'PMT_intention_DP': lambda x: float(x.protection_motivation['dry-proofing']),
        'PMT_intention_WP': lambda x: float(x.protection_motivation['wet-proofing']),
        # Social influence
        'nr_connections': lambda x: float(x.nr_connected_HHagents),
        'SN_intention': lambda x: float(x.prob_from_social_norm),
        # adaptation 
        'overall_intention_DP': lambda x: float(x.probability_to_take_measure['dry-proofing']),
        'overall_intention_WP': lambda x: float(x.probability_to_take_measure['wet-proofing']),
        'DP_taken': lambda x: float(x.measures_taken['dry-proofing']),
        'WP_taken': lambda x: float(x.measures_taken['wet-proofing']),
        # Network metrics
        'initial_degree': lambda x: x.initial_degree,    
        'initial_connectivity_class': lambda x: x.initial_connectivity_class,    
        'current_degree': lambda x: x.current_degree,    
        'is_isolated_now': lambda x: x.is_isolated_now,    
        'ever_connected': lambda x: x.ever_connected,    
        'ever_isolated': lambda x: x.ever_isolated,
        'betweenness': lambda x: getattr(x, 'betweenness', 0),
        'weighted_degree': lambda x: getattr(x, 'weighted_degree', 0),
        # location
        'location': lambda x: x.pos
        }
    
    return agent_datacollector

def model_datacollector():
    """
    Function for the datacollection of the model parameters.
    Comment/uncomment those lines / parameters that you do (not) want to collect.

    Returns
    -------
    model_datacollector
    
    """
    
    model_datacollector = { 
        'seed': lambda m: m.seed,
        'run_id': lambda m: m.run_id,
        # Network
        'edges': lambda m: m.social_network.number_of_edges(),
        'avg_clustering': lambda m: m.avg_clustering_nw,
        'density_nw': lambda m: m.density_nw,
        'degree_centrality': lambda m: m.avg_degree_centrality,
        'betweenness_centrality': lambda m: m.avg_betweenness_lcc,
        'avg_degree': lambda m: m.avg_degree,
        'new_ties_this_step': lambda m: m.successful_ties_formed,
        'ties_removed_this_step': lambda m: m.ties_removed,
        'net_edge_change': lambda m: m.net_edge_change,
        'nr_isolated_agents': lambda m: sum(1 for a in m.agents if m.social_network.degree(a.unique_id) == 0),    
        'fraction_ever_connected': lambda m: sum(a.ever_connected for a in m.agents) / len(m.agents),

         # Adaptation
         'fraction_wet_proofed': lambda m: m.fraction_wet_proofed,
         'fraction_dry_proofed': lambda m: m.fraction_dry_proofed,
         'fraction_adapted_any': lambda m: m.fraction_adapted_any,
         'fraction_adapted_both': lambda m: m.fraction_adapted_both,

         # Adaptation Intentions:
         'avg_intention_SN': lambda m: m.avg_intention_SN,
         'avg_intention_PMT_DP': lambda m: m.avg_intention_PMT_DP,
         'avg_intention_PMT_WP': lambda m: m.avg_intention_PMT_WP,
         'avg_intention_overall_DP': lambda m: m.avg_intention_overall_DP,
         'avg_intention_overall_WP': lambda m: m.avg_intention_overall_WP,

         # Appraisals
         'avg_perceived_severity': lambda m: m.avg_perceived_severity,
         'avg_perceived_probability': lambda m: m.avg_perceived_probability,
         'avg_cost_dp': lambda m: m.avg_perceived_cost_dp,
         'avg_cost_wp': lambda m: m.avg_perceived_cost_wp,
         'avg_re_dp': lambda m: m.avg_response_efficacy_dp,
         'avg_re_wp': lambda m: m.avg_response_efficacy_wp,

         # Micro logging
         'micro_adoption_events': lambda m: getattr(m, 'micro_adoption_events', [])
        }
    
    return model_datacollector
