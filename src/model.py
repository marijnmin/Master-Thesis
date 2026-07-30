"""
FAST-ABM Co-Evolutionary Network Extension

Author: Thorid Wagenblast, adapted by Marijn Min
MSc Thesis – Co-Evolutionary Social Network Dynamics in Household Flood Adaptation

Description
-----------
This module contains the main model class used throughout the thesis.
The model extends the Flood Adaptation via Social Transformation
(FAST-ABM) framework with co-evolutionary social network dynamics.

The implemented extensions include:
- Tie formation
- Tie breaking
- Dynamic edge weights
- Network restructuring based on social influence and similarity

The objective of the model is to investigate how changes in social
network structure influence the diffusion of household flood adaptation
behavior and how household behavior can, in turn, reshape the network.

The model was developed as part of the MSc thesis:
"Co-Evolutionary Social Network Dynamics in Household Flood Adaptation".

Notes
-----
This repository contains the thesis extension and builds upon the
original FAST-ABM framework developed by Wagenblast et al.
See the README and thesis documentation for details.
"""

import collections
import numpy as np
import pandas as pd
import random
from mesa import Model
from mesa.space import MultiGrid
import networkx as nx
from collections import Counter
from src.agent import Households
from src.functions import get_connections_distribution_halfnormal, construct_network, rewire_for_preferential_attachment, find_homophily_indexes, plot_network_snapshot
from mesa.datacollection import DataCollector
from src.datacollection import model_datacollector, household_datacollector
import matplotlib.pyplot as plt

steps = 50

sociodemographics = pd.read_csv('data/processed/Sociodemographics.csv')

class AdaptationModel(Model):
    """
    Class representing the household adaptation model. 
    Models the uptake of flood adaptation measures of households under the 
    influence of social networks and opinion diffusion.
    """
    def __init__(self,
                 seed = None,
                 nr_households = 1000, # number of household agents --> Should be at least 1000 when running experiments
                 set_hh_adapted_at_start = False, # HH adapted at start. if false, uses survey data. Set [0,1] fraction of adapted at start
                 prop_inc_for_damage_adaptation = 0.05, # how much each household saves of their monthly income for the flood adaptation measures
                 
                 # what HH "talk" about and hence get influenced in by their connections
                 exchange_what = 'threat+coping', #'threat' or 'coping'
                 social_norm_calculation = 'connections', # 'district', 'all'
                 per_HH_adapted_to_SN_prob_midpoint = 0.5, #midpoint of the s-curve (logistic function) shwoing the relation between % HH adapted and the SN probability
                 weight_SN_vs_PMT = 'empirical', # weight assigned to social norm probability: value between 0 and 1, 'empirical': taking survey response as basis 
                 opinion_dynamics_model = 'similarity_biased', # 'assimilative'
                 weight_opinion_others = 0.5, # To what extent opinions are exchanged on PMT appraisals
                 threshold_similarity_bias = 0.4, # Higher value means larger difference still falls within thee similarity threshold
                 
                 # Grid related
                 grid_width = 5,
                 grid_height = 5,
                 flood_depth_in_m = [99, 3, 1, 1, 1], # same length as grid_height, first 99 (water)
                 threshold_severe_flood_exp = 2,
                 flood_time = [15],
                 population_density = [[0,50,50,50,50],
                                       [0,50,50,50,50],
                                       [0,50,50,50,50],
                                       [0,50,50,50,50],
                                       [0,50,50,50,50]], # this has to add up to the number of households
                                       
                 
                 # network structure related
                 network_structure_file_path = 'data/processed/network_structures/network_empirical.graphml',
                 fraction_neighbors = 0.15, # Only used to place agents in network
                 fraction_homophily = 0.25, # Only used to place agents in network
                 worry_increase_with_flood = 0.4,
                 min_worry_after_flood = 0.1, #minimum worry after experiencing a flood
                 flood_remembrance_period = 5, # how long the experience of flood leads to more connection in the network
                 
                 #Network dynamics related
                 formation_probability = 0.015, # Probability of ties forming
                 breaking_probability = 0.0175, # Probability of ties breaking, if weights turned off
                 isolated_penalty = 0.1, # Has to be a percentage of the formation_probability, e.g. 0.1 is 10% of original formation probability
                 flood_connectivity_boost = 1.0, # A percentage increase that scales down linearly with the flood remembrance period
                 sever_threshold = 0.3, # Threshold below which ties receive a probability to break if weights are turned on
                 weight_action_vs_opinion = 0.5, # How much the social norm is valued in similarity calculation vs. PMT intention
                 relation_types = ['family_friend', 'neighbor', 'other'],
                 relation_probabilities = [0.55, 0.15, 0.30],
                 base_family = 1.0,
                 base_neighbor = 0.7,
                 base_other = 0.5,
                 enable_tie_dynamics = True,
                 enable_weight_dynamics = True,
                 scenario_id = None, # Can be used when grouping parameters in scenarios, for data collection

                 #Measure taking and damage related
                 consider_measure_every_x_steps = 1, # how often people consider taking a measure
                 minimum_intention_to_consider_measure = 0.0001, # When people are convinced enough to consider measure
                 # flood damage related: from Huizinga, de Moel --> damage factor
                 # in dollar and adjusted for inflation to 2020 value
                 max_damage_per_sqm = 950,
                 CCA_costs = {'dry-proofing': 10300, # see brainstorm document
                              'wet-proofing': 8000},
                 damage_reduction = {'dry-proofing': 0.5, # see brainstorm document
                              'wet-proofing': 0.5},
                 measures_aging = {'dry-proofing': 0, # 0 if no aging, int for number of years they age
                              'wet-proofing': 0},
                collect_agent_data = 0, # if 1, collect agent data, if 0, don't collect agent data 

                # Additional micro-level analysis settings
                enable_micro_logging = False, # Only use in small runs as large agent data and a huge amount of network data is collected
                micro_top_k = 3, # Number of top influencers that are tracked in micro logs for influence attribution
                 ): 

        super().__init__(seed = seed)

        # defining the variables and setting the values
        self.nr_households = nr_households
        self.set_hh_adapted_at_start = set_hh_adapted_at_start
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.flood_depth_in_m = flood_depth_in_m
        self.threshold_severe_flood_exp = threshold_severe_flood_exp
        self.flood_time = flood_time
        self.population_density = population_density
        if sum(sum(inner_list) for inner_list in self.population_density) != self.nr_households:
            raise ValueError('Population distirbution is', self.population_density, 
                             ' and does not match the number of household agents. nr household agents:', 
                             self.nr_households)
        
        self.fraction_neighbors = fraction_neighbors
        self.fraction_homophily = fraction_homophily
        self.worry_increase_with_flood = worry_increase_with_flood
        self.min_worry_after_flood = min_worry_after_flood
        self.flood_remembrance_period = flood_remembrance_period
        self.consider_measure_every_x_steps = consider_measure_every_x_steps
        self.minimum_intention_to_consider_measure = minimum_intention_to_consider_measure
        self.max_damage_per_sqm = max_damage_per_sqm
        self.CCA_costs = CCA_costs
        self.damage_reduction = damage_reduction
        self.measures_aging = measures_aging
        self.prop_inc_for_damage_adaptation = prop_inc_for_damage_adaptation
        self.exchange_what = exchange_what
        self.opinion_dynamics_model = opinion_dynamics_model
        self.weight_opinion_others = weight_opinion_others
        self.threshold_similarity_bias = threshold_similarity_bias
        self.weight_SN_vs_PMT = weight_SN_vs_PMT
        self.social_norm_calculation = social_norm_calculation
        self.per_HH_adapted_to_SN_prob_midpoint = per_HH_adapted_to_SN_prob_midpoint
        self.collect_agent_data = collect_agent_data
        self.cumulative_damage = 0
        self.cumulative_damage_no_adaptation = 0
        self.fraction_wet_proofed = 0
        self.fraction_dry_proofed = 0
        self.fraction_adapted_any = 0
        self.fraction_adapted_both = 0
        self.succesful_ties_formed = 0
        self.ties_removed = 0
        self.net_edge_change = 0
        
        if seed is not None:
            self.seed = seed
        else:
            self.seed = self.random.randrange(100000)
        random.seed(self.seed)

        self.run_id = self.seed

        #Additional parameters for dynamic network restructuring
        self.enable_tie_dynamics = enable_tie_dynamics
        self.enable_weight_dynamics = enable_weight_dynamics
        self.formation_probability = formation_probability
        self.breaking_probability = breaking_probability
        self.isolated_penalty = isolated_penalty
        self.flood_connectivity_boost = flood_connectivity_boost
        self.sever_threshold = sever_threshold
        self.weight_action_vs_opinion = weight_action_vs_opinion
        self.relation_types = relation_types
        self.relation_probabilities = relation_probabilities
        self.relation_base_values = {
            'family_friend': base_family,
            'neighbor': base_neighbor,
            'other': base_other
            }
        self.scenario_id = scenario_id # Use a scenario id in batch runs for different scenario parameter mix setups

        # Logging tools for micro-level analysis
        self.enable_micro_logging = enable_micro_logging   
        self.micro_top_k = micro_top_k 
        self.micro_edge_events = []
        self.agent_history = [] # Used only when micro logging is turned on to collect agent data directly instead of in a seperate agent csv
        self.pmt_influence_credit = collections.Counter()
        self.sn_influence_credit = collections.Counter()

        '''
        Making the space
        '''
        self.make_grid()
        self.add_HHagents_to_grid()

        '''
        making the social network structure
        '''
        # load network structure
        self.social_network = nx.read_graphml(network_structure_file_path)
        if self.social_network.number_of_nodes() != self.nr_households:
            raise ValueError('Error: ', self.nr_households - self.social_network.number_of_nodes(), 
                             'nodes are missing in the network. Please read in a network structure where the number of nodes matches the number of household agents. Nr household agents:', self.nr_households)
        
        self.initial_edge_count = self.social_network.number_of_edges()
        # Create a dictionary with None values for all nodes
        attributes = {node: {'household': None} for node in self.social_network.nodes}
        # Set the attributes
        nx.set_node_attributes(self.social_network, attributes)
        #print('sn:', self.social_network)
        self.place_HHagents_on_network()
        self.update_node_id()
        self.count_within_cell_edges()
        self.add_homophily_to_network()
        self.get_network_descriptives()

        # Assign relationship types to edges
        if self.enable_weight_dynamics:
            for u, v in self.social_network.edges():
                if 'relational_base' not in self.social_network[u][v]:
                    self.assign_relational_attributes(u, v)
            #print('assigning initial relationships')

        # Dictionary to look up agent IDs across mesa versions
        self.agent_registry = {agent.unique_id: agent for agent in self.agents}

        # When weights are turned on, make sure weights are set during initialization 
        if self.enable_weight_dynamics:   
            self.update_empirical_network_weights()
            #print('updating initial weights')
        # Create initial agent categorization 
        self.categorize_agents_by_initial_degree()

        # Data collection
        if self.collect_agent_data == 1:
            # print('collecting model and agent')
            agent_collector = household_datacollector(self.nr_households)
            model_collector = model_datacollector()
            self.datacollector = DataCollector(agent_reporters = agent_collector,
                                           model_reporters = model_collector)
        else:
            # print('collecting model data')
            model_collector = model_datacollector()
            self.datacollector = DataCollector(model_reporters = model_collector)

    def make_grid(self):
        # create a spatial grid
        self.grid = MultiGrid(width = self.grid_width, height = self.grid_height, # dimensions of the grid
                              torus = False # no connecting of the edges
                              )
        # Dictionary to store cell properties
        self.cell_properties = {}

        # Add properties to grid
        for x in range(self.grid.width):
            for y in range(self.grid.height):
                # Define cell type based on its coordinates
                cell_type = "water" if y == 0 else "residential" # have one waterfront at y = 0
                cell_flood_depth = self.flood_depth_in_m[y]
                
                if cell_type == 'residential':
                    cell_population = self.population_density[x][y]
                else:
                    cell_population = 0
                # Store the property in the dictionary
                self.cell_properties[(x, y)] = {'type': cell_type,
                                                'population': cell_population,
                                                'flood_depth': cell_flood_depth}
        #print(self.cell_properties)
        
    def add_HHagents_to_grid(self):
        # Check whether the desnity adds up to the number of households
        population_sum = 0
        # Iterate through the outer dictionary
        for key, inner_dict in  self.cell_properties.items():
            # Add the 'density' value from the inner dictionary to the total
            population_sum += inner_dict['population']
        if population_sum != self.nr_households:
            raise ValueError('Error: ', self.nr_households - population_sum, 
                             'households not considered in density. Density sum: ', population_sum, 
                             'Nr agents:', self.nr_households)
        
        # place households on cells
        # no need to check for residential again because for everything non-residential, the density is 0
        for cell_id, cell_props in self.cell_properties.items():
            (x, y) = cell_id
            cell_pop = cell_props['population']
            # Add 'density' number of households to the cell
            for _ in range(cell_pop):
                household = Households(self)
                self.grid.place_agent(household, (x, y))
                
        # keeping dictionary of which households are in which cell
        self.cell_households = {}
        for (content, (x, y)) in self.grid.coord_iter():
            household = [obj.unique_id for obj in content if isinstance(obj, Households)]
            self.cell_households[(x,y)] = household
        #print(self.cell_households)
        
    def place_HHagents_on_network(self):
        """
        Placing the household agents on the network while making sure that fraction_neighbors 
        amount of connections are within the same grid cell.
        Process:
            1. Get the edges in the network.
            2. select fraction_neighbors edges from it randomly
            3. Place two households on the nodes with the same cell value
            4. Assign households to the rest of the nodes randomly.
        """
        random.seed(self.seed)
        
        self.households_without_node = []
        for agent in self.agents:
            self.households_without_node.append(agent.unique_id)
        # print(len(self.households_without_node))
        
        # Calculate the number of within-cell edges
        num_within_cell_edges = int(self.fraction_neighbors * self.social_network.number_of_edges())
        #print('Edges needded within cell ie neighbors: ', num_within_cell_edges)
        edges = list(self.social_network.edges())
        neighbor_edges = random.sample(edges, num_within_cell_edges)       
        # print(neighbor_edges)
        
        cells_with_min_2_households = {cell: agents for cell, agents in self.cell_households.items() if len(agents) >= 2}
        if not cells_with_min_2_households:
            print('Cannot make niehgbor connection because there are no households that share a cell')
        #print(cells_with_min_2_households)
        
        for edge in neighbor_edges: 
            # print('edge', edge)
            if (self.social_network.nodes[edge[0]].get("household") is None) and (self.social_network.nodes[edge[1]].get("household") is None):
                #print('no households placed on any of these nodes')
                # select two agents randomly that are in households_without_node and share the same location. 
                actual_seed = self.seed if self.seed is not None else self.random.randrange(100000)
                random.seed(actual_seed + int(edge[0]))
                selected_cell = random.choice(list(cells_with_min_2_households.keys()))# select a random cell
                households_in_cell = self.cell_households[selected_cell] # get the households in that cell
                # check which households do not have a node assigned within that cell
                eligible_households = [household for household in households_in_cell if household in self.households_without_node] 
                # if there are more than 2 households, select 2 randomly from the list
                if len(eligible_households) >= 2:
                    selected_households = random.sample(eligible_households,2)
                    # add the households to the nodes
                    self.social_network.nodes[edge[0]]['household'] = selected_households[0]
                    self.social_network.nodes[edge[1]]['household'] = selected_households[1]
                    # remove the household from the available nodes
                    self.households_without_node.remove(selected_households[0])
                    self.households_without_node.remove(selected_households[1])
                    #print(len(self.households_without_node))
                else:
                    print('Not enough households left in this cell, skip')
            
            # One of the households is already assigned to a node
            if (self.social_network.nodes[edge[0]].get("household") is None) and (self.social_network.nodes[edge[1]].get("household") is not None):
                # print('household 2 set, need to place housheold 1 from that edge')
                set_household = self.social_network.nodes[edge[1]].get("household")
                #print('id of household that has node;', set_household)
                # get the position
                for (x,y), agent_list in self.cell_households.items():
                    if set_household in agent_list:
                        cell = (x,y)
                #print('set household position', cell)
                households_in_cell = self.cell_households[cell]
                # check which households do not have a ndoe assigned within that cell
                eligible_households = [household for household in households_in_cell if household in self.households_without_node] 
                if len(eligible_households) >= 1:
                    selected_household = random.sample(eligible_households,1)[0]
                    self.social_network.nodes[edge[0]]['household'] = selected_household
                    self.households_without_node.remove(selected_household)
                    # print(len(self.households_without_node))
                else:
                    print('No households left available, skip')
            
            if (self.social_network.nodes[edge[0]].get("household") is not None) and (self.social_network.nodes[edge[1]].get("household") is  None):
                #print('shousehold 1 set, need to place housheold 2 from that edge')
                set_household = self.social_network.nodes[edge[0]].get("household")
                # print('id of household that has node;', set_household)
                # get the position
                for (x,y), agent_list in self.cell_households.items():
                    if set_household in agent_list:
                        cell = (x,y)
                # print('set household position', cell)
                households_in_cell = self.cell_households[cell]
                # check which households do not have a ndoe assigned within that cell
                eligible_households = [household for household in households_in_cell if household in self.households_without_node] 
                if len(eligible_households) >= 1:
                    selected_household = random.sample(eligible_households,1)[0]
                    self.social_network.nodes[edge[1]]['household'] = selected_household
                    self.households_without_node.remove(selected_household)
                    # print(len(self.households_without_node))
                else:
                    print('No households left available, skip')
            else:
                continue
        # assign rest of households households_without_node to rest of nodes
        for node in self.social_network.nodes:
            if self.social_network.nodes[node].get("household") is None: 
                # assign household to node
                selected_household = random.choice(self.households_without_node)
                self.social_network.nodes[node]['household'] = selected_household
                self.households_without_node.remove(selected_household)
                # print(len(self.households_without_node))
    
    def update_node_id(self):
        """ 
        Update node id of the network so it's the same as the household id
        Create a mapping of the current node IDs to the 'household' values
        
        Returns
        -------
        self.social_network: Social network with relabelled values
        """
        node_relabel_map = {}
        for node in list(self.social_network.nodes()):
            household_value = self.social_network.nodes[node].get('household')
            if household_value is not None:
                # Remove the node with the old ID and add it with the new ID (household value)
                node_relabel_map[node] = household_value      
        self.social_network = nx.relabel_nodes(self.social_network, node_relabel_map)
        self.edges = list(self.social_network.edges())

        #print(self.social_network)
    
    def add_homophily_to_network(self):
        """

        Returns
        -------
        self.social_network: Social network with assigned income, age, and education level

        """
        random.seed(self.seed)
        
        self.households_without_sociodemographics = []
        for agent in self.agents:
            self.households_without_sociodemographics.append(agent.unique_id)
        
        # Calculate the number of homophily edges 
        num_homophily_edges = int(self.fraction_homophily * self.social_network.number_of_edges())
        #print('Edges needded with homophily: ', num_homophily_edges)
    
        homophily_edges = random.sample(self.edges, num_homophily_edges)       
        # print(homophily_edges)
        # check how many unique values ie how many hh ids are in there
        flattened_list = [item for tuple in homophily_edges for item in tuple]
        unique_values = set(flattened_list)
        # print('unique values in homophily edges', num_unique_values)
        
        # potential pairs that are homophilic in terms of age, income, education from the sociodemographics data
        potential_pairs = find_homophily_indexes(sociodemographics)
        

        for edge in homophily_edges: 
            #print(edge)
            random.seed(self.seed + int(edge[0]))
            if (edge[0] in self.households_without_sociodemographics) and (edge[1] in self.households_without_sociodemographics):
                #print('both nodes not assigned')
                selected_pair = random.choice(potential_pairs)
                #print(selected_pair)
                #print(sociodemographics.loc[list(selected_pair)])
                for agent in self.agents:
                    if agent.unique_id == edge[0]:
                        agent.income_category = sociodemographics.loc[selected_pair[0], 'income_category']
                        agent.income = sociodemographics.loc[selected_pair[0], 'annual_income']
                        agent.age = sociodemographics.loc[selected_pair[0], 'age']
                        agent.savings = sociodemographics.loc[selected_pair[0], 'savings']
                        agent.level_of_education = sociodemographics.loc[selected_pair[0], 'Level_Education']
                        agent.house_size = sociodemographics.loc[selected_pair[1], 'house_size'] 
                        agent.sociodemographics_index = selected_pair[0]
                        # print(agent.income, agent.age, agent.savings)
                    if agent.unique_id == edge[1]:
                        agent.income_category = sociodemographics.loc[selected_pair[1], 'income_category']
                        agent.income = sociodemographics.loc[selected_pair[1], 'annual_income']
                        agent.age = sociodemographics.loc[selected_pair[1], 'age']
                        agent.savings = sociodemographics.loc[selected_pair[1], 'savings']
                        agent.level_of_education = sociodemographics.loc[selected_pair[1], 'Level_Education']
                        agent.house_size = sociodemographics.loc[selected_pair[1], 'house_size'] 
                        agent.sociodemographics_index = selected_pair[0]
                # remove both households from the households without sociodemopgraphics list
                self.households_without_sociodemographics.remove(edge[0])
                self.households_without_sociodemographics.remove(edge[1])
            if (edge[0] in self.households_without_sociodemographics) and (edge[1] not in self.households_without_sociodemographics):
                #print('Edge[0] assigned, edge[1] not')
                # find index from sociodemogrpahic data for the HH agent that already has sociodemographic data
                for agent in self.agents:
                    if agent.unique_id == edge[1]:
                        given_index = agent.sociodemographics_index
                        #print(given_index)
                # Find all pairs where the given index is present
                matching_pairs = [pair for pair in potential_pairs if given_index in pair]
                #print(matching_pairs)
                # select random pair from the matching pairs and get the other index from it
                random_matching_pair = random.choice(matching_pairs)
                other_index = random_matching_pair[0] if random_matching_pair[1] == given_index else random_matching_pair[1]
                #print(random_matching_pair, other_index)
                # assign the sociodemographics for the other HH agent
                for agent in self.agents:
                    if agent.unique_id == edge[0]:
                        agent.income_category = sociodemographics.loc[other_index, 'income_category']
                        agent.income = sociodemographics.loc[other_index, 'annual_income']
                        agent.age = sociodemographics.loc[other_index, 'age']
                        agent.savings = sociodemographics.loc[other_index, 'savings']
                        agent.level_of_education = sociodemographics.loc[other_index, 'Level_Education']
                        agent.house_size = sociodemographics.loc[selected_pair[1], 'house_size'] 
                        agent.sociodemographics_index = other_index
                        #print(agent.income, agent.age, agent.savings)
                # remove household1 from the households without sociodemopgraphics list
                self.households_without_sociodemographics.remove(edge[0])
            if (edge[0] not in self.households_without_sociodemographics) and (edge[1] in self.households_without_sociodemographics):
                #print('Edge[1] assigned, edge[0] not')
                # find index from sociodemographic data for the HH agent that already has sociodemographic data
                for agent in self.agents:
                    if agent.unique_id == edge[0]:
                        given_index = agent.sociodemographics_index
                        #print(given_index)
                # Find all pairs where the given index is present
                matching_pairs = [pair for pair in potential_pairs if given_index in pair]
                #print(matching_pairs)
                # select random pair from the matching pairs and get the other index from it
                random_matching_pair = random.choice(matching_pairs)
                other_index = random_matching_pair[0] if random_matching_pair[1] == given_index else random_matching_pair[1]
                #print(random_matching_pair, other_index)
                # assign the sociodemographics for the other HH agent
                for agent in self.agents:
                    if agent.unique_id == edge[1]:
                        agent.income_category = sociodemographics.loc[other_index, 'income_category']
                        agent.income = sociodemographics.loc[other_index, 'annual_income']
                        agent.age = sociodemographics.loc[other_index, 'age']
                        agent.savings = sociodemographics.loc[other_index, 'savings']
                        agent.level_of_education = sociodemographics.loc[other_index, 'Level_Education']
                        agent.house_size = sociodemographics.loc[selected_pair[1], 'house_size'] 
                        agent.sociodemographics_index = other_index
                        #print(agent.income, agent.age, agent.savings)
                # remove household2 from the households without sociodemopgraphics list
                self.households_without_sociodemographics.remove(edge[1])
            if (edge[0] not in self.households_without_sociodemographics) and (edge[1] not in self.households_without_sociodemographics):
                continue
                #print('both nodes assigned')
        #print('len hh without sociodemographics', len(self.households_without_sociodemographics))
        
        # loop through the HH agents without sociodemographics
        agent_without_homophily = 0
        for agent in self.agents:
            for HH_without_sociodemographics in self.households_without_sociodemographics:
                if HH_without_sociodemographics == agent.unique_id:
                    agent_without_homophily += 1
                    # pick random line from the sociodemographics data
                    random.seed(self.seed + int(agent.unique_id))
                    index = random.randrange(len(sociodemographics))
                    agent.income_category = sociodemographics.loc[index, 'income_category']
                    agent.income = sociodemographics.loc[index, 'annual_income']
                    agent.age = sociodemographics.loc[index, 'age']
                    agent.savings = sociodemographics.loc[index, 'savings']
                    agent.level_of_education = sociodemographics.loc[index, 'Level_Education']
                    agent.house_size = sociodemographics.loc[selected_pair[1], 'house_size'] 
                    agent.sociodemographics_index = index
                    # remove household from the households without sociodemopgraphics list
                    self.households_without_sociodemographics.remove(agent.unique_id)
        #print('len hh without sociodemographics', len(self.households_without_sociodemographics))
        #print('all edges, homophily edges', self.social_network.number_of_edges(), num_homophily_edges)
        #print(num_homophily_edges/self.social_network.number_of_edges())
                 
    def count_within_cell_edges(self):
        """ 
        Function to count how many edges are within a district ie cell
        """ 
        self.district_edges = []
        for edge in self.edges:
            for (x,y), agent_list in self.cell_households.items():
                if (self.social_network.nodes[edge[0]].get("household") in agent_list) and (self.social_network.nodes[edge[1]].get("household") in agent_list):
                    self.district_edges.append(edge)
                else:
                    continue
        #print('all edges, district_edges edges', len(self.edges), len(self.district_edges))
        self.proportion_district_edges = len(self.district_edges)/len(self.edges)
        #print(self.proportion_district_edges)
          
    def get_network_descriptives(self):
        """
        Function to calculate several network metrics from the current network structure.
        """
        self.avg_degree = round(2 * self.social_network.number_of_edges()/self.social_network.number_of_nodes(), 4)
        
        # Clustering coefficient
        self.avg_clustering_nw = round(nx.average_clustering(self.social_network), 5)
        
        # Connected components
        is_directed = nx.is_directed(self.social_network)
        connected_components = list(nx.connected_components(self.social_network)) if not is_directed else list(nx.strongly_connected_components(self.social_network))

        # Diameter (for each connected component)
        diameters = []
        for component in connected_components:
            subgraph = self.social_network.subgraph(component)
            if nx.is_connected(subgraph):  # Ensure the subgraph is connected
                diameters.append(nx.diameter(subgraph))
        self.diameters_nw_counter = collections.Counter(diameters)
        # sum over counter of diameters of connected components gives nr of connected components

        # Density
        self.density_nw = round(nx.density(self.social_network), 5)
        
        # Centrality measures 
        dc = nx.degree_centrality(self.social_network)
        self.avg_degree_centrality = sum(dc.values()) / len(dc) if len(dc) > 0 else 0

        # Get largest connected component
        largest_cc = max(nx.connected_components(self.social_network), key=len)
        subgraph = self.social_network.subgraph(largest_cc)

        if len(subgraph) > 1:
            bc = nx.betweenness_centrality(subgraph, normalized=True)
            self.avg_betweenness_lcc = round(sum(bc.values()) / len(bc), 6)
        else:
            self.avg_betweenness_lcc = 0

    def assign_relational_attributes(self, u, v):
        """
        Function to set the type of relationship that is assigned to a connection.
        """

        for u, v in self.social_network.edges():
            # Assign the type based on probabilities
            rtype = self.random.choices(self.relation_types, weights=self.relation_probabilities)[0]
            base_val = self.relation_base_values[rtype]
            if isinstance(base_val, (list, tuple)):
                base_val = base_val[0]
            base_val = float(base_val)
            
            # Initialize the static and dynamic attributes
            self.social_network[u][v]['relation_type'] = rtype
            self.social_network[u][v]['relational_base'] = base_val
            self.social_network[u][v]['weight'] = base_val

    def calculate_similarity(self, agent_u, agent_v):
        """
        Calculate the similarity between two agent's PMT and adaptation status.
        Returns a similarity score (fraction).
        """
        # Calculate appraisal similarity based on the protection motivation of agents.
        if agent_u.has_computed_pmt and agent_v.has_computed_pmt:
            diff_wet = abs(agent_u.protection_motivation['wet-proofing']
                        - agent_v.protection_motivation['wet-proofing'])
            diff_dry = abs(agent_u.protection_motivation['dry-proofing']
                        - agent_v.protection_motivation['dry-proofing'])
            # print('difference in wet and dry proofing motivations:', diff_wet, diff_dry)
            opinion_similarity = 1 - (diff_wet + diff_dry) / 2
            # print('opinion similarity is:', opinion_similarity)
        else:
            print('No pmt intention set, cannot calculate appraisal similarity')
            opinion_similarity = 0.5

        # Calculate action similarity (jaccard), where actions are seen as a set of items to reflect differences in adaptation decisions
        Action_u = {m for m, taken in agent_u.measures_taken.items() if taken}
        Action_v = {m for m, taken in agent_v.measures_taken.items() if taken}

        if not Action_u and not Action_v:
            action_similarity = 0.5         # If both have not adapted yet, they get a neutral similarity
        else:
            action_similarity = len(Action_u & Action_v) / len(Action_u | Action_v)
        # print('action_similarity is:', action_similarity)

        # Calculate overall similarity score
        similarity = ((1 - self.weight_action_vs_opinion) * opinion_similarity) + (self.weight_action_vs_opinion * action_similarity)
        # print('similarity score is:', similarity)

        return similarity

    def update_empirical_network_weights(self):
        """
        Function to update the weights of edges in the network. Also logs weight changes when micro logging turned on.
        """
        
        # Loop through all the edges in the network
        for u, v, data in self.social_network.edges(data=True):

            try:
                u_lookup = int(u)
                v_lookup = int(v)
            except:
                u_lookup, v_lookup = u, v

            agent_u = self.agent_registry.get(u_lookup)
            agent_v = self.agent_registry.get(v_lookup)

            # Calculate similarity
            similarity_score = self.calculate_similarity(agent_u, agent_v)

            # Base relationship weight
            base = data['relational_base']

            # Ensure the relational base is of type float
            if isinstance(base, (list, tuple)):
                base = base[0]
            base = float(base)

            # Weight is calculated by multiplying relational base with similarity score
            new_weight = base * similarity_score
            new_weight = max(0, min(1, new_weight))

            # Store old weight for logging
            old_weight = data.get("weight", None)

            # Ensure weight is numeric and not a string
            if isinstance(old_weight, (list, tuple)):
                old_weight = old_weight[0]

            if old_weight is not None:
                old_weight = float(old_weight)

            # update the weight in the network
            self.social_network[u][v]['weight'] = new_weight

            # Log the weight update if it is significant
            if self.enable_micro_logging and old_weight is not None:

                if abs(new_weight - old_weight) > 0.05:   # threshold value

                    if new_weight > old_weight:
                        event_type = "weight_increase"
                    else:
                        event_type = "weight_decrease"

                    self.log_edge_change(
                        source=u,
                        target=v,
                        step=self.steps,
                        event_type=event_type,
                        old_weight=old_weight,
                        new_weight=new_weight
                    )

    def calculate_time_since_last_flood(self):
        """
        Returns number of steps since the most recent flood.
        If no flood has yet occurred, returns None.
        """
        past_floods = [t for t in self.flood_time if t <= self.steps]
        
        if not past_floods:
            return None
        
        return self.steps - max(past_floods)
    
    def normalize_flood_remembrance(self):
        """
        Returns a normalized flood remembrance in [0, 1].
        1.0 immediately after a flood, linearly decays to 0
        after flood_remembrance_period.
        """
        tsf = self.calculate_time_since_last_flood()
        
        if tsf is None:
            return 0.0
        
        if tsf >= self.flood_remembrance_period:
            return 0.0
        
        return 1.0 - tsf / self.flood_remembrance_period

    def add_network_ties(self):
        """
        Probabilistic tie formation function.
        Uses homophily on a set of randomly selected candidates.
        """
        
        flood_remembrance = self.normalize_flood_remembrance() 

        for agent in self.agents:

            p = self.formation_probability

            # Penalty for isolated nodes that have not recently experienced a flood
            if self.social_network.degree(agent.unique_id) == 0 and flood_remembrance == 0:
                p *= self.isolated_penalty

            # Connectivity boost scaled with the flood remembrance
            p *= (1 + self.flood_connectivity_boost * flood_remembrance)

            # Only form a tie if probabilistically determined
            if self.random.random() < p:

                candidates = self.random.sample(list(self.agents), k=10)

                uid = agent.unique_id
                best_target = None
                best_score = -1

                # Find best match
                for target in candidates:
                    tid = target.unique_id

                    if uid == tid:
                        continue
                    if self.social_network.has_edge(uid, tid):
                        continue

                    # Homophily score
                    score = 0
                    if agent.income_category == target.income_category:
                        score += 1
                    if agent.level_of_education == target.level_of_education:
                        score += 1

                    age_diff = abs(agent.age - target.age)
                    if age_diff <= 10:
                        score += 1

                    if score > best_score:
                        best_score = score
                        best_target = target

                # Form tie after loop
                if best_target is not None:

                    tid = best_target.unique_id
                    self.social_network.add_edge(uid, tid)
                    self.successful_ties_formed += 1

                    # If weights are turned on, immediately set a weight for the new edge
                    if self.enable_weight_dynamics:
                        self.assign_relational_attributes(uid, tid)
                        start_sim = self.calculate_similarity(agent, best_target)
                        base = self.social_network[uid][tid]['relational_base']
                        if isinstance(base, (list, tuple)):
                            base = base[0]
                        base = float(base)
                        self.social_network[uid][tid]['weight'] = max(0, min(1, base + start_sim))
                        #print('weighted tie added')

                    # Log the formation of a new tie
                    if self.enable_micro_logging:
                        self.log_edge_change(
                        source=uid,
                        target=tid,
                        step=self.steps,
                        event_type="tie_added",
                        old_weight=None,
                        new_weight=self.social_network.get_edge_data(uid, tid).get("weight", None))
    
    def remove_network_ties(self):

        if self.enable_weight_dynamics:

            # Store the edges that will be removed in a list
            edges_to_remove = []

            for u, v, data in self.social_network.edges(data=True):
                weight = data['weight']

                if weight < self.sever_threshold:
                    p_sever = (self.sever_threshold - weight) / self.sever_threshold
                else:
                    p_sever = 0

                if self.random.random() < p_sever:
                    edges_to_remove.append((u, v))

            for (u, v) in edges_to_remove:

                edge_data = self.social_network.get_edge_data(u, v)
                old_weight = edge_data.get("weight", None) if edge_data else None

                if self.enable_micro_logging:
                    self.log_edge_change(
                        source=u,
                        target=v,
                        step=self.steps,
                        event_type="tie_removed",
                        old_weight=old_weight,
                        new_weight=None
                    )

            self.social_network.remove_edges_from(edges_to_remove)
            self.ties_removed = len(edges_to_remove)

        # Use probabilistic edge removal if weights are turned off
        else:

            edges_to_remove = []

            for u, v in self.social_network.edges():
                if self.random.random() < self.breaking_probability:
                    edges_to_remove.append((u, v))

            for (u, v) in edges_to_remove:
                if self.enable_micro_logging:
                    self.log_edge_change(
                        source=u,
                        target=v,
                        step=self.steps,
                        event_type="tie_removed",
                        old_weight=None,
                        new_weight=None
                    )

            self.social_network.remove_edges_from(edges_to_remove)
            self.ties_removed = len(edges_to_remove)

    def categorize_agents_by_initial_degree(self):
        """
        Make sure agents are categorized based on their initial connectivity.
        Can be collected through the agent data collector.
        """
        for agent in self.agents:
            degree = self.social_network.degree(agent.unique_id)
            agent.initial_degree = degree

            if degree == 0:
                agent.initial_connectivity_class = "isolated"
            elif degree <= 2:
                agent.initial_connectivity_class = "low"
            elif degree <= 5:
                agent.initial_connectivity_class = "medium"
            else:
                agent.initial_connectivity_class = "high"

    def log_edge_change(self, source, target, step, event_type, old_weight=None, new_weight=None):
        """
        Log a dyadic network evolution event for trigger tracing.
        event_type examples: tie_added, tie_removed, weight_increase, weight_decrease
        """
        if not self.enable_micro_logging:
            return

        self.micro_edge_events.append({
            "run_id": getattr(self, "run_id", None),
            "seed": getattr(self, "seed", None),
            "step": step,
            "source": source,
            "target": target,
            "event_type": event_type,
            "old_weight": old_weight,
            "new_weight": new_weight,
        })

    def export_micro_logs(self, prefix="results/exp4"):
        """
        Export micro-level network changes log.
        Combining this with agent attribute data on appraisals and their local network allows for 
        tracing triggers for adoption and changes in intentions.
        Data can be combined on a run_id and agentID
        """

        # edge/tie events
        pd.DataFrame(self.micro_edge_events).to_csv(f"{prefix}_edge_events.csv", index=False)

    def compute_centrality(self):
        """
        Seperate function to compute agent level centrality.
        Only used when micro logging is turned on
        """
        
        G = self.social_network

        # Betweenness on LCC
        components = list(nx.connected_components(G))
        if len(components) == 0:
            return

        lcc = max(components, key=len)
        sub = G.subgraph(lcc)

        btw_lcc = nx.betweenness_centrality(sub, normalized=True)

        btw_full = {n: 0.0 for n in G.nodes()}
        btw_full.update(btw_lcc)

        # Weighted degree
        if self.enable_weight_dynamics:
            wdeg = dict(G.degree(weight="weight"))

            # ensure float to avoid data processing errors
            for node in wdeg:
                wdeg[node] = float(wdeg[node])

        else:
            wdeg = dict(G.degree())

            for node in wdeg:
                wdeg[node] = float(wdeg[node])

        # Assing to agents
        for agent in self.agents:
            uid = agent.unique_id

            # betweenness
            agent.betweenness = float(btw_full.get(uid, 0.0))

            # weighted degree
            agent.weighted_degree = float(wdeg.get(uid, 0.0))

    def compute_avg_appraisals(self):

        n = len(self._agents)

        if n == 0:
            return
        
        avg_severity = sum(a.perceived_severity for a in self._agents) / n
        avg_probability = sum(a.perceived_probability for a in self._agents) / n
        avg_cost_dp = sum(a.perceived_cost['dry-proofing'] for a in self._agents) / n
        avg_cost_wp = sum(a.perceived_cost['wet-proofing'] for a in self._agents) / n
        avg_re_dp = sum(a.perceived_response_efficacy['dry-proofing'] for a in self._agents) / n
        avg_re_wp = sum(a.perceived_response_efficacy['wet-proofing'] for a in self._agents) / n

        self.avg_perceived_severity = round(avg_severity, 4)
        self.avg_perceived_probability = round(avg_probability, 4)
        self.avg_perceived_cost_dp = round(avg_cost_dp, 4)
        self.avg_perceived_cost_wp = round(avg_cost_wp, 4)
        self.avg_response_efficacy_dp = round(avg_re_dp, 4)
        self.avg_response_efficacy_wp = round(avg_re_wp, 4)

    def update_model_variables(self):
        
        self.get_network_descriptives()

        cumulative_damage = 0
        cumulative_damage_no_adaptation = 0
        HH_adapted_wp = 0
        HH_adapted_dp = 0
        HH_adapted_any = 0
        HH_adapted_both = 0
        
        sum_intention_SN = 0
        sum_intention_PMT_DP = 0
        sum_intention_PMT_WP = 0
        sum_intention_overall_DP = 0
        sum_intention_overall_WP = 0
        
        # PMT appraisals
        sum_severity = 0
        sum_probability = 0
        sum_cost_dp = 0
        sum_cost_wp = 0
        sum_re_dp = 0
        sum_re_wp = 0
        
        HH_severe_flood_exp = 0
        HH_severe_adapted_any = 0

        for agent in self.agents:
            # damage
            cumulative_damage += round(agent.flood_damage, 0)
            cumulative_damage_no_adaptation += round(agent.flood_damage_no_measures, 0)
            
            # adaptation intention
            sum_intention_SN += agent.prob_from_social_norm
            sum_intention_PMT_DP += agent.protection_motivation['dry-proofing']
            sum_intention_PMT_WP += agent.protection_motivation['wet-proofing']
            sum_intention_overall_DP += agent.probability_to_take_measure['dry-proofing']
            sum_intention_overall_WP += agent.probability_to_take_measure['wet-proofing']

            # Appraisals
            sum_severity += agent.perceived_severity
            sum_probability += agent.perceived_probability
            sum_cost_dp += agent.perceived_cost['dry-proofing']
            sum_cost_wp += agent.perceived_cost['wet-proofing']
            sum_re_dp += agent.perceived_response_efficacy['dry-proofing']
            sum_re_wp += agent.perceived_response_efficacy['wet-proofing']

            # adaptation
            if (agent.measures_taken['dry-proofing'] == 1) and (agent.measures_taken['wet-proofing'] == 1):
                HH_adapted_dp += 1
                HH_adapted_wp += 1
                HH_adapted_any += 1
                HH_adapted_both += 1
            if (agent.measures_taken['dry-proofing'] == 1) and (agent.measures_taken['wet-proofing'] == 0):
                HH_adapted_dp += 1
                HH_adapted_any += 1
            if (agent.measures_taken['dry-proofing'] == 0) and (agent.measures_taken['wet-proofing'] == 1):
                HH_adapted_wp += 1
                HH_adapted_any += 1

            if agent.flood_depth > self.threshold_severe_flood_exp:
                HH_severe_flood_exp += 1
                if (agent.measures_taken['dry-proofing'] == 1) or (agent.measures_taken['wet-proofing'] == 1):
                    HH_severe_adapted_any += 1

            
        self.cumulative_damage = cumulative_damage
        self.cumulative_damage_no_adaptation = cumulative_damage_no_adaptation
        self.fraction_wet_proofed = HH_adapted_wp/self.nr_households
        self.fraction_dry_proofed = HH_adapted_dp/self.nr_households
        self.fraction_adapted_any = HH_adapted_any/self.nr_households
        self.fraction_adapted_both = HH_adapted_both/self.nr_households
        
        self.HH_severe_fl_exp = HH_severe_flood_exp
        # moderately affected = self.nr_households - self.HH_severe_fl_exp
        self.HH_severe_fl_adapted_any = HH_severe_adapted_any
        # moderately affected adapted = HH_adapted - HH_severe_adapted 
        # = self.fraction_adapted_any * self.nr_households - HH_severe_adapted

        self.avg_intention_SN = round(sum_intention_SN/self.nr_households, 4)
        self.avg_intention_PMT_DP = round(sum_intention_PMT_DP/self.nr_households, 4)
        self.avg_intention_PMT_WP = round(sum_intention_PMT_WP/self.nr_households, 4)
        self.avg_intention_overall_DP = round(sum_intention_overall_DP/self.nr_households, 4)
        self.avg_intention_overall_WP = round(sum_intention_overall_WP/self.nr_households, 4)

        # Average PMT appraisals
        self.avg_perceived_severity = round(sum_severity / self.nr_households, 4)
        self.avg_perceived_probability = round(sum_probability / self.nr_households, 4)
        self.avg_perceived_cost_dp = round(sum_cost_dp / self.nr_households, 4)
        self.avg_perceived_cost_wp = round(sum_cost_wp / self.nr_households, 4)
        self.avg_response_efficacy_dp = round(sum_re_dp / self.nr_households, 4)
        self.avg_response_efficacy_wp = round(sum_re_wp / self.nr_households, 4)

        self.edges = list(self.social_network.edges())

        # district-level adaptatation
        agents_in_11 = self.grid.get_cell_list_contents((1, 1))
        self.HH_adapted_any_11 = 0
        self.HH_adapted_dp_11 = 0
        self.HH_adapted_wp_11 = 0
        self.HH_adapted_both_11 = 0
        for agent in agents_in_11:
            if (agent.measures_taken['dry-proofing'] == 1) and (agent.measures_taken['wet-proofing'] == 1):
                self.HH_adapted_dp_11 += 1
                self.HH_adapted_wp_11 += 1
                self.HH_adapted_any_11 += 1
                self.HH_adapted_both_11 += 1
            if (agent.measures_taken['dry-proofing'] == 1) and (agent.measures_taken['wet-proofing'] == 0):
                self.HH_adapted_dp_11 += 1
                self.HH_adapted_any_11 += 1
            if (agent.measures_taken['dry-proofing'] == 0) and (agent.measures_taken['wet-proofing'] == 1):
                self.HH_adapted_wp_11 += 1
                self.HH_adapted_any_11 += 1

        agents_in_12 = self.grid.get_cell_list_contents((1, 2))
        self.HH_adapted_any_12 = 0
        self.HH_adapted_dp_12 = 0
        self.HH_adapted_wp_12 = 0
        self.HH_adapted_both_12 = 0
        for agent in agents_in_12:
            if (agent.measures_taken['dry-proofing'] == 1) and (agent.measures_taken['wet-proofing'] == 1):
                self.HH_adapted_dp_12 += 1
                self.HH_adapted_wp_12 += 1
                self.HH_adapted_any_12 += 1
                self.HH_adapted_both_12 += 1
            if (agent.measures_taken['dry-proofing'] == 1) and (agent.measures_taken['wet-proofing'] == 0):
                self.HH_adapted_dp_12 += 1
                self.HH_adapted_any_12 += 1
            if (agent.measures_taken['dry-proofing'] == 0) and (agent.measures_taken['wet-proofing'] == 1):
                self.HH_adapted_wp_12 += 1
                self.HH_adapted_any_12 += 1

        agents_in_21 = self.grid.get_cell_list_contents((2, 1))
        self.HH_adapted_any_21 = 0
        self.HH_adapted_dp_21 = 0
        self.HH_adapted_wp_21 = 0
        self.HH_adapted_both_21 = 0
        for agent in agents_in_21:
            if (agent.measures_taken['dry-proofing'] == 1) and (agent.measures_taken['wet-proofing'] == 1):
                self.HH_adapted_dp_21 += 1
                self.HH_adapted_wp_21 += 1
                self.HH_adapted_any_21 += 1
                self.HH_adapted_both_21 += 1
            if (agent.measures_taken['dry-proofing'] == 1) and (agent.measures_taken['wet-proofing'] == 0):
                self.HH_adapted_dp_21 += 1
                self.HH_adapted_any_21 += 1
            if (agent.measures_taken['dry-proofing'] == 0) and (agent.measures_taken['wet-proofing'] == 1):
                self.HH_adapted_wp_21 += 1
                self.HH_adapted_any_21 += 1

    def step(self):
        #print('step:', self.steps)
        #print('adapted', self.fraction_adapted_any)

        #Checking tie formation for sensemaking
        self.successful_ties_formed = 0
        self.ties_removed = 0

        self.flood_shock = False
        if self.steps in self.flood_time:
            
            #print('Flood happening')
            self.flood_shock = True

        #Phase 1: individual action
        self.agents.shuffle_do("step") # shuffle_do: random activation, do: base scheduler

        #Phase 2: Tie formation
        if self.enable_tie_dynamics:
            self.add_network_ties()

        #Phase 3: Update weights of all old and newly formed ties
        if self.enable_weight_dynamics:
            self.update_empirical_network_weights()

        #Phase 4: Remove unviable ties from the network
        if self.enable_tie_dynamics:
            self.remove_network_ties()
        
        self.update_model_variables()
        
        if self.enable_micro_logging:
            self.compute_centrality()

        if not self.enable_micro_logging:
            print(self.social_network)
        #self.count_within_cell_edges()
        
        current_edges = self.social_network.number_of_edges()
        self.net_edge_change = current_edges - self.initial_edge_count
        
        self.datacollector.collect(self)

        # If micro logging is enabled, collect agent data directly and do not use built-in data collector (it will crash)
        if self.enable_micro_logging:
            for agent in self.agents:

                self.agent_history.append({
                    "step": self.steps,
                    "agent_id": agent.unique_id,
                    "seed": self.seed,
                    "run_id": self.seed,

                    "savings": agent.savings,
                    "risk_perception": agent.perceived_risk,
                    "worry": agent.worry,

                    "perceived_severity": agent.perceived_severity,
                    "perceived_probability": agent.perceived_probability,
                    "flood_experience": agent.flood_experience,

                    "self_efficacy_DP": agent.self_efficacy["dry-proofing"],
                    "self_efficacy_WP": agent.self_efficacy["wet-proofing"],

                    "perceived_re_DP": agent.perceived_response_efficacy["dry-proofing"],
                    "perceived_re_WP": agent.perceived_response_efficacy["wet-proofing"],

                    "perceived_cost_DP": agent.perceived_cost["dry-proofing"],
                    "perceived_cost_WP": agent.perceived_cost["wet-proofing"],

                    "PMT_intention_DP": agent.protection_motivation["dry-proofing"],
                    "PMT_intention_WP": agent.protection_motivation["wet-proofing"],

                    "nr_connections": agent.nr_connected_HHagents,
                    "SN_intention": agent.prob_from_social_norm,

                    "overall_intention_DP": agent.probability_to_take_measure["dry-proofing"],
                    "overall_intention_WP": agent.probability_to_take_measure["wet-proofing"],

                    "DP_taken": agent.measures_taken["dry-proofing"],
                    "WP_taken": agent.measures_taken["wet-proofing"],

                    "initial_degree": agent.initial_degree,
                    "betweenness": agent.betweenness,
                    "weighted_degree": agent.weighted_degree
                })
                      
    def run_model(self, step_count = steps):
        
        for i in range(step_count):
            #self.datacollector.collect(self)
            self.step()
                
            # print('step', i, 'done')
        
        # Export the microlog
        if self.enable_micro_logging:        
            self.export_micro_logs(prefix=f"results/run_{self.seed}")
        
    