"""
Genetic Algorithm for Optimizing Deep Learning Ensemble

This module implements a genetic algorithm to optimize the combination
and weights of multiple deep learning models for cancer detection.
"""

import numpy as np
import random
from typing import List, Dict, Tuple, Any


class GeneticAlgorithmEnsemble:
    """
    Genetic Algorithm class for optimizing ensemble of deep learning models.
    
    This class implements a genetic algorithm to find optimal combinations
    and weights for multiple deep learning models in an ensemble approach.
    """
    
    def __init__(self, models: List[Tuple[str, Any]], meta_model: Any, 
                 population_size: int = 10, generations: int = 20, 
                 mutation_rate: float = 0.1):
        """
        Initialize the Genetic Algorithm Ensemble.
        
        Args:
            models: List of tuples containing (model_name, model_object)
            meta_model: Meta-model for ensemble combination
            population_size: Size of the population for genetic algorithm
            generations: Number of generations to evolve
            mutation_rate: Probability of mutation for each individual
        """
        self.models = models
        self.meta_model = meta_model
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.population = self.initialize_population()
        
    def initialize_population(self) -> List[Dict]:
        """
        Create initial population with random combinations of models.
        
        Returns:
            List of individuals, each containing model_indices and model_weights
        """
        population = []
        for _ in range(self.population_size):
            individual = {
                'model_indices': random.sample(range(len(self.models)), len(self.models)),
                'model_weights': np.random.rand(len(self.models))
            }
            # Normalize weights to ensure they sum to 1
            individual['model_weights'] /= np.sum(individual['model_weights'])
            population.append(individual)
        return population
    
    def fitness_function(self, individual: Dict, train_imgs: np.ndarray, 
                        train_labels: np.ndarray, val_imgs: np.ndarray, 
                        val_labels: np.ndarray) -> float:
        """
        Evaluate fitness of an individual based on ensemble performance.
        
        Args:
            individual: Individual containing model_indices and model_weights
            train_imgs: Training images
            train_labels: Training labels
            val_imgs: Validation images
            val_labels: Validation labels
            
        Returns:
            Fitness score (accuracy) of the individual
        """
        # Get the number of classes from the first model
        num_classes = self.models[0][1].output_shape[-1]
        ensemble_predictions = np.zeros((val_imgs.shape[0], num_classes))
        
        # Combine predictions from models according to individual's configuration
        for idx, model_weight in zip(individual['model_indices'], individual['model_weights']):
            model = self.models[idx][1]
            model_predictions = model.predict(val_imgs, verbose=0)
            ensemble_predictions += model_weight * model_predictions
        
        # Normalize ensemble predictions
        ensemble_predictions /= np.sum(individual['model_weights'])
        
        # Calculate accuracy
        predicted_classes = np.argmax(ensemble_predictions, axis=1)
        true_classes = np.argmax(val_labels, axis=1)
        accuracy = np.mean(predicted_classes == true_classes)
        
        return accuracy
    
    def selection(self, fitness_scores: List[float]) -> List[Dict]:
        """
        Select the top 50% of individuals based on their fitness scores.
        
        Args:
            fitness_scores: List of fitness scores for each individual
            
        Returns:
            List of selected individuals
        """
        selected_indices = np.argsort(fitness_scores)[-self.population_size//2:]
        return [self.population[i] for i in selected_indices]
    
    def crossover(self, parent1: Dict, parent2: Dict) -> Dict:
        """
        Combine model indices and weights from two parents.
        
        Args:
            parent1: First parent individual
            parent2: Second parent individual
            
        Returns:
            Child individual created from crossover
        """
        crossover_point = random.randint(1, len(parent1['model_indices']) - 1)
        child = {
            'model_indices': (parent1['model_indices'][:crossover_point] + 
                            parent2['model_indices'][crossover_point:]),
            'model_weights': np.hstack((parent1['model_weights'][:crossover_point], 
                                      parent2['model_weights'][crossover_point:]))
        }
        # Normalize weights to ensure they sum to 1
        child['model_weights'] /= np.sum(child['model_weights'])
        return child
    
    def mutate(self, individual: Dict) -> Dict:
        """
        Randomly change model indices or weights.
        
        Args:
            individual: Individual to mutate
            
        Returns:
            Mutated individual
        """
        # Mutate model indices by swapping two random indices
        if random.random() < self.mutation_rate:
            idx1, idx2 = random.sample(range(len(individual['model_indices'])), 2)
            individual['model_indices'][idx1], individual['model_indices'][idx2] = \
                individual['model_indices'][idx2], individual['model_indices'][idx1]
        
        # Mutate weights by randomizing them
        if random.random() < self.mutation_rate:
            individual['model_weights'] = np.random.rand(len(self.models))
            individual['model_weights'] /= np.sum(individual['model_weights'])
        
        return individual
    
    def run(self, train_imgs: np.ndarray, train_labels: np.ndarray, 
            val_imgs: np.ndarray, val_labels: np.ndarray) -> Dict:
        """
        Run the genetic algorithm optimization.
        
        Args:
            train_imgs: Training images
            train_labels: Training labels
            val_imgs: Validation images
            val_labels: Validation labels
            
        Returns:
            Best individual from the final generation
        """
        print(f"Starting Genetic Algorithm with {self.generations} generations...")
        
        for generation in range(self.generations):
            print(f"Generation {generation+1}/{self.generations}")
            
            # Evaluate fitness for all individuals
            fitness_scores = []
            for ind in self.population:
                fitness = self.fitness_function(ind, train_imgs, train_labels, 
                                              val_imgs, val_labels)
                fitness_scores.append(fitness)
            
            print(f"Best Fitness Score: {max(fitness_scores):.4f}")
            print(f"Average Fitness Score: {np.mean(fitness_scores):.4f}")
            
            # Selection
            selected_population = self.selection(fitness_scores)
            
            # Create next generation
            next_generation = selected_population.copy()
            
            # Generate offspring through crossover and mutation
            while len(next_generation) < self.population_size:
                parent1, parent2 = random.sample(selected_population, 2)
                child = self.crossover(parent1, parent2)
                child = self.mutate(child)
                next_generation.append(child)
            
            self.population = next_generation
        
        # Return the best individual from the final generation
        final_fitness_scores = []
        for ind in self.population:
            fitness = self.fitness_function(ind, train_imgs, train_labels, 
                                          val_imgs, val_labels)
            final_fitness_scores.append(fitness)
        
        best_individual = self.population[np.argmax(final_fitness_scores)]
        print(f"Final Best Fitness Score: {max(final_fitness_scores):.4f}")
        
        return best_individual
    
    def get_best_individual_info(self, best_individual: Dict) -> Dict:
        """
        Get detailed information about the best individual.
        
        Args:
            best_individual: Best individual from genetic algorithm
            
        Returns:
            Dictionary with detailed information about the best individual
        """
        info = {
            'model_combination': [self.models[idx][0] for idx in best_individual['model_indices']],
            'model_weights': best_individual['model_weights'].tolist(),
            'weighted_models': []
        }
        
        for idx, weight in zip(best_individual['model_indices'], best_individual['model_weights']):
            info['weighted_models'].append({
                'model_name': self.models[idx][0],
                'weight': float(weight)
            })
        
        return info
