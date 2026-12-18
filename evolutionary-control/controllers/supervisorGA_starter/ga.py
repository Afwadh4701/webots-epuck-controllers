"""Genetic operations for bounded e-puck network weights."""
import random

import numpy as np


def population_reproduce(genotypes, elite):
    ranked = sorted(genotypes, key=lambda pair: pair[1], reverse=True)
    population = []
    for index, (weights, _) in enumerate(ranked):
        if index < elite or random.randint(1, 100) > 50:
            population.append(weights.copy())
        else:
            child = crossover(selectParent(genotypes), selectParent(genotypes))
            population.append(mutation(child))
    return population


def getBestGenotype(genotypes):
    return max(genotypes, key=lambda pair: pair[1])


def getAverageGenotype(genotypes):
    return sum(score for _, score in genotypes) / len(genotypes)


def selectParent(genotypes):
    """Five-way tournament sampled from the whole population."""
    return getBestGenotype(random.sample(genotypes, min(5, len(genotypes))))


def crossover(parent1, parent2):
    mid = len(parent1[0]) // 2
    return np.concatenate((parent1[0][:mid], parent2[0][mid:]))


def mutation(child):
    """Perturb each selected weight and keep it in the search domain."""
    change = np.random.random(len(child)) < 0.30
    return np.clip(child + change * np.random.uniform(-1, 1, len(child)), -1, 1)
