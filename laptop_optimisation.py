

# =====================================================================
# STANDARD LIBRARY IMPORTS
# =====================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. DATASET LOADING
# ==========================================
try:
    df = pd.read_csv('laptop.csv')
except FileNotFoundError:
    print("Error: 'laptop.csv' not found. Please ensure it's in the correct directory.")
    exit()

# ==========================================
# 2. GA HYPERPARAMETERS CONFIGURATION
# ==========================================
BUDGET = 2000         # Maximum hard budget ceiling (B) (Price must be 2000 and above)
SCALING_FACTOR = 200   # Penalty factor for breaking the budget ceiling
POP_SIZE = 250         # Population size (N)
GENERATIONS = 38      # Number of generations (G)
CROSSOVER_RATE = 0.9   # Probability of crossover (Pc)
MUTATION_RATE = 0.05   # Probability of mutation (Pm)
TOURNAMENT_SIZE = 3    # Selection pressure parameter (k)

DATASET_SIZE = len(df)

# ==========================================
# 3. CORE GA OPERATORS WITH CASCADING TIERS
# ==========================================

def calculate_fitness(chromosome):
    """
    Evaluates individual fitness: F(x) = f_perf(x) - P(x)
    Implements a descending priority tier for under-budget thresholds.
    """
    row = df.iloc[chromosome]
    performance = row['spec_score']
    price = row['price']
    
    # 1. HARD CEILING CRITICAL PENALTY
    if price > BUDGET:
        # Heavily penalize any laptop that crosses the RM5000 line
        return performance - ((price - BUDGET) / SCALING_FACTOR) - 50.0
    
    # 2. UNDER-BUDGET CASCADING TIER PRIORITY
    # We apply a slight distance deduction depending on which tier the laptop occupies.
    # Higher tiers closer to the budget ceiling receive less of a penalty.
    if price >= 4000:
        # Tier 1: Premium Bracket (RM 4000 - RM 5000) -> Preferred highest priority
        tier_penalty = (BUDGET - price) / 100.0
    elif price >= 3000:
        # Tier 2: Mid-High Bracket (RM 3000 - RM 3999) -> Secondary fallback step
        tier_penalty = (BUDGET - price) / 50.0 + 5.0
    else:
        # Tier 3: Budget Bracket (RM 2000 - RM 2999) -> Low fallback step
        tier_penalty = (BUDGET - price) / 25.0 + 15.0
        
    return performance - tier_penalty

def initialize_population():
    return np.random.randint(0, DATASET_SIZE, size=POP_SIZE).tolist()

def tournament_selection(population, fitness_scores):
    selected_indices = np.random.choice(len(population), TOURNAMENT_SIZE, replace=False)
    best_idx = max(selected_indices, key=lambda idx: fitness_scores[idx])
    return population[best_idx]

def crossover(parent1, parent2):
    if np.random.rand() < CROSSOVER_RATE:
        return parent2, parent1
    return parent1, parent2

def mutate(chromosome):
    if np.random.rand() < MUTATION_RATE:
        return np.random.randint(0, DATASET_SIZE)
    return chromosome

# ==========================================
# 4. EVOLUTIONARY SIMULATION LOOP
# ==========================================
def run_genetic_algorithm():
    population = initialize_population()
    
    best_fitness_history = []
    avg_fitness_history = []
    
    best_overall_chrom = None
    best_overall_fitness = float('-inf')
    optimal_generation = 1
    
    print("-" * 65)
    print(f"{'Generation':<12}{'Best Fitness':<16}{'Avg Fitness':<16}{'Best Price (RM)':<15}")
    print("-" * 65)
    
    for gen in range(1, GENERATIONS + 1):
        fitness_scores = [calculate_fitness(ind) for ind in population]
        
        current_best_idx = np.argmax(fitness_scores)
        current_best_fitness = fitness_scores[current_best_idx]
        current_avg_fitness = np.mean(fitness_scores)
        current_best_price = df.iloc[population[current_best_idx]]['price']
        
        best_fitness_history.append(current_best_fitness)
        avg_fitness_history.append(current_avg_fitness)
        
        if current_best_fitness > best_overall_fitness:
            best_overall_fitness = current_best_fitness
            best_overall_chrom = population[current_best_idx]
            optimal_generation = gen
            
        print(f"Gen {gen:<8}{current_best_fitness:<16.2f}{current_avg_fitness:<16.2f}RM {current_best_price:<12}")
        
        # Breed next generation
        next_generation = []
        while len(next_generation) < POP_SIZE:
            p1 = tournament_selection(population, fitness_scores)
            p2 = tournament_selection(population, fitness_scores)
            
            c1, c2 = crossover(p1, p2)
            c1 = mutate(c1)
            c2 = mutate(c2)
            next_generation.extend([c1, c2])
            
        population = next_generation[:POP_SIZE]
        
    print("-" * 65)
    
    # ==========================================
    # 5. FINAL RESULTS SUMMARY DISPLAY
    # ==========================================
    optimal_laptop = df.iloc[best_overall_chrom]
    print("\n" + "="*20 + " OPTIMIZED GA SELECTION " + "="*20)
    print(f"Model Name            : {optimal_laptop['model_name']}")
    print(f"Brand                 : {optimal_laptop['brand']}")
    print(f"Processor             : {optimal_laptop['processor_name']}")
    print(f"RAM Configuration     : {optimal_laptop['ram(GB)']} GB")
    print(f"Storage System        : SSD {optimal_laptop['ssd(GB)']} GB | HDD {optimal_laptop['Hard Disk(GB)']} GB")
    print(f"Spec Score (Perf)     : {optimal_laptop['spec_score']}")
    print(f"Retail Price          : RM {optimal_laptop['price']}")
    print(f"Final GA Fitness      : {best_overall_fitness:.2f}")
    print(f"Optimal Generation At : Generation {optimal_generation}")
    print("=" * 64)
    
    # ==========================================
    # 6. PERFORMANCE CONVERGENCE VISUALIZATION
    # ==========================================
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, GENERATIONS + 1), best_fitness_history, label='Best Fitness Score', color='teal', linewidth=2)
    plt.plot(range(1, GENERATIONS + 1), avg_fitness_history, label='Average Fitness Score', color='orange', linestyle='--')
    plt.axvline(x=optimal_generation, color='red', linestyle=':', alpha=0.7, label=f'Optimal Found (Gen {optimal_generation})')
    
    plt.title('Genetic Algorithm Convergence Profile\n(Cascading Budget Priority Structure)', fontsize=12, fontweight='bold')
    plt.xlabel('Generational Progress Iteration (G)', fontsize=10)
    plt.ylabel('Evaluated Fitness Score (F)', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    run_genetic_algorithm()