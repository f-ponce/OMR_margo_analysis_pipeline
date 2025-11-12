import numpy as np
#############################################################################################################
#functions statistics

def get_one_bootstrapped_mean(data):
    indices = np.random.randint(0, len(data), len(data))
    selection = [data[i] for i in indices]
    return np.mean(selection, axis=0)

def get_95_confidence_intervals_mean(data, iterations=100):
    bootstrapped_data = np.mean(data, axis=0)
    for iteration in range(iterations):
        bootstrapped_data = np.vstack( (bootstrapped_data, get_one_bootstrapped_mean(data)) )
    bootstrapped_data.sort(axis=0)

    index_hi = int(iterations*0.975)
    index_lo = int(iterations*0.025)

    return bootstrapped_data[index_lo, :], bootstrapped_data[index_hi, :]