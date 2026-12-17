import matplotlib.pyplot as plt
from polya_urn import simulation

# for i in range(20):
for i in range(1):
    fig, ax = simulation(kills_between_clusterings=[10000])
    # fig, ax = simulation(kills_between_clusterings=[1000, 9000])
    # fig, ax = simulation(kills_between_clusterings=[9000, 1000])
    fig.savefig(f"simulation_{i}.png", dpi=1200)
    plt.close()
