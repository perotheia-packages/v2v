from mesh_topo.roads import RoadNetwork
from mesh_topo.simulator import SimConfig
import run_demo as R
for block,K in [(250,8),(220,8),(300,8)]:
    est,gt,adj,m,util=R.reconstruct(RoadNetwork.grid(blocks=2,block=block), SimConfig(n_vehicles=14,duration_s=70,k_neighbors=K,seed=4))
    print(f'grid block={block} K={K}: N={m[\"n\"]} RMSE={m[\"rmse_rigid\"]:.0f} nbr@3={m[\"neighbor_overlap\"]:.2f}')
