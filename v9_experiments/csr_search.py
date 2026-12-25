import heapq
import numpy as np
from numba import njit


@njit(cache=True)
def adjacency(heads, tails, size):
    offsets = np.zeros(size+1, dtype=np.int64)
    for edge in range(len(heads)):
        offsets[heads[edge]+1] += 1
        offsets[tails[edge]+1] += 1
    for index in range(size):
        offsets[index+1] += offsets[index]
    write = offsets.copy()
    neighbors = np.empty(2*len(heads),dtype=np.int64)
    ids = np.empty_like(neighbors)
    for edge in range(len(heads)):
        start, end = heads[edge], tails[edge]
        for first,second in ((start,end),(end,start)):
            position = write[first]
            neighbors[position] = second
            ids[position] = edge
            write[first] += 1
    return offsets,neighbors,ids


@njit(cache=True)
def search_kernel(offsets, neighbors, ids, weights, source, single):
    size = len(offsets)-1
    exact = np.full((4,size), np.inf)
    costs = np.full((4,size), np.inf)
    depths = np.zeros((4,size), dtype=np.int32)
    parents = np.full((4,size), -1, dtype=np.int64)
    edges = np.full((4,size), -1, dtype=np.int64)
    discovery = np.empty((4,size), dtype=np.int64)
    counts = np.ones(4, dtype=np.int64)
    exact[0,source] = 0.0
    costs[:,source] = 0.0
    discovery[:,0] = source
    queue = [(0.0,0,np.int64(source))]
    while queue:
        cost, level, node = heapq.heappop(queue)
        if exact[level,node] < cost:
            continue
        new_level = level + 1
        for position in range(offsets[node],offsets[node+1]):
            neighbor, edge = neighbors[position], ids[position]
            new_cost = cost + weights[edge]
            if single:
                new_cost = np.float64(np.float32(new_cost))
            if new_cost >= exact[new_level,neighbor]:
                continue
            exact[new_level,neighbor] = new_cost
            parents[new_level,neighbor] = node
            edges[new_level,neighbor] = edge
            if new_level < 3:
                heapq.heappush(queue,(new_cost,new_level,neighbor))
            for limit in range(new_level,4):
                if new_cost < costs[limit,neighbor]:
                    if costs[limit,neighbor] == np.inf:
                        discovery[limit,counts[limit]] = neighbor
                        counts[limit] += 1
                    costs[limit,neighbor] = new_cost
                    depths[limit,neighbor] = new_level
    return costs,depths,parents,edges,discovery,counts


class Parents:
    def __init__(self,parents,edges):
        self.parents = parents
        self.edges = edges

    def __getitem__(self,key):
        node,level = key
        return int(self.parents[level,node]),level-1,int(self.edges[level,node])


def all_depths(graph,weights,seed,uniform):
    single = isinstance(0.0 + weights[0], np.float32)
    costs,depths,parents,edges,discovery,counts = search_kernel(*graph,weights,int(seed),single)
    levels = {}
    for limit in ((3,) if uniform else (1,2,3)):
        nodes = discovery[limit,:counts[limit]]
        values = costs[limit,nodes].astype(np.float32) if single else costs[limit,nodes].tolist()
        levels[limit] = dict(zip(nodes.tolist(),zip(values,depths[limit,nodes].tolist())))
        levels[limit][seed] = (0.0,0)
    return levels, Parents(parents,edges)
