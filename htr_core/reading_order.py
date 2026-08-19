"""Graph-Based Reading Order Algorithm."""
from collections import defaultdict, deque
from typing import List


class GraphBasedOrdering:
    """Graph-Based Reading Order Algorithm using Kahn's topological sort."""
    
    def __init__(self, text_direction: str = 'lr') -> None:
        self.text_direction = text_direction
    
    def _get_features(self, line: List[float]) -> dict:
        x_min, y_min, x_max, y_max = line
        return {
            'center': ((x_min + x_max) / 2, (y_min + y_max) / 2),
            'x_min': x_min, 'x_max': x_max,
            'y_min': y_min, 'y_max': y_max,
            'width': x_max - x_min, 'height': y_max - y_min
        }
    
    def _should_precede(self, u_feat: dict, v_feat: dict) -> bool:
        u_center = u_feat['center']
        v_center = v_feat['center']
        v_overlap = min(u_feat['y_max'], v_feat['y_max']) - max(u_feat['y_min'], v_feat['y_min'])
        avg_height = (u_feat['height'] + v_feat['height']) / 2
        
        if v_overlap > 0.5 * avg_height:
            return u_center[0] < v_center[0] if self.text_direction == 'lr' else u_center[0] > v_center[0]
        return u_center[1] < v_center[1]
    
    def order(self, lines: List[List[float]]) -> List[int]:
        if not lines:
            return []
        
        n = len(lines)
        features = [self._get_features(line) for line in lines]
        graph = defaultdict(list)
        in_degree = [0] * n
        
        for i in range(n):
            for j in range(i + 1, n):
                if self._should_precede(features[i], features[j]):
                    graph[i].append(j)
                    in_degree[j] += 1
                else:
                    graph[j].append(i)
                    in_degree[i] += 1
        
        queue = deque([i for i in range(n) if in_degree[i] == 0])
        result = []
        
        while queue:
            node = queue.popleft()
            result.append(node)
            for neighbor in graph[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
        
        if len(result) < n:
            missing = set(range(n)) - set(result)
            result.extend(sorted(missing, key=lambda i: (features[i]['center'][1], features[i]['center'][0])))
        
        return result