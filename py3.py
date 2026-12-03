#calculating the shortest path via A* algorithm.
import heapq
import math
from py1 import convert_image_to_grid
from py2 import print_grid_with_path
from DAP_Algorithm import run_pure_dap
#heuristic function.
def heuristic_euclidian(node, goal):
    #calculating the distance by the pythagore theorem
    x1, y1 = node
    x2, y2 = goal
    return ((x1-x2)**2+(y1-y2)**2)**0.5

def grid_to_graph(grid):
    graph = {}
    rows = len(grid)
    cols = len(grid[0])

    # the direction vector

    for r in range(rows):
        directions = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1)  ]

        for r in range(rows):
            for c in range(cols):
                if grid[r][c] == 1:
                    continue

                current_node = (r, c)
                graph[current_node] = {}

                for dr, dc in directions:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        if grid[nr][nc] == 0:
                            if dr != 0 and dc != 0:
                                graph[current_node][(nr, nc)] = math.sqrt(2)
                            else:
                                graph[current_node][(nr, nc)] = 1
    return graph


def a_star(graph, start, goal, heuristic):
    if start not in graph or goal not in graph:
        return None
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}

    # g(n) function, cost from start to node
    g_score = {node: float('inf') for node in graph}
    g_score[start] = 0

    # f(n) = g(n) + h(n)
    f_score = {node: float('inf') for node in graph}
    #unknow f(n) = infinity
    f_score[start] = heuristic(start, goal)

    while open_set:
        # taken the smallest value of f(n) out of the open_set.
        current_f, current = heapq.heappop(open_set)

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]  # invert the list to get the path from start to goal

        # account for the neighbor node
        for neighbor, cost in graph[current].items():
            tentative_g = g_score[current] + cost

            # if found a shorter path
            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal)
                if not any(neighbor == item[1] for item in open_set):
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))

    return None  #return none if the open set is empty yet, it still not reachs the goal


map_matrix = convert_image_to_grid("asao.jpg", grid_rows=100, grid_cols=100)
if __name__ == "__main__":
    grid_map = map_matrix

    start_node = (8,0)
    goal_node = (99,99)


    my_graph = grid_to_graph(grid_map)

    print(f"Finding path form {start_node} to {goal_node}")
    shortest_path = a_star(my_graph, start_node, goal_node, heuristic_euclidian)


    def calculate_path_length(path):
        if len(path) < 2:
            return 0.0
        return sum(heuristic_euclidian(path[i], path[i + 1]) for i in range(len(path) - 1))

    if shortest_path:
        print(f"Minimum distance: {len(shortest_path) - 1}")
        print("Journey:", shortest_path)
        print("A* path length:", round(calculate_path_length(shortest_path)))
        print_grid_with_path(grid_map, shortest_path, start_node, goal_node)
    else:
        print("\nNo possible path.")

