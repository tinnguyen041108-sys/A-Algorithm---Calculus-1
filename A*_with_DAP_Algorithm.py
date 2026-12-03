import numpy as np
import time
import cv2
import math
import heapq


# ==============================================================================
# 1. CONVERTING MAP AND CREATING GRAPH
# ==============================================================================

def convert_image_to_grid(image_path, grid_rows=100, grid_cols=100, threshold_ratio=0.3):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Warning: Image not found '{image_path}'. Creating map...")
        grid = np.zeros((grid_rows, grid_cols), dtype=int)
        grid[10:40, 20] = 1
        grid[40, 20:50] = 1
        return grid

    _, binary_img = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY_INV)

    h, w = binary_img.shape
    cell_h = h / grid_rows
    cell_w = w / grid_cols

    grid_map = []
    for r in range(grid_rows):
        row_data = []
        for c in range(grid_cols):
            y_start = int(r * cell_h)
            y_end = int((r + 1) * cell_h)
            x_start = int(c * cell_w)
            x_end = int((c + 1) * cell_w)

            cell = binary_img[y_start:y_end, x_start:x_end]
            obstacle_pixels = cv2.countNonZero(cell)
            total_pixels = cell.size if cell.size > 0 else 1
            ratio = obstacle_pixels / total_pixels
            if ratio > threshold_ratio:
                row_data.append(1)
            else:
                row_data.append(0)

        grid_map.append(row_data)

    return np.array(grid_map, dtype=int)


def heuristic_euclidian(node, goal):
    #calculating the distance by the pythagore theorem
    x1, y1 = node
    x2, y2 = goal
    return ((x1-x2)**2+(y1-y2)**2)**0.5


def grid_to_graph(grid):
    graph = {}
    rows, cols = grid.shape
    directions = [
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -1), (-1, 1), (1, -1), (1, 1)
    ]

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
                        cost = math.sqrt(2) if (dr != 0 and dc != 0) else 1.0
                        graph[current_node][(nr, nc)] = cost
    return graph


def a_star(graph, start, goal, heuristic):
    if start not in graph or goal not in graph:
        return None
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}

    g_score = {node: float('inf') for node in graph}
    g_score[start] = 0

    f_score = {node: float('inf') for node in graph}
    f_score[start] = heuristic(start, goal)

    while open_set:
        current_f, current = heapq.heappop(open_set)

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]

        for neighbor, cost in graph[current].items():
            tentative_g = g_score[current] + cost

            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score[neighbor] = tentative_g + heuristic(neighbor, goal)
                if not any(neighbor == item[1] for item in open_set):
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))

    return None


# ==============================================================================
# 2. DELTA-APPROXIMATION ALGORITHM
# ==============================================================================

def euclidean_dist(p1, p2):
    return float(np.linalg.norm(np.array(p1, dtype=float) - np.array(p2, dtype=float)))


def calculate_path_length(path):
    if len(path) < 2:
        return 0.0
    return sum(euclidean_dist(path[i], path[i + 1]) for i in range(len(path) - 1))


def extract_waypoints(grid_path, angle_threshold_deg=15.0):
    if len(grid_path) <= 2:
        return [np.array(p, dtype=float) for p in grid_path]

    waypoints = [np.array(grid_path[0], dtype=float)]
    angle_threshold_rad = np.radians(angle_threshold_deg)

    for i in range(1, len(grid_path) - 1):
        v1 = np.array(grid_path[i], dtype=float) - np.array(grid_path[i - 1], dtype=float)
        v2 = np.array(grid_path[i + 1], dtype=float) - np.array(grid_path[i], dtype=float)

        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 > 0 and norm2 > 0:
            cos_angle = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0)
            angle = np.arccos(cos_angle)
            if angle >= angle_threshold_rad:
                waypoints.append(np.array(grid_path[i], dtype=float))

    waypoints.append(np.array(grid_path[-1], dtype=float))
    return waypoints


def is_valid_point(point, grid_map):
    r = int(round(point[0]))
    c = int(round(point[1]))
    rows, cols = grid_map.shape

    if 0 <= r < rows and 0 <= c < cols:
        return grid_map[r, c] == 0
    return False


def optimize_node_position(p_prev, p_curr, p_next, perp_vec, search_range, grid_map, samples=80):
    best_p = p_curr.copy()
    min_dist = euclidean_dist(p_prev, p_curr) + euclidean_dist(p_curr, p_next)

    t_vals = np.linspace(-search_range, search_range, samples)
    for t in t_vals:
        p_cand = p_curr + t * perp_vec
        if is_valid_point(p_cand, grid_map):
            dist = euclidean_dist(p_prev, p_cand) + euclidean_dist(p_cand, p_next)
            if dist < min_dist:
                min_dist = dist
                best_p = p_cand.copy()

    return best_p


def run_pure_dap(grid_path, grid_map, delta=1e-3, search_range=2.5, max_iter=150):
    t_start = time.time()
    waypoints = extract_waypoints(grid_path)
    N = len(waypoints)

    if N <= 2:
        length = calculate_path_length(waypoints)
        return np.array(waypoints), length, (time.time() - t_start) * 1000.0

    P = [p.copy() for p in waypoints]

    perp_vectors = []
    for i in range(1, N - 1):
        dir_vec = P[i + 1] - P[i - 1]
        norm = np.linalg.norm(dir_vec)
        if norm > 0:
            dir_vec = dir_vec / norm
        else:
            dir_vec = np.array([1.0, 0.0])
        perp = np.array([-dir_vec[1], dir_vec[0]])
        perp_vectors.append(perp)

    prev_length = calculate_path_length(P)

    for _ in range(max_iter):
        for i in range(1, N - 1):
            p_prev = P[i - 1]
            p_next = P[i + 1]
            p_curr = P[i]
            perp_vec = perp_vectors[i - 1]

            P[i] = optimize_node_position(
                p_prev, p_curr, p_next, perp_vec, search_range, grid_map
            )

        current_length = calculate_path_length(P)
        if abs(prev_length - current_length) <= delta:
            break
        prev_length = current_length

    elapsed_ms = (time.time() - t_start) * 1000.0
    return np.array(P), current_length, elapsed_ms


# ==============================================================================
# 3. MAIN PROGRAM.
# ==============================================================================

if __name__ == "__main__":
    image_path = "asao.jpg"
    start_node = (8,0)
    goal_node = (99,99)

    # 1. CONVERTING MAP TO GRID
    grid_map = convert_image_to_grid(image_path, grid_rows=100, grid_cols=100)
    if grid_map[start_node[0], start_node[1]] == 1:
        grid_map[start_node[0], start_node[1]] = 0
    if grid_map[goal_node[0], goal_node[1]] == 1:
        grid_map[goal_node[0], goal_node[1]] = 0

    # 2. CREATING GRAPH
    my_graph = grid_to_graph(grid_map)
    print(f"Finding path from {start_node} to {goal_node} via A*...")

    t0 = time.time()
    shortest_path = a_star(my_graph, start_node, goal_node, heuristic_euclidian)
    t_astar_ms = (time.time() - t0) * 1000.0

    if shortest_path:
        astar_len = calculate_path_length(shortest_path)

        # 3. RUN DAP ON THE A* PATH
        dap_path, dap_len, dap_time_ms = run_pure_dap(
            grid_path=shortest_path,
            grid_map=grid_map,
            delta=1e-3,
            search_range=2.5
        )

        print("\n" + "=" * 60)
        print("1. A* SHORTES PATH:")
        print("=" * 60)
        print(f"+ NUMBER OF NODES: {len(shortest_path)-1}")
        print(f"+ A* PATH COORDINATES: {shortest_path}")
        print(f"+ A* PATH LENGTH:  {astar_len:.2f} PATH UNITS")

        print("\n" + "=" * 60)
        print("2. A* PATH PATH WITH DAP:")
        print("=" * 60)
        print(f"+ NUMBER OF NODES: {len(dap_path)}")
        print(f"+ DAP PATH COORDINATES:\n{np.round(dap_path, 2).tolist()}")
        print(f"+ DAP PATH LENGTH:  {dap_len:.2f} PATH UNITS")

        diff_len = astar_len - dap_len
        percent_reduced = (diff_len / astar_len) * 100.0
        print("\n" + "=" * 60)
        print(f"SUCCEEDED: LENGTH SHORTEN BY {diff_len:.2f} PATH UNITS ({percent_reduced:.2f}%) PATH LENGTH!")
        print("=" * 60)
    else:
        print("\nNo possible path found by A*.")
