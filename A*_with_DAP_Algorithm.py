import cv2
import numpy as np
import math
import heapq
import matplotlib.pyplot as plt
import time
#converting image to a 100x100 pixels grid map.
def convert_image_to_grid(image_path, grid_size=(100, 100), threshold=127):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    resized_img = cv2.resize(img, grid_size, interpolation=cv2.INTER_NEAREST)
    _, binary_img = cv2.threshold(resized_img, threshold, 255, cv2.THRESH_BINARY)
    grid = np.where(binary_img == 0, 1, 0)
    return grid

#heuristic function
def heuristic_euclidian(node, goal):
    x1, y1 = node
    x2, y2 = goal
    return ((x1-x2)**2+(y1-y2)**2)**0.5

#converting the grid map to a graph as input value for A*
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

# A* algorithm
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

def euclidean_dist(p1, p2):
    return float(math.hypot(p1[0] - p2[0], p1[1] - p2[1]))


def calculate_path_length(path):
    if len(path) < 2:
        return 0.0
    return sum(euclidean_dist(path[i], path[i + 1]) for i in range(len(path) - 1))

# extracting crucial waypoints in the grid path as cornerstone for the DAP algorithm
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

# Checking if the points is obstacle or not
def is_valid_point(point, grid_map):
    r = int(math.floor(point[0] + 0.5))
    c = int(math.floor(point[1] + 0.5))
    rows, cols = grid_map.shape
    if 0 <= r < rows and 0 <= c < cols:
        return grid_map[r, c] == 0
    return False

# Checking for collision, preventing unrealistic path
def is_segment_collision_free(p1, p2, grid_map):
    rows, cols = grid_map.shape
    x0, y0 = float(p1[0]) + 0.5, float(p1[1]) + 0.5
    x1, y1 = float(p2[0]) + 0.5, float(p2[1]) + 0.5

    r, c = int(math.floor(x0)), int(math.floor(y0))
    r_end, c_end = int(math.floor(x1)), int(math.floor(y1))

    if r < 0 or r >= rows or c < 0 or c >= cols or grid_map[r, c] == 1:
        return False
    if r_end < 0 or r_end >= rows or c_end < 0 or c_end >= cols or grid_map[r_end, c_end] == 1:
        return False
    if r == r_end and c == c_end:
        return True

    dx = x1 - x0
    dy = y1 - y0
    step_r = 1 if dx > 0 else (-1 if dx < 0 else 0)
    step_c = 1 if dy > 0 else (-1 if dy < 0 else 0)

    if dx != 0.0:
        t_delta_r = abs(1.0 / dx)
        next_r = (r + 1) if dx > 0 else r
        t_max_r = (next_r - x0) / dx
    else:
        t_delta_r = float('inf')
        t_max_r = float('inf')

    if dy != 0.0:
        t_delta_c = abs(1.0 / dy)
        next_c = (c + 1) if dy > 0 else c
        t_max_c = (next_c - y0) / dy
    else:
        t_delta_c = float('inf')
        t_max_c = float('inf')

    while not (r == r_end and c == c_end):
        if min(t_max_r, t_max_c) > 1.0 + 1e-12:
            break

        if abs(t_max_r - t_max_c) < 1e-12:
            r_next, c_next = r + step_r, c + step_c
            if (0 <= r_next < rows and 0 <= c < cols and grid_map[r_next, c] == 1) and \
               (0 <= r < rows and 0 <= c_next < cols and grid_map[r, c_next] == 1):
                return False
            r, c = r_next, c_next
            t_max_r += t_delta_r
            t_max_c += t_delta_c
        elif t_max_r < t_max_c:
            r += step_r
            t_max_r += t_delta_r
        else:
            c += step_c
            t_max_c += t_delta_c

        if r < 0 or r >= rows or c < 0 or c >= cols or grid_map[r, c] == 1:
            return False

    return True

# Creating a fixed segment, optimal the grid map using DAP algorithm
def build_fixed_segment(center, seg_dir, max_range, grid_map, ray_step=0.05):
    def raycast(direction):
        last_valid = center.copy()
        num_steps = int(math.floor(max_range / ray_step))
        for k in range(1, num_steps + 1):
            cand = center + (k * ray_step) * direction
            if is_valid_point(cand, grid_map):
                last_valid = cand
            else:
                break
        return last_valid

    seg_a = raycast(-seg_dir)
    seg_b = raycast(seg_dir)
    return seg_a, seg_b


def analytic_optimal_on_segment(p_prev, p_next, seg_a, seg_b):
    ab = seg_b - seg_a
    seg_len = float(np.linalg.norm(ab))
    if seg_len < 1e-9:
        return seg_a.copy()

    u = ab / seg_len
    n = np.array([-u[1], u[0]])

    v1 = p_prev - seg_a
    v2 = p_next - seg_a

    s1 = float(np.dot(v1, u))
    s2 = float(np.dot(v2, u))
    d1 = abs(float(np.dot(v1, n)))
    d2 = abs(float(np.dot(v2, n)))

    if d1 + d2 < 1e-9:
        s_opt = 0.5 * (s1 + s2)
    else:
        s_opt = (s1 * d2 + s2 * d1) / (d1 + d2)

    s_clamped = float(np.clip(s_opt, 0.0, seg_len))
    return seg_a + s_clamped * u


def optimize_node_on_segment(p_prev, p_curr, p_next, seg_a, seg_b, grid_map, bisection_iters=12):
    p_opt = analytic_optimal_on_segment(p_prev, p_next, seg_a, seg_b)

    if euclidean_dist(p_opt, p_curr) < 1e-6:
        return p_curr
    if is_segment_collision_free(p_prev, p_opt, grid_map) and \
       is_segment_collision_free(p_opt, p_next, grid_map):
        return p_opt
    low = p_curr.copy()
    high = p_opt.copy()
    best_p = p_curr.copy()
    best_dist = euclidean_dist(p_prev, p_curr) + euclidean_dist(p_curr, p_next)

    for _ in range(bisection_iters):
        mid = 0.5 * (low + high)
        if is_segment_collision_free(p_prev, mid, grid_map) and \
           is_segment_collision_free(mid, p_next, grid_map):
            d = euclidean_dist(p_prev, mid) + euclidean_dist(mid, p_next)
            if d < best_dist:
                best_dist = d
                best_p = mid.copy()
            low = mid
        else:
            high = mid

    return best_p


def run_pure_dap(grid_path, grid_map, delta=1e-3, search_range=2.5, max_iter=150):
    t_start = time.time()
    waypoints = extract_waypoints(grid_path)
    N = len(waypoints)

    if N <= 2:
        length = calculate_path_length(waypoints)
        return np.array(waypoints), length, (time.time() - t_start) * 1000.0

    P = [p.copy() for p in waypoints]
    critical_segments = []
    for i in range(1, N - 1):
        v1 = waypoints[i - 1] - waypoints[i]
        v2 = waypoints[i + 1] - waypoints[i]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        bisector = (v1 / n1) + (v2 / n2) if (n1 > 0 and n2 > 0) else np.zeros(2)
        b_norm = np.linalg.norm(bisector)
        if b_norm > 1e-6:
            seg_dir = bisector / b_norm
        else:
            dir_vec = waypoints[i + 1] - waypoints[i - 1]
            d_norm = np.linalg.norm(dir_vec)
            dir_vec = dir_vec / d_norm if d_norm > 0 else np.array([1.0, 0.0])
            seg_dir = np.array([-dir_vec[1], dir_vec[0]])

        critical_segments.append(build_fixed_segment(waypoints[i], seg_dir, search_range, grid_map))
    prev_length = calculate_path_length(P)
    current_length = prev_length

    for _ in range(max_iter):
        for i in range(1, N - 1):
            seg_a, seg_b = critical_segments[i - 1]
            P[i] = optimize_node_on_segment(
                P[i - 1], P[i], P[i + 1], seg_a, seg_b, grid_map
            )

        current_length = calculate_path_length(P)
        if abs(prev_length - current_length) <= delta:
            break
        prev_length = current_length

    elapsed_ms = (time.time() - t_start) * 1000.0
    return np.array(P), current_length, elapsed_ms

if __name__ == "__main__":
    IMAGE_FILE = "asao.jpg"
    GRID_DIM = (100, 100)

    try:
        grid_map = convert_image_to_grid(IMAGE_FILE, grid_size=GRID_DIM)
    except FileNotFoundError:
        grid_map = np.zeros(GRID_DIM, dtype=int)
        grid_map[20:40, 20:60] = 1
        grid_map[60:80, 40:80] = 1
        grid_map[30:70, 75:85] = 1
        grid_map[50:65, 10:30] = 1

    start_node = (8, 0)
    goal_node = (99, 99)

    if grid_map[start_node] == 1 or grid_map[goal_node] == 1:
        exit()

    # 1. Chạy A* (giữ nguyên gốc)
    t0 = time.time()
    graph = grid_to_graph(grid_map)
    shortest_path = a_star(graph, start_node, goal_node, heuristic_euclidian)
    time_astar = (time.time() - t0) * 1000.0

    if not shortest_path:
        exit()

    astar_len = calculate_path_length(shortest_path)
    dap_path, dap_len, dap_time = run_pure_dap(
        shortest_path, grid_map, delta=1e-3, search_range=2.5
    )
    collision_segments = sum(
        not is_segment_collision_free(dap_path[i], dap_path[i + 1], grid_map)
        for i in range(len(dap_path) - 1)
    )
    saved_dist = astar_len - dap_len
    saved_pct = (saved_dist / astar_len) * 100 if astar_len > 0 else 0
    # Printing comparasion result
    # Ploting the graph path
    print(f"{'Criteria':<25} | {'Pure A* path':<15} | {'DAP path':<15}")
    print("-" * 60)
    print(f"{'Total path length':<25} | {astar_len:<15.2f} | {dap_len:<15.2f}")
    print(f"{'Nodes':<25} | {len(shortest_path):<15} | {len(dap_path):<15}")
    print("-" * 60)
    print(f"=> Total length reduced: {saved_dist:.2f} units ({saved_pct:.2f}%)")
    print("=" * 60)
    plt.figure(figsize=(9, 9))
    plt.imshow(grid_map, cmap='gray_r', origin='upper')
    astar_arr = np.array(shortest_path)
    plt.plot(astar_arr[:, 1], astar_arr[:, 0], color='blue', linestyle='--',
             linewidth=1.5, alpha=0.6, label=f'Pure A* (Len: {astar_len:.2f})')
    plt.plot(dap_path[:, 1], dap_path[:, 0], color='red', linewidth=2.5,
             label=f'A* with DAP (Len: {dap_len:.2f})')
    plt.scatter(dap_path[:, 1], dap_path[:, 0], color='orange', edgecolor='black',
                s=35, zorder=5, label=f'DAP nodes ({len(dap_path)})')

    plt.scatter(start_node[1], start_node[0], color='lime', edgecolor='black',
                s=120, zorder=6, label='Start')
    plt.scatter(goal_node[1], goal_node[0], color='magenta', edgecolor='black',
                s=120, zorder=6, label='Goal')

    plt.title(f"Comparing A* path and A* with DAP path (reduced by {saved_pct:.2f}%)")
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.show()
