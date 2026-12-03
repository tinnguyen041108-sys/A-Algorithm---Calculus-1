#sketching the shortest path.
def print_grid_with_path(grid_map, path, start, goal):
    if grid_map is None:
        print("empty_map")
        return

    rows = len(grid_map)
    cols = len(grid_map[0])
    path_set = set(path) if path else set()
    for r in range(rows):
        row_str = []
        for c in range(cols):
            current_pos = (r, c)

            if current_pos == start:
                row_str.append("S")
            elif current_pos == goal:
                row_str.append("G")
            elif current_pos in path_set:
                row_str.append("o")
            elif grid_map[r][c] == 1:
                row_str.append("#")
            else:
                row_str.append(".")
        print(" ".join(row_str))
