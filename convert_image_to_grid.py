#converting map and image into grid_map.
#using the CV library in Python


import cv2


def convert_image_to_grid(image_path, grid_rows=100, grid_cols=100, threshold_ratio=0.3):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("image not found")
        return None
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
            total_pixels = cell.size
            ratio = obstacle_pixels / total_pixels
            if ratio > threshold_ratio:
                row_data.append(1)
            else:
                row_data.append(0)

        grid_map.append(row_data)

    return grid_map
map = convert_image_to_grid("obstacle1.jpg", grid_rows=50, grid_cols=60)
for row in map:
    print(row)
