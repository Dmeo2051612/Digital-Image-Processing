import os
import numpy as np
from PIL import Image

def read_binary(path):
    image = Image.open(path).convert("L")
    return np.asarray(image) < 128

def save_binary(binary, path):
    output = np.where(binary, 0, 255).astype(np.uint8)
    Image.fromarray(output).save(path)

def morphology(binary, element, operation):
    height, width = binary.shape
    element_height, element_width = element.shape

    center_y = element_height // 2
    center_x = element_width // 2

    padded = np.pad(
        binary,
        (
            (center_y, element_height - center_y - 1),
            (center_x, element_width - center_x - 1)
        ),
        mode="constant",
        constant_values=False
    )

    if operation == "erosion":
        result = np.ones((height, width), dtype=bool)
    else:
        result = np.zeros((height, width), dtype=bool)

    positions = np.argwhere(element == 1)

    for i, j in positions:
        area = padded[i:i + height, j:j + width]

        if operation == "erosion":
            result = result & area
        elif operation == "dilation":
            result = result | area

    return result

def extract_boundary(binary, element):
    eroded = morphology(binary, element, "erosion")
    return binary & (~eroded)

def main():
    os.makedirs("output", exist_ok=True)

    element_hw41 = np.array([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1]
    ], dtype=np.uint8)

    image_hw41 = read_binary("input/HW4-1_binary.png")

    eroded = morphology(image_hw41, element_hw41, "erosion")
    dilated = morphology(image_hw41, element_hw41, "dilation")

    save_binary(image_hw41, "output/HW4-1_original.png")
    save_binary(eroded, "output/HW4-1_erosion.png")
    save_binary(dilated, "output/HW4-1_dilation.png")

    element_contour = np.ones((3, 3), dtype=np.uint8)
    image_hw42 = read_binary("input/HW4-2_binary.png")
    boundary = extract_boundary(image_hw42, element_contour)

    save_binary(image_hw42, "output/HW4-2_original.png")
    save_binary(boundary, "output/HW4-2_boundary.png")

    print("Da xu ly xong. Xem cac anh trong thu muc output.")

if __name__ == "__main__":
    main()
