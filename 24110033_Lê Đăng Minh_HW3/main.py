import os
import numpy as np
from PIL import Image

def gaussian_transfer(shape, d0, highpass=False):
    rows, cols = shape
    y = np.arange(rows) - rows // 2
    x = np.arange(cols) - cols // 2
    X, Y = np.meshgrid(x, y)
    distance_squared = X**2 + Y**2
    lowpass = np.exp(-distance_squared / (2 * d0**2))
    if highpass:
        return 1 - lowpass
    return lowpass

def apply_frequency_filter(image_array, transfer):
    spectrum = np.fft.fftshift(np.fft.fft2(image_array.astype(np.float32)))
    filtered_spectrum = spectrum * transfer
    result = np.fft.ifft2(np.fft.ifftshift(filtered_spectrum))
    return np.real(result)

def to_display_image(result):
    return Image.fromarray(np.uint8(np.clip(result + 128, 0, 255)))

os.makedirs("output", exist_ok=True)

hand = np.asarray(Image.open("input/hand_xray.png").convert("L"), dtype=np.float32)
Hlp = gaussian_transfer(hand.shape, 25, False)
Hhp = gaussian_transfer(hand.shape, 25, True)
result_hw31 = apply_frequency_filter(hand, Hlp * Hhp)
to_display_image(result_hw31).save("output/HW3-1_highpass_result.png")

pcb = np.asarray(Image.open("input/circuit_board.png").convert("L"), dtype=np.float32)
Hhp_pcb = gaussian_transfer(pcb.shape, 30, True)

for passes in (1, 10, 100):
    result = apply_frequency_filter(pcb, Hhp_pcb ** passes)
    to_display_image(result).save(f"output/HW3-2_{passes}_passes.png")

print("Da xu ly xong. Ket qua nam trong thu muc output.")
