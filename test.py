import cv2
import numpy as np


def shuffle_image_pixels(image_path, output_path):
  # Wczytanie obrazu
  img = cv2.imread(image_path)
  if img is None:
    raise ValueError(f"Nie udało się wczytać obrazu ze ścieżki: {image_path}")

  h, w, c = img.shape

  # Spłaszczenie obrazu do wymiaru (liczba_pikseli, kanały_kolorów)
  pixels = img.reshape(-1, c)

  # Losowe przemieszanie kolejności wierszy (pikseli)
  np.random.shuffle(pixels)

  # Przywrócenie pierwotnego kształtu siatki obrazu
  shuffled_img = pixels.reshape(h, w, c)

  # Zapisanie wyniku
  cv2.imwrite(output_path, shuffled_img)
  print(f"Zapisano przetworzony obraz w: {output_path}")

shuffle_image_pixels('images/1.jpg', 'images/shuffled.png')