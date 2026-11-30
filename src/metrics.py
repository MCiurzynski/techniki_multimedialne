
import numpy as np

class Metric:
    def reverse_sort(self):
        raise NotImplementedError()

    def __call__(self, hist, other_hist):
        raise NotImplementedError()

    def name(self):
        raise NotImplementedError()

class Bhattacharyya(Metric):
    def reverse_sort(self):
        return False
    def __call__(self, hist, other_hist):
            numerator = np.sum(np.sqrt(hist * other_hist))
            
            denominator = np.sqrt(np.sum(hist) * np.sum(other_hist))
            
            if denominator == 0:
                return 1.0 

            val = numerator / denominator
            val = np.clip(val, 0.0, 1.0)
            
            value = np.sqrt(1.0 - val)
            return float(value)

    def name(self):
        return 'Bhattacharyya'

class Pearson(Metric):
    def reverse_sort(self):
        return True
    def __call__(self, hist, other_hist):
        # Centralizing
        hist = hist - np.mean(hist)
        other_hist = other_hist - np.mean(other_hist)

        # Pearson correlation
        denominator = np.sqrt(np.sum(hist ** 2) * np.sum(other_hist ** 2))
        if denominator == 0:
            return 0.0

        value = np.sum(hist * other_hist) / denominator
        return float(value)

    def name(self):
        return 'Pearson'

class ChiSquare(Metric):
    def reverse_sort(self):
        return False
    def __call__(self, hist, other_hist):
        diff_sq = (hist - other_hist) ** 2
        # Dzielimy tylko tam, gdzie hist != 0, w przeciwnym razie wpisujemy 0
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(hist != 0, diff_sq / hist, 0.0)
        return float(np.sum(result))
    def name(self):
        return 'ChiSquare'

class Euclidean(Metric):

  def reverse_sort(self):
    return False  # Mniejsza odległość = większe podobieństwo

  def __call__(self, hist, other_hist):
    distance = np.linalg.norm(hist - other_hist)
    return float(distance)

  def name(self):
    return "Euclidean"


class Manhattan(Metric):

  def reverse_sort(self):
    return False  # Mniejsza odległość = większe podobieństwo

  def __call__(self, hist, other_hist):
    distance = np.sum(np.abs(hist - other_hist))
    return float(distance)

  def name(self):
    return "Manhattan"

class Cosine(Metric):

  def reverse_sort(self):
    return True  # Wyższe podobieństwo cosinusowe = większe podobieństwo

  def __call__(self, hist, other_hist):
    dot_prod = np.dot(hist, other_hist)
    norm_prod = np.linalg.norm(hist) * np.linalg.norm(other_hist)
    if norm_prod == 0:
      return 0.0
    return float(dot_prod / norm_prod)

  def name(self):
    return "Cosine"


class Hamming(Metric):

  def reverse_sort(self):
    return False  # Mniejsza odległość Hamminga = większe podobieństwo

  def __call__(self, hist, other_hist):
    h1 = np.asarray(hist).flatten()
    h2 = np.asarray(other_hist).flatten()
    distance = np.sum(h1 != h2)
    return float(distance)

  def name(self):
    return "Hamming"