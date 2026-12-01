from __future__ import annotations
import threading

import cv2
import numpy as np
from PIL import Image, ImageOps

def read_image(path):
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            return np.ascontiguousarray(np.asarray(img)[:, :, ::-1])  # RGB -> BGR
    except Exception:
        pass
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


class Comparator:
    def __init__(self, path):
        self.image = read_image(path)
        if self.image is None:
            raise ValueError(f"Nie udało się wczytać obrazu: {path}")

    def compare(self, other):
        raise NotImplementedError()


class HistogramComparator(Comparator):
    def __init__(self, path, comparator, bins=(50, 60)):
        super().__init__(path)
        self.hist = None
        self.comparator = comparator
        self.bins = bins

    def histogram(self):
        if self.hist is None:
            hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
            self.hist = cv2.calcHist([hsv], [0, 1], None, self.bins, [0, 180, 0, 256]).flatten()
            cv2.normalize(self.hist, self.hist, alpha=1, beta=0, norm_type=cv2.NORM_L1)
            
        return self.hist

    def compare(self, other):
        other_histogram = other.histogram()
        score = self.comparator(self.histogram(), other_histogram)
        return score


class LBPComparator(Comparator):
    def __init__(self, path, comparator, R=1, P=8, resize=(256, 256), field=(16, 16)):
        super().__init__(path)
        self.lbp_hist = None
        self.comparator = comparator
        self.R = R
        self.P = P
        if (resize[0] % field[0] != 0) or (resize[1] % field[1] != 0):
            raise ValueError()
        self.resize = resize
        self.field = field

    def lbp(self):
        if self.lbp_hist is None:
            gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, self.resize)
            H, W = gray.shape

            center = gray.astype(np.float32)
            lbp_map = np.zeros((H, W), dtype=np.uint64)

            xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
            for p in range(self.P):
                angle = 2.0 * np.pi * p / self.P
                map_x = xx + self.R * np.cos(angle)
                map_y = yy - self.R * np.sin(angle)
                
                map_xy = np.stack([map_x, map_y], axis=-1).astype(np.float32)
                
                sampled = cv2.remap(center, map_xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                
                bit = (sampled >= center).astype(np.uint64)
                lbp_map |= (bit << p)

            fw, fh = self.field
            histograms = []
            num_bins = 2 ** self.P
            
            for y in range(0, H, fh):
                for x in range(0, W, fw):
                    block = lbp_map[y:y+fh, x:x+fw]
                    hist, _ = np.histogram(block.ravel(), bins=num_bins, range=(0, num_bins))
                    histograms.append(hist)

            self.lbp_hist = np.concatenate(histograms).astype(np.float32)
            norm_sum = np.sum(self.lbp_hist)
            if norm_sum > 0:
                self.lbp_hist /= norm_sum

        return self.lbp_hist

    def compare(self, other):
        other_histogram = other.lbp()
        score = self.comparator(self.lbp(), other_histogram)
        return score


class ORBComparator(Comparator):
    def __init__(self, path, n_features=1000, max_size=640, ratio=0.75, ransac=True, normalize=False):
        super().__init__(path)
        self.n_features = n_features
        self.max_size = max_size
        self.ratio = ratio
        self.ransac = ransac
        self.normalize = normalize
        self._features = None

    def features(self):
        if self._features is None:
            gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            scale = self.max_size / max(h, w)
            if scale < 1:
                gray = cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            orb = cv2.ORB_create(nfeatures=self.n_features)
            keypoints, descriptors = orb.detectAndCompute(gray, None)
            self._features = (keypoints, descriptors)
            self.image = None
        return self._features

    def compare(self, other):
        kp1, des1 = self.features()
        kp2, des2 = other.features()
        if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
            return 0.0

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        pairs = matcher.knnMatch(des1, des2, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < self.ratio * p[1].distance]
        count = len(good)

        if self.ransac:
            if count < 4:
                count = 0
            else:
                src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
                count = int(mask.sum()) if mask is not None else 0

        if self.normalize:
            return count / min(len(kp1), len(kp2))
        return float(count)


def dct_matrix(n):
    k = np.arange(n).reshape(-1, 1)
    i = np.arange(n).reshape(1, -1)
    c = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    c[0, :] *= np.sqrt(1.0 / n)
    c[1:, :] *= np.sqrt(2.0 / n)
    return c


class PHashComparator(Comparator):
    _dct_cache = {}

    def __init__(self, path, comparator, hash_size=8, factor=4, threshold="median"):
        super().__init__(path)
        self.comparator = comparator
        self.hash_size = hash_size
        self.size = hash_size * factor
        self.threshold = threshold
        self._hash = None

    @classmethod
    def _dct(cls, n):
        if n not in cls._dct_cache:
            cls._dct_cache[n] = dct_matrix(n)
        return cls._dct_cache[n]

    def phash(self):
        if self._hash is None:
            gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA).astype(np.float64)

            c = self._dct(self.size)
            coeffs = c @ small @ c.T

            low = coeffs[:self.hash_size, :self.hash_size].flatten()
            ac = low[1:]
            thr = np.median(ac) if self.threshold == "median" else np.mean(ac)
            self._hash = (ac > thr).astype(np.uint8)
            self.image = None  # obraz nie jest już potrzebny
        return self._hash

    def compare(self, other):
        return self.comparator(self.phash(), other.phash())


class CNNFeatureExtractor:

    MODELS = {
        "ResNet18": ("resnet18", "ResNet18_Weights"),
        "ResNet34": ("resnet34", "ResNet34_Weights"),
        "ResNet50": ("resnet50", "ResNet50_Weights"),
        "ResNet101": ("resnet101", "ResNet101_Weights"),
    }
    _cache = {}
    _lock = threading.Lock()

    @classmethod
    def get(cls, model_name, device="auto"):
        import torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Wybrano GPU, ale CUDA nie jest dostępna – wybierz CPU lub Auto.")
        key = (model_name, device)
        with cls._lock:
            if key not in cls._cache:
                cls._cache[key] = cls(model_name, device)
            return cls._cache[key]

    def __init__(self, model_name, device):
        import torch
        from torchvision import models

        fn_name, weights_name = self.MODELS[model_name]
        weights = getattr(models, weights_name).DEFAULT
        model = getattr(models, fn_name)(weights=weights)
        model.fc = torch.nn.Identity()
        self.model = model.eval().to(device)
        self.transform = weights.transforms()
        self.device = device
        self._torch = torch

    def __call__(self, bgr_image):
        torch = self._torch
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).to(self.device)
        x = self.transform(x).unsqueeze(0)
        with torch.inference_mode():
            features = self.model(x)
        return features.squeeze(0).float().cpu().numpy()


class CNNComparator(Comparator):
    def __init__(self, path, comparator, model="ResNet50", device="auto"):
        super().__init__(path)
        self.comparator = comparator
        self.model = model
        self.device = device
        self._features = None

    def features(self):
        if self._features is None:
            self._features = CNNFeatureExtractor.get(self.model, self.device)(self.image)
            self.image = None
        return self._features

    def compare(self, other):
        return self.comparator(self.features(), other.features())
