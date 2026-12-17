"""Module tiền xử lý ảnh và suy luận nhận dạng CAPTCHA bằng mô hình CRNN-CTC."""

from pathlib import Path
import time
from typing import Union

import cv2
import numpy as np
from tensorflow import keras

# Danh sách ký tự đầu ra: index 0 là CTC blank, theo sau là 19 ký tự hợp lệ
CHAR_LIST = [
    "blank",
    "2", "3", "4", "5", "6", "7", "8",
    "b", "c", "d", "e", "f", "g", "m", "n", "p", "w", "x", "y",
]

IMG_WIDTH = 200
IMG_HEIGHT = 50
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "captcha_ocr_prediction_model.keras"
)


class CaptchaPredictor:
    """Bộ suy luận nhận dạng chuỗi ký tự CAPTCHA từ ảnh."""

    def __init__(self, model_path: Union[str, Path] = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file mô hình: {self.model_path}")
        try:
            self.model = keras.models.load_model(self.model_path)
        except Exception as exc:
            raise RuntimeError(f"Không thể tải mô hình từ {self.model_path}: {exc}") from exc

    @staticmethod
    def preprocess(image_path: Union[str, Path], use_threshold: bool = False) -> np.ndarray:
        """Đọc ảnh xám, chuẩn hóa [0, 1] và chuyển về shape (1, 200, 50, 1) khớp lúc huấn luyện."""
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Không đọc được ảnh: {image_path}")

        if use_threshold:
            img = cv2.bilateralFilter(img, 5, 50, 50)
            _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=-1)
        img = np.transpose(img, (1, 0, 2))  # (width, height, 1) = (200, 50, 1)
        return np.expand_dims(img, axis=0)

    @staticmethod
    def decode_ctc_greedy(pred: np.ndarray) -> str:
        """Giải mã CTC theo chiến lược tham lam (loại bỏ ký tự lặp liên tiếp và blank)."""
        pred_argmax = np.argmax(pred, axis=1)
        decoded_chars = []
        last_char_idx = -1
        for idx in pred_argmax:
            if idx != 0 and idx != last_char_idx and idx < len(CHAR_LIST):
                decoded_chars.append(CHAR_LIST[idx])
            last_char_idx = idx
        return "".join(decoded_chars)

    def predict(
        self, image_path: Union[str, Path], use_threshold: bool = False
    ) -> tuple[str, float]:
        """Dự đoán chuỗi CAPTCHA trên một ảnh và trả về (chuỗi_dự_đoán, thời_gian_giây)."""
        start_time = time.perf_counter()
        tensor = self.preprocess(image_path, use_threshold=use_threshold)
        pred = self.model.predict(tensor, verbose=0)[0]
        decoded_text = self.decode_ctc_greedy(pred)
        elapsed = time.perf_counter() - start_time
        return decoded_text, elapsed
