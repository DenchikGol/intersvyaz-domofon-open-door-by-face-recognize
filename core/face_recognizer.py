import logging
import os
import threading

import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis

from config.config import (
    CTX_ID,
    DET_SIZE,
    FACE_SIMILARITY_THRESHOLD,
    MIN_DET_SCORE,
    MIN_FACE_SIZE,
    MODEL_NAME,
    PERSON_DIR,
)
from utils.path_utils import get_data_path

_LOGGER = logging.getLogger(__name__)


def _preload_gpu_libraries() -> None:
    """Подгружает CUDA/cuDNN из pip-пакетов nvidia-* для onnxruntime-gpu."""
    preload = getattr(ort, "preload_dlls", None)
    if preload is None:
        return
    try:
        preload()
    except Exception:
        _LOGGER.warning("Не удалось предзагрузить CUDA/cuDNN библиотеки", exc_info=True)


class FaceRecognizer:
    def __init__(self, model_name=MODEL_NAME, ctx_id=CTX_ID):
        if ctx_id >= 0:
            _preload_gpu_libraries()
        self.app = FaceAnalysis(
            name=model_name,
            allowed_modules=["detection", "recognition"],
        )
        self.app.prepare(ctx_id=ctx_id, det_size=(DET_SIZE, DET_SIZE))
        self.providers = {
            task: model.session.get_providers()
            for task, model in self.app.models.items()
            if getattr(model, "session", None) is not None
        }
        if ctx_id < 0:
            _LOGGER.info(f"InsightFace работает на CPU (ctx_id={ctx_id}): {self.providers}")
        elif any("CUDAExecutionProvider" in p for p in self.providers.values()):
            _LOGGER.info(f"InsightFace использует GPU (CUDA): {self.providers}")
        else:
            _LOGGER.warning(
                f"GPU (CUDA) недоступен, InsightFace работает на CPU: {self.providers}"
            )
        self.known_faces = []
        self.threshold = FACE_SIMILARITY_THRESHOLD
        # ONNX Runtime-сессия используется из нескольких камер одновременно,
        # поэтому вызовы модели сериализуем.
        self._inference_lock = threading.Lock()

    def analyze(self, frame_bgr: np.ndarray):
        """Запускает детектор и распознаватель InsightFace (ожидает BGR-кадр)."""
        with self._inference_lock:
            return self.app.get(frame_bgr)

    def is_face_acceptable(self, face) -> bool:
        """Отсекает мелкие и неуверенно найденные лица."""
        bbox = getattr(face, "bbox", None)
        if bbox is None:
            return False
        width = float(bbox[2] - bbox[0])
        height = float(bbox[3] - bbox[1])
        if min(width, height) < MIN_FACE_SIZE:
            return False
        det_score = getattr(face, "det_score", 0.0) or 0.0
        if det_score < MIN_DET_SCORE:
            return False
        if getattr(face, "normed_embedding", None) is None:
            return False
        return True

    def load_known_faces(self, person_dir=None):
        """Загружает эталоны из person_dir: папка = имя человека, файлы = его фото."""
        if person_dir is None:
            person_dir = get_data_path(PERSON_DIR)

        self.known_faces.clear()

        _LOGGER.info(f"Загрузка эталонов из {person_dir}")
        if not os.path.isdir(person_dir):
            raise ValueError(f"Папка с эталонами не найдена: {person_dir}")

        for person_name in sorted(os.listdir(person_dir)):
            person_path = os.path.join(person_dir, person_name)
            if not os.path.isdir(person_path):
                _LOGGER.warning(
                    f"Файл {person_path} пропущен: фото должны лежать "
                    "в папке с именем человека"
                )
                continue

            embeddings = []
            for filename in sorted(os.listdir(person_path)):
                if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                filepath = os.path.join(person_path, filename)
                img = cv2.imread(filepath)
                if img is None:
                    _LOGGER.warning(
                        f"[{person_name}/{filename}] Не удалось прочитать {filepath}"
                    )
                    continue
                faces = self.analyze(img)
                if not faces:
                    _LOGGER.warning(f"В {person_name}/{filename} не найдено лиц")
                    continue
                if len(faces) > 1:
                    _LOGGER.warning(
                        f"В {person_name}/{filename} найдено несколько лиц "
                        f"({len(faces)}), используется самое крупное"
                    )
                face = max(
                    faces,
                    key=lambda item: (
                        (item.bbox[2] - item.bbox[0])
                        * (item.bbox[3] - item.bbox[1])
                        * (getattr(item, "det_score", 0.0) or 0.0)
                    ),
                )
                embedding = face.normed_embedding
                if embedding is None:
                    _LOGGER.warning(
                        f"В {person_name}/{filename} не удалось получить вложение"
                    )
                    continue
                embeddings.append(np.asarray(embedding, dtype=np.float32))
                _LOGGER.info(
                    f"Загружен эталон {person_name}: {filename} "
                    f"(всего фото: {len(embeddings)})"
                )

            if not embeddings:
                _LOGGER.warning(f"Для {person_name} не загружено ни одного лица")
                continue

            # Объединяем все фото одного человека в один усреднённый
            # нормированный эталон (центроид).
            centroid = np.mean(embeddings, axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm == 0.0:
                _LOGGER.warning(f"Нулевое усреднённое вложение для {person_name}")
                continue
            centroid = (centroid / norm).astype(np.float32)
            self.known_faces.append({"name": person_name, "embedding": centroid})
            _LOGGER.info(
                f"Человек {person_name}: загружено фото {len(embeddings)}, "
                "эталон усреднён"
            )
        if not self.known_faces:
            _LOGGER.error(f"Не загружено ни одного лица из {person_dir}")
            raise ValueError(f"Не загружено ни одного лица из {person_dir}")

    def recognize(self, face_embedding):
        """Проверяет, соответствует ли вложение какому-либо известному лицу.
        Возвращает (bool, name_or_None, max_similarity)."""
        best_name = None
        best_score = -1.0
        for known in self.known_faces:
            sim = float(np.dot(face_embedding, known["embedding"]))
            if sim > best_score:
                best_score = sim
                best_name = known["name"]
        if best_score > self.threshold:
            return True, best_name, best_score
        return False, None, best_score
