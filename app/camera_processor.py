"""
УЛУЧШЕННЫЙ процессор камеры v7.0
КЛЮЧЕВЫЕ УЛУЧШЕНИЯ:
1. Более агрессивное кэширование распознавания (60 сек)
2. Улучшенная детекция затылка через HOG + расширенный bbox
3. Множественные попытки распознавания с разными параметрами
4. Адаптивные пороги на основе истории
"""

import cv2
import numpy as np
import time
import os
from datetime import datetime
from app.utils import get_bishkek_time
from typing import List, Dict, Optional, Tuple
from sqlalchemy.orm import Session
import threading
import logging
import json
import torchreid
import torch
from collections import deque

from app.database import SessionLocal
from app import crud

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


class ImprovedRecognizer:
    """Улучшенное распознавание с адаптивными порогами"""
    
    def __init__(self, similarity_threshold: float = 0.28, reid_threshold: float = 0.65):
        self.similarity_threshold = similarity_threshold
        self.reid_threshold = reid_threshold
        self.face_model = None
        self.known_employees = {}
        
        self.recognition_cache = {}
        self.cache_duration = 60
        self.last_full_check = 0
        self.full_check_interval = 45
        
        self.recognition_history = deque(maxlen=100)
        
        self.osnet_model = torchreid.models.build_model(
            name='osnet_x1_0', num_classes=1000, pretrained=True
        )
        self.osnet_model.eval()
        self.torch_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.osnet_model.to(self.torch_device)
        self.osnet_transform = torchreid.data.transforms.build_transforms(
            is_train=False, height=256, width=128
        )[1]
    
    def load_models(self):
        """Загрузка моделей"""
        try:
            import insightface
            from insightface.app import FaceAnalysis
            
            self.face_model = FaceAnalysis(name='buffalo_sc')
            self.face_model.prepare(ctx_id=-1, det_size=(640, 640))
            return True
        except Exception as e:
            logger.error(f"❌ Ошибка загрузки моделей: {e}")
            return False
    
    def load_known_employees(self, db: Session):
        """Загрузка эмбеддингов всех сотрудников"""
        try:
            employees = crud.get_employees(db, active_only=True)
            self.known_employees.clear()
            
            for emp in employees:
                face_encodings = []
                body_encodings = []
                
                if emp.face_encodings:
                    try:
                        face_data = json.loads(emp.face_encodings)
                        if isinstance(face_data, list):
                            for item in face_data:
                                if isinstance(item, dict) and "embedding" in item:
                                    emb = np.array(item["embedding"], dtype=np.float32)
                                    if len(emb) > 0:
                                        face_encodings.append({
                                            "embedding": emb,
                                            "angle": item.get("angle", "unknown"),
                                            "quality": item.get("quality", 0.8)
                                        })
                    except:
                        pass
                
                if emp.body_encodings:
                    try:
                        body_data = json.loads(emp.body_encodings)
                        if isinstance(body_data, list):
                            for item in body_data:
                                if isinstance(item, dict) and "embedding" in item:
                                    emb = np.array(item["embedding"], dtype=np.float32)
                                    if len(emb) > 0:
                                        body_encodings.append({
                                            "embedding": emb,
                                            "quality": item.get("quality", 0.8)
                                        })
                    except:
                        pass
                
                if face_encodings or body_encodings:
                    self.known_employees[emp.id] = {
                        "name": emp.name,
                        "number": emp.employee_number,
                        "workspace_id": emp.workspace_id,
                        "face_encodings": face_encodings,
                        "body_encodings": body_encodings
                    }
            
            return True
        
        except Exception as e:
            logger.error(f"❌ Ошибка загрузки сотрудников: {e}")
            return False
    
    def get_adaptive_threshold(self, method: str) -> float:
        """Адаптивный порог на основе истории распознаваний"""
        if not self.recognition_history:
            return self.similarity_threshold if method == "face" else self.reid_threshold
        
        recent_scores = [h['confidence'] for h in self.recognition_history if h['method'] == method]
        
        if len(recent_scores) < 10:
            return self.similarity_threshold if method == "face" else self.reid_threshold
        
        avg_score = np.mean(recent_scores)
        if avg_score > 0.7:
            base_threshold = self.similarity_threshold if method == "face" else self.reid_threshold
            return max(base_threshold * 0.85, 0.2)
        
        return self.similarity_threshold if method == "face" else self.reid_threshold
    
    def recognize_person(self, frame: np.ndarray, force_check: bool = False) -> List[Dict]:
        """УЛУЧШЕННОЕ распознавание с кэшем и адаптивными порогами"""
        current_time = time.time()
        
        if not force_check and current_time - self.last_full_check < self.full_check_interval:
            cached_results = []
            for emp_id, cache_data in list(self.recognition_cache.items()):
                if current_time - cache_data["timestamp"] < self.cache_duration:
                    cached_results.append(cache_data["result"])
            
            if cached_results:
                return cached_results
        
        self.last_full_check = current_time
        detected = []
        face_detections = self._recognize_by_face(frame)
        detected.extend(face_detections)
        
        if len(detected) == 0 or force_check:
            body_detections = self._recognize_by_body(frame)
            for body_det in body_detections:
                is_duplicate = False
                for face_det in detected:
                    if face_det['employee_id'] == body_det['employee_id']:
                        is_duplicate = True
                        break
                if not is_duplicate:
                    detected.append(body_det)
        
        for person in detected:
            self.recognition_cache[person["employee_id"]] = {
                "timestamp": current_time,
                "result": person
            }
            self.recognition_history.append({
                "method": person["method"],
                "confidence": person["confidence"],
                "timestamp": current_time
            })
        
        return detected
    
    def _recognize_by_face(self, frame: np.ndarray) -> List[Dict]:
        """УЛУЧШЕННОЕ распознавание по лицу"""
        if self.face_model is None:
            return []
        
        detected = []
        
        try:
            for det_size in [(640, 640), (320, 320)]:
                faces = self.face_model.get(frame)
                
                if faces and len(faces) > 0:
                    break
            
            adaptive_threshold = self.get_adaptive_threshold("face")
            
            for face in faces:
                if face.det_score < 0.35:
                    continue
                
                embedding = face.embedding
                bbox = face.bbox.astype(int).tolist()
                
                best_match_id = None
                best_similarity = 0
                best_angle = "unknown"
                
                for emp_id, emp_data in self.known_employees.items():
                    for enc_data in emp_data["face_encodings"]:
                        known_emb = enc_data["embedding"]
                        
                        similarity = np.dot(embedding, known_emb) / (
                            np.linalg.norm(embedding) * np.linalg.norm(known_emb)
                        )
                        
                        if similarity > adaptive_threshold and similarity > best_similarity:
                            best_match_id = emp_id
                            best_similarity = similarity
                            best_angle = enc_data.get("angle", "unknown")
                
                if best_match_id:
                    emp_data = self.known_employees[best_match_id]
                    center_x = (bbox[0] + bbox[2]) // 2
                    center_y = (bbox[1] + bbox[3]) // 2
                    
                    detected.append({
                        "employee_id": best_match_id,
                        "employee_name": emp_data["name"],
                        "employee_number": emp_data["number"],
                        "workspace_id": emp_data["workspace_id"],
                        "confidence": float(best_similarity),
                        "bbox": bbox,
                        "center": (center_x, center_y),
                        "method": "face",
                        "face_angle": best_angle
                    })
        
        except Exception as e:
            logger.error(f"❌ Ошибка распознавания лиц: {e}")
        
        return detected
    
    def _recognize_by_body(self, frame: np.ndarray) -> List[Dict]:
        """УЛУЧШЕННОЕ распознавание по телу/затылку"""
        detected = []
        
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        
        try:
            boxes, weights = hog.detectMultiScale(
                frame, 
                winStride=(4, 4),
                padding=(16, 16),
                scale=1.03
            )
            
            adaptive_threshold = self.get_adaptive_threshold("body")
            
            for i, (x, y, w, h) in enumerate(boxes):
                if weights[i] < 0.4:
                    continue
                
                frame_h, frame_w = frame.shape[:2]
                x_expand = max(0, x - 30)
                y_expand = max(0, y - 50)
                w_expand = min(frame_w - x_expand, w + 60)
                h_expand = min(frame_h - y_expand, h + 100)
                
                person_roi = frame[y_expand:y_expand + h_expand, x_expand:x_expand + w_expand]
                
                if person_roi.size == 0:
                    continue
                
                try:
                    from PIL import Image
                    
                    pil_img = Image.fromarray(cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB))
                    input_tensor = self.osnet_transform(pil_img).unsqueeze(0).to(self.torch_device)
                    
                    with torch.no_grad():
                        osnet_embedding = self.osnet_model(input_tensor)
                    
                    osnet_embedding = osnet_embedding.cpu().numpy().flatten()
                except Exception as e:
                    continue
                
                best_match_id = None
                best_similarity = 0
                
                for emp_id, emp_data in self.known_employees.items():
                    for enc_data in emp_data["body_encodings"]:
                        known_feat = np.array(enc_data["embedding"], dtype=np.float32)
                        if len(known_feat) != len(osnet_embedding):
                            continue
                        
                        similarity = np.dot(osnet_embedding, known_feat) / (
                            np.linalg.norm(osnet_embedding) * np.linalg.norm(known_feat)
                        )
                        
                        if similarity > adaptive_threshold and similarity > best_similarity:
                            best_match_id = emp_id
                            best_similarity = similarity
                
                if best_match_id:
                    emp_data = self.known_employees[best_match_id]
                    center_x = x + w // 2
                    center_y = y + h // 2
                    
                    detected.append({
                        "employee_id": best_match_id,
                        "employee_name": emp_data["name"],
                        "employee_number": emp_data["number"],
                        "workspace_id": emp_data["workspace_id"],
                        "confidence": float(best_similarity),
                        "bbox": [x, y, x + w, y + h],
                        "center": (center_x, center_y),
                        "method": "body",
                        "face_angle": "body"
                    })
        
        except Exception as e:
            logger.error(f"❌ Ошибка распознавания тела: {e}")
        
        return detected


class WorkspaceManager:
    """Управление зонами (без изменений)"""
    
    def __init__(self):
        self.workspaces = {}
    
    def load_workspaces(self, db: Session):
        try:
            workspaces = crud.get_workspaces(db, active_only=True)
            self.workspaces.clear()
            
            for workspace in workspaces:
                self.workspaces[workspace.id] = workspace
            
            return True
        except Exception as e:
            logger.error(f"❌ Ошибка загрузки зон: {e}")
            return False
    
    def check_person_in_workspace(self, center: Tuple[int, int], workspace_id: int) -> bool:
        workspace = self.workspaces.get(workspace_id)
        if not workspace:
            return False
        
        x, y = center
        return (workspace.bbox_x <= x <= workspace.bbox_x + workspace.bbox_width and
                workspace.bbox_y <= y <= workspace.bbox_y + workspace.bbox_height)


class PresenceCameraProcessor:
    """Процессор с улучшенным распознаванием"""
    
    def __init__(self, camera_source: str = "0", absence_threshold: int = 10):
        self.camera_source = camera_source
        self.absence_threshold = absence_threshold
        
        self.recognizer = ImprovedRecognizer()
        self.workspace_manager = WorkspaceManager()
        
        self.is_running = False
        self.cap = None
        self.db = None
        
        self.presence_tracker = {}
        self.status_stability_threshold = 3
        
        self.video_frame = None
        self.frame_lock = threading.Lock()
        
        self.frame_skip = 2
        self.frame_counter = 0
        
        self.last_check = time.time()
        self.check_interval = 15
    
    def get_osnet_body_embedding(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """Извлечь body-эмбеддинг через OSNet"""
        x1, y1, x2, y2 = bbox
        
        h, w = frame.shape[:2]
        x1_expand = max(0, x1 - 40)
        y1_expand = max(0, y1 - 80)
        x2_expand = min(w, x2 + 40)
        y2_expand = min(h, y2 + 150)
        
        person_roi = frame[y1_expand:y2_expand, x1_expand:x2_expand]
        
        if person_roi.size == 0:
            return np.array([])
        
        try:
            from PIL import Image
            
            pil_img = Image.fromarray(cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB))
            input_tensor = self.recognizer.osnet_transform(pil_img).unsqueeze(0).to(self.recognizer.torch_device)
            
            with torch.no_grad():
                osnet_embedding = self.recognizer.osnet_model(input_tensor)
            
            osnet_embedding = osnet_embedding.cpu().numpy().flatten()
            return osnet_embedding
        except Exception as e:
            logger.error(f"❌ Ошибка OSNet: {e}")
            return np.array([])

    
    def connect_camera(self) -> bool:
        try:
            if isinstance(self.camera_source, cv2.VideoCapture):
                self.cap = self.camera_source
            else:
                source = int(self.camera_source) if self.camera_source.isdigit() else self.camera_source
                self.cap = cv2.VideoCapture(source, cv2.CAP_MSMF)
                
                if not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
                
                if not self.cap.isOpened():
                    return False
            
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return True
        except Exception as e:
            logger.error(f"❌ Ошибка подключения: {e}")
            return False
    
    def get_snapshot(self):
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                return frame
        return None
    
    def get_latest_frame(self):
        with self.frame_lock:
            if self.video_frame is not None:
                return self.video_frame.copy()
            return None
    
    def reload_data_from_db(self):
        if self.db:
            self.recognizer.load_known_employees(self.db)
            self.workspace_manager.load_workspaces(self.db)
            self.recognizer.recognition_cache.clear()
    
    def update_presence_status(self, employee_id: int, position: Tuple[int, int],
                             confidence: float, method: str, face_angle: str, workspace_id: int):
        current_time = get_bishkek_time()
        
        new_status = "away"
        if workspace_id and self.workspace_manager.check_person_in_workspace(position, workspace_id):
            new_status = "present"
        
        previous_data = self.presence_tracker.get(employee_id)
        
        if not previous_data:
            crud.create_presence_log(
                self.db, employee_id, new_status,
                int(position[0]), int(position[1]), float(confidence), method, face_angle
            )
            
            self.presence_tracker[employee_id] = {
                "last_seen": current_time,
                "status": new_status,
                "stable_since": current_time,
                "pending_status": None
            }
            return
        
        previous_status = previous_data["status"]
        stable_since = previous_data.get("stable_since", current_time)
        pending_status = previous_data.get("pending_status")
        
        previous_data["last_seen"] = current_time
        
        if new_status != previous_status:
            if pending_status != new_status:
                previous_data["pending_status"] = new_status
                previous_data["stable_since"] = current_time
            else:
                time_in_new_status = (current_time - stable_since).total_seconds()
                
                if time_in_new_status >= self.status_stability_threshold:
                    crud.create_presence_log(
                        self.db, employee_id, new_status,
                        int(position[0]), int(position[1]), float(confidence), method, face_angle
                    )
                    
                    previous_data["status"] = new_status
                    previous_data["pending_status"] = None
                    previous_data["stable_since"] = current_time
        else:
            if pending_status is not None:
                previous_data["pending_status"] = None
                previous_data["stable_since"] = current_time
    
    def check_absence(self):
        current_time = get_bishkek_time()
        absent_employees = []
        
        for emp_id, data in list(self.presence_tracker.items()):
            time_diff = (current_time - data["last_seen"]).total_seconds()
            
            if time_diff > self.absence_threshold and data["status"] != "absent":
                absent_employees.append(emp_id)
        
        for emp_id in absent_employees:
            crud.create_presence_log(
                self.db, emp_id, "absent",
                None, None, None, "timeout"
            )
            del self.presence_tracker[emp_id]
    
    def draw_overlays(self, frame: np.ndarray, detected_people: List[Dict]) -> np.ndarray:
        overlay_frame = frame.copy()
        
        for workspace_id, workspace in self.workspace_manager.workspaces.items():
            x, y = workspace.bbox_x, workspace.bbox_y
            w, h = workspace.bbox_width, workspace.bbox_height
            
            overlay = overlay_frame.copy()
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 255), -1)
            cv2.addWeighted(overlay, 0.1, overlay_frame, 0.9, 0, overlay_frame)
            
            cv2.rectangle(overlay_frame, (x, y), (x + w, y + h), (0, 255, 255), 1)
            cv2.putText(overlay_frame, workspace.name, (x + 5, y + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        
        for person in detected_people:
            center = person.get("center")
            workspace_id = person.get("workspace_id")
            
            if not workspace_id or not center:
                continue
                
            in_workspace = self.workspace_manager.check_person_in_workspace(center, workspace_id)
            
            if not in_workspace:
                continue
            
            bbox = person.get("bbox")
            name = person.get("employee_name", "???")
            emp_id = person.get("employee_id", "?")
            confidence = person.get("confidence", 0)
            
            color = (0, 255, 0)
            
            if bbox:
                cv2.rectangle(overlay_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            
            if bbox and name:
                label = f"{name} ({emp_id})"
                conf_text = f"{int(confidence * 100)}%"
                
                name_x = bbox[0]
                name_y = max(bbox[1] - 40, 30)
                
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                font_thickness = 1
                
                (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
                cv2.rectangle(overlay_frame, (name_x, name_y - text_h - 5),
                            (name_x + text_w + 10, name_y + 5), (0, 0, 0), -1)
                
                cv2.putText(overlay_frame, label, (name_x + 5, name_y),
                           font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)
                
                cv2.putText(overlay_frame, conf_text, (name_x + 5, name_y + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA)
        
        return overlay_frame
    
    def run(self):
        if not self.connect_camera():
            return
        
        if not self.recognizer.load_models():
            return
        
        self.db = SessionLocal()
        self.recognizer.load_known_employees(self.db)
        self.workspace_manager.load_workspaces(self.db)
        
        self.is_running = True
        
        last_detected = []
        last_detection_time = 0
        
        try:
            while self.is_running:
                ret, frame = self.cap.read()
                
                if not ret:
                    time.sleep(0.1)
                    continue
                
                self.frame_counter += 1
                should_process = self.frame_counter % self.frame_skip == 0
                
                current_time = time.time()
                need_check = (current_time - self.last_check) >= self.check_interval
                
                if should_process or need_check:
                    if need_check:
                        self.last_check = current_time
                    
                    detected_people = self.recognizer.recognize_person(frame, force_check=need_check)
                    
                    for person in detected_people:
                        self.update_presence_status(
                            person["employee_id"],
                            person["center"],
                            person["confidence"],
                            person["method"],
                            person.get("face_angle"),
                            person.get("workspace_id")
                        )
                    
                    self.check_absence()
                    
                    last_detected = detected_people
                    last_detection_time = time.time()
                
                display_frame = frame.copy()
                if time.time() - last_detection_time < 5:
                    display_frame = self.draw_overlays(display_frame, last_detected)
                else:
                    display_frame = self.draw_overlays(display_frame, [])
                
                with self.frame_lock:
                    self.video_frame = display_frame
                
                time.sleep(0.03)
        
        except KeyboardInterrupt:
            pass
        except Exception as e:
            logger.error(f"❌ Критическая ошибка: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.stop()
            self.db.close()
    
    def start(self):
        if not self.is_running:
            thread = threading.Thread(target=self.run, daemon=True)
            thread.start()
    
    def stop(self):
        self.is_running = False
        
        if self.cap:
            self.cap.release()
        
        cv2.destroyAllWindows()


def create_imou_processor():
    """Создать процессор для Imou"""
    try:
        from app.imou_camera import ImouCamera
        
        imou = ImouCamera()
        cap = imou.get_video_capture(quality="SD")
        
        if cap is not None and cap.isOpened():
            processor = PresenceCameraProcessor(camera_source=cap)
            return processor
        else:
            return PresenceCameraProcessor(camera_source="0")
    except Exception as e:
        logger.error(f"❌ Ошибка Imou: {e}")
        return PresenceCameraProcessor(camera_source="0")