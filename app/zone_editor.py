import cv2
import numpy as np
from typing import List, Tuple, Optional
import json


class ZoneEditor:
   """Редактор зон с интерактивным созданием полигонов"""
  
   def __init__(self):
       self.points = []
       self.current_zone = None
       self.drawing = False
       self.image = None
      
   def start_drawing(self, frame: np.ndarray):
       """Начать создание новой зоны"""
       self.points = []
       self.drawing = True
       self.image = frame.copy()
      
   def add_point(self, x: int, y: int):
       """Добавить точку к полигону"""
       if self.drawing:
           self.points.append((x, y))
          
   def finish_drawing(self) -> Optional[List[dict]]:
       """Завершить создание зоны"""
       if len(self.points) >= 3 and self.drawing:
           self.drawing = False
           coordinates = [{"x": p[0], "y": p[1]} for p in self.points]
           return coordinates
       return None
      
   def cancel_drawing(self):
       """Отменить создание зоны"""
       self.points = []
       self.drawing = False
      
   def draw_current_zone(self, frame: np.ndarray) -> np.ndarray:
       """Отрисовать текущую зону на кадре"""
       if self.drawing and len(self.points) > 0:
           for point in self.points:
               cv2.circle(frame, point, 5, (0, 255, 0), -1)
              
           if len(self.points) > 1:
               for i in range(len(self.points) - 1):
                   cv2.line(frame, self.points[i], self.points[i+1], (0, 255, 0), 2)
                  
           if len(self.points) > 0:
               cv2.circle(frame, self.points[-1], 8, (255, 0, 0), -1)
              
       return frame
  
   def draw_existing_zones(self, frame: np.ndarray, zones_data: List[dict]) -> np.ndarray:
       """Отрисовать существующие зоны"""
       for zone in zones_data:
           if zone.get('coordinates'):
               coords = zone['coordinates']
               if isinstance(coords, str):
                   coords = json.loads(coords)
                  
               points = np.array([(p['x'], p['y']) for p in coords], dtype=np.int32)
              
               overlay = frame.copy()
               cv2.fillPoly(overlay, [points], (0, 255, 0))
               cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
              
               cv2.polylines(frame, [points], True, (0, 255, 0), 2)
              
               if len(points) > 0:
                   centroid = np.mean(points, axis=0).astype(int)
                   cv2.putText(frame, zone['name'],
                             (centroid[0], centroid[1]),
                             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
      
       return frame