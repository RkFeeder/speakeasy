from pathlib import Path
from urllib.request import urlretrieve


url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
target = Path("assets/models/face_landmarker.task")
target.parent.mkdir(parents=True, exist_ok=True)
urlretrieve(url, target)
print(target)
