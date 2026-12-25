import os

from config.env import load_dotenv

load_dotenv()

DOMAIN = "intersvyaz"
BASE_URL = "https://api.is74.ru"
BASE_URL_CAM = "https://cams.is74.ru"
USERNAME = os.getenv("INTERSVYAZ_USERNAME", "")
PASSWORD = os.getenv("INTERSVYAZ_PASSWORD", "")
BASE_DATA_DIR = os.getenv("INTERSVYAZ_DATA_DIR", "data")
RELAYS_FILE = "relays.json"
TOKEN_FILE = "token.json"
CAMERAS_UUID_FILE = "important_cameras.txt"
RAW_GROUPS_FILE = "raw_groups_ids.json"
GROUP_CAMERAS_FILE = "group_cameras.json"
CAPTURE_DIR = "captures"
PERSON_DIR = "persons"
MODEL_NAME = os.getenv("INTERSVYAZ_MODEL_NAME", "antelopev2")
USE_REALTIME_HLS = os.getenv("INTERSVYAZ_REALTIME_HLS", "1").lower() not in (
    "0",
    "false",
    "no",
    "off",
)
USE_MSE_STREAM = os.getenv("INTERSVYAZ_USE_MSE", "1").lower() not in (
    "0",
    "false",
    "no",
    "off",
)
MSE_STREAM_QUALITY = os.getenv("INTERSVYAZ_MSE_QUALITY", "main")
CAMERA_RELAY_MAP_FILE = os.getenv(
    "INTERSVYAZ_CAMERA_RELAY_MAP_FILE", "camera_relay_map.json"
)
EXTRA_CAMERA_GROUP_IDS = [
    group_id.strip()
    for group_id in os.getenv("INTERSVYAZ_EXTRA_CAMERA_GROUPS", "1423").split(",")
    if group_id.strip()
]
DET_SIZE = int(os.getenv("INTERSVYAZ_DET_SIZE", "320"))
CTX_ID = int(
    os.getenv("INTERSVYAZ_CTX_ID", "0")
)  # >=0 — номер GPU (0 — первый), <0 — CPU
ACTION_COOLDOWN = float(os.getenv("INTERSVYAZ_ACTION_COOLDOWN", "5.0"))
CONFIRM_FRAMES = int(os.getenv("INTERSVYAZ_CONFIRM_FRAMES", "3"))
CONFIRM_WINDOW = int(os.getenv("INTERSVYAZ_CONFIRM_WINDOW", "5"))
FACE_SIMILARITY_THRESHOLD = float(os.getenv("INTERSVYAZ_FACE_THRESHOLD", "0.65"))
RETRIES = int(os.getenv("INTERSVYAZ_RETRIES", "3"))
PROCESS_FPS = int(os.getenv("INTERSVYAZ_PROCESS_FPS", "10"))
FRAME_READ_TIMEOUT = float(os.getenv("INTERSVYAZ_FRAME_TIMEOUT", "15.0"))
RECONNECT_DELAY = float(os.getenv("INTERSVYAZ_RECONNECT_DELAY", "5.0"))
MIN_FACE_SIZE = int(os.getenv("INTERSVYAZ_MIN_FACE_SIZE", "40"))
MIN_DET_SCORE = float(os.getenv("INTERSVYAZ_MIN_DET_SCORE", "0.6"))
CAPTURE_RETENTION_DAYS = int(os.getenv("INTERSVYAZ_CAPTURE_RETENTION_DAYS", "30"))
