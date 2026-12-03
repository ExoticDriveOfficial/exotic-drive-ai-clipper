
import os
from datetime import datetime, date, time, timedelta
from zoneinfo import ZoneInfo

LOCAL_ZONE = ZoneInfo("Asia/Jakarta")
import json
import math
import shutil
import subprocess
import tempfile
import zipfile
import requests
import streamlit as st
import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageChops, ImageStat
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
SCOPES = ["https://www.googleapis.com/auth/drive.file"]
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
import streamlit.components.v1 as components


# =====================================================
# EXOTIC DRIVE AI 2.0
# Direct Google Drive Resumable Upload
# =====================================================

st.set_page_config(
    page_title="EXOTIC DRIVE AI",
    page_icon="🏁",
    layout="wide"
)

BASE = Path(__file__).parent
WORK = BASE / "work"
OUT = BASE / "outputs"
# =====================================================
# YOLO NANO ONNX MODEL
# =====================================================

MODEL_DIR = BASE / "models"
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "yolov8n.onnx"

MODEL_URL = (
    "https://huggingface.co/Kalray/yolov8/"
    "resolve/main/yolov8n.onnx"
)

def get_yolo_session():

    import onnxruntime as ort

    # Download model jika belum tersedia
    if not MODEL_PATH.exists():

        MODEL_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        response = requests.get(
            MODEL_URL,
            stream=True,
            timeout=(30, 300)
        )

        response.raise_for_status()

        with open(MODEL_PATH, "wb") as file:
            for chunk in response.iter_content(
                chunk_size=1024 * 1024
            ):
                if chunk:
                    file.write(chunk)

    # Pastikan file model tidak kosong
    if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size == 0:
        raise RuntimeError(
            "File model YOLO kosong atau gagal diunduh."
        )

    # Muat model menggunakan CPU
    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )

    return session

def detect_vehicles_yolo(frame, session, confidence=0.35):

    import cv2
    import numpy as np

    height, width = frame.shape[:2]

    # Resize dan normalisasi gambar
    image = cv2.resize(
        frame,
        (640, 640)
    )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = image.astype(
        np.float32
    ) / 255.0

    image = np.transpose(
        image,
        (2, 0, 1)
    )

    image = np.expand_dims(
        image,
        axis=0
    )

    # Jalankan YOLO
    input_name = session.get_inputs()[0].name

    output = session.run(
        None,
        {input_name: image}
    )[0]

    predictions = output[0].T

    detections = []

    # COCO class:
    # 2 = car
    # 5 = bus
    # 7 = truck
    vehicle_classes = [2, 5, 7]

    for prediction in predictions:

        scores = prediction[4:]

        class_id = int(
            np.argmax(scores)
        )

        score = float(
            scores[class_id]
        )

        if class_id not in vehicle_classes:
            continue

        if score < confidence:
            continue

        cx, cy, bw, bh = prediction[:4]

        x1 = int((cx - bw / 2) * width / 640)
        y1 = int((cy - bh / 2) * height / 640)
        x2 = int((cx + bw / 2) * width / 640)
        y2 = int((cy + bh / 2) * height / 640)

        x1 = max(0, min(width, x1))
        y1 = max(0, min(height, y1))
        x2 = max(0, min(width, x2))
        y2 = max(0, min(height, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "class_id": class_id,
            "class_name": {
                2: "car",
                5: "bus",
                7: "truck"
            }[class_id],
            "confidence": score,
            "box": [x1, y1, x2, y2],
            "center": [
                (x1 + x2) // 2,
                (y1 + y2) // 2
            ]
        })

    return detections

def test_vehicle_detection(
    video_path,
    session,
    sample_interval=2,
    max_frames=20
):

    import cv2

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            "Video tidak dapat dibuka untuk pengujian YOLO."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        cap.release()
        raise RuntimeError("FPS video tidak valid.")

    frame_step = max(
        1,
        int(fps * sample_interval)
    )

    results = []
    frame_number = 0
    sampled = 0

    try:
        while sampled < max_frames:

            success, frame = cap.read()

            if not success:
                break

            if frame_number % frame_step == 0:

                detections = detect_vehicles_yolo(
                    frame,
                    session,
                    confidence=0.35
                )

                results.append({
                    "time": round(
                        frame_number / fps, 2
                    ),
                    "vehicles": detections
                })

                sampled += 1

            frame_number += 1

    finally:
        cap.release()

    total = sum(
        len(item["vehicles"])
        for item in results
    )

    return {
        "frames_checked": sampled,
        "total_detections": total,
        "results": results
    }

# =====================================================
# GOOGLE DRIVE CONNECTION
# =====================================================

def get_drive():

    if "google_drive" not in st.secrets:
        raise RuntimeError(
            "Google Drive Secrets belum diatur."
        )

    raw = st.secrets["google_drive"]["token_json"]
    info = json.loads(raw)

    creds = Credentials.from_authorized_user_info(
        info,
        scopes=SCOPES
    )

    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())

        except Exception as error:
            raise RuntimeError(
                "Refresh Token Google Drive sudah kedaluwarsa "
                "atau dicabut. Hubungkan ulang Google Drive "
                "dan simpan Refresh Token baru di Streamlit Secrets."
            ) from error

    if not creds.valid:
        raise RuntimeError(
            "Token Google Drive tidak valid. "
            "Silakan hubungkan ulang Google Drive."
        )

    service = build(
        "drive",
        "v3",
        credentials=creds,
        cache_discovery=False
    )

    return service, creds


def get_folder(service):

    folder_name = "EXOTIC DRIVE AI UPLOADS"

    query = (
        "name = '" + folder_name + "' "
        "and mimeType = 'application/vnd.google-apps.folder' "
        "and trashed = false"
    )

    results = service.files().list(
        q=query,
        spaces="drive",
        fields="files(id, name)",
        pageSize=10
    ).execute()

    folders = results.get("files", [])

    if folders:
        return folders[0]["id"]

    folder_metadata = {
        "name": folder_name,
        "mimeType": "application/vnd.google-apps.folder"
    }

    folder = service.files().create(
        body=folder_metadata,
        fields="id"
    ).execute()

    return folder["id"]

# =====================================================
# FACEBOOK PAGE CONNECTION & REELS PUBLISHING
# =====================================================

def get_facebook_config():
    if "facebook" not in st.secrets:
        raise RuntimeError(
            "Facebook Secrets belum ditemukan."
        )

    config = st.secrets["facebook"]

    page_id = str(config.get("page_id", "")).strip()
    page_token = str(
        config.get("page_access_token", "")
    ).strip()
    version = str(
        config.get("graph_api_version", "v27.0")
    ).strip()

    if not page_id or not page_token:
        raise RuntimeError(
            "Page ID atau Page Access Token belum diatur."
        )

    return page_id, page_token, version


def facebook_request_check(response, action):
    try:
        data = response.json()
    except Exception:
        raise RuntimeError(
            action + ": respons Facebook tidak dapat dibaca."
        )

    if not response.ok or "error" in data:
        error = data.get("error", {})
        message = error.get(
            "message",
            response.text[:1000]
        )
        raise RuntimeError(
            action + " gagal: " + str(message)
        )

    return data


def test_facebook_connection():
    page_id, token, version = get_facebook_config()

    url = (
        f"https://graph.facebook.com/"
        f"{version}/{page_id}"
    )

    response = requests.get(
        url,
        params={
            "fields": "id,name",
            "access_token": token
        },
        timeout=30
    )

    return facebook_request_check(
        response,
        "Pemeriksaan Facebook"
    )

def publish_facebook_reel(
    video_path,
    caption,
    scheduled_time=None
):
    page_id, token, version = get_facebook_config()

    video_path = Path(video_path)

    if not video_path.exists():
        raise RuntimeError("File Reels tidak ditemukan.")

    file_size = video_path.stat().st_size

    if file_size <= 0:
        raise RuntimeError("File Reels kosong.")

    endpoint = (
        f"https://graph.facebook.com/"
        f"{version}/{page_id}/video_reels"
    )

    # START
    start_response = requests.post(
        endpoint,
        data={
            "upload_phase": "START",
            "access_token": token
        },
        timeout=60
    )

    start_data = facebook_request_check(
        start_response,
        "Memulai upload Reels"
    )

    video_id = start_data.get("video_id")
    upload_url = start_data.get("upload_url")

    if not video_id or not upload_url:
        raise RuntimeError(
            "Facebook tidak memberikan video_id atau upload_url."
        )

    # UPLOAD VIDEO
    headers = {
        "Authorization": "OAuth " + token,
        "offset": "0",
        "file_size": str(file_size),
        "Content-Type": "application/octet-stream"
    }

    with open(video_path, "rb") as video_file:
        upload_response = requests.post(
            upload_url,
            headers=headers,
            data=video_file,
            timeout=(60, 900)
        )

    upload_data = facebook_request_check(
        upload_response,
        "Mengunggah video"
    )

    if upload_data.get("success") is False:
        raise RuntimeError("Upload video gagal.")

    # FINISH: publish now or schedule
    finish_data = {
        "upload_phase": "FINISH",
        "video_id": video_id,
        "description": caption,
        "access_token": token
    }

    if scheduled_time is not None:
        if scheduled_time.tzinfo is None:
            raise RuntimeError(
                "Waktu jadwal harus memiliki zona waktu."
            )

        finish_data["video_state"] = "SCHEDULED"
        finish_data["scheduled_publish_time"] = int(
            scheduled_time.timestamp()
        )
    else:
        finish_data["video_state"] = "PUBLISHED"

    finish_response = requests.post(
        endpoint,
        data=finish_data,
        timeout=120
    )

    finish_result = facebook_request_check(
        finish_response,
        "Menyelesaikan publikasi Reels"
    )

    if finish_result.get("success") is not True:
        raise RuntimeError(
            "Facebook belum mengonfirmasi proses: "
            + str(finish_result)
        )

    return {
        "success": True,
        "video_id": video_id,
        "post_id": finish_result.get("post_id"),
        "scheduled_time": (
            scheduled_time.isoformat()
            if scheduled_time else None
        )
    }

# =====================================================
# CREATE RESUMABLE UPLOAD SESSION
# =====================================================


def create_upload_session(
    creds,
    folder_id,
    filename,
    mime_type
):

    url = (
        "https://www.google.com/upload/drive/v3/files"
        "?uploadType=resumable"
        "&fields=id,name,size,mimeType,webViewLink"
    )

    metadata = {
        "name": Path(filename).name,
        "mimeType": mime_type,
        "parents": [folder_id]
    }

    headers = {
        "Authorization": "Bearer " + creds.token,
        "Content-Type": "application/json; charset=UTF-8",
        "X-Upload-Content-Type": mime_type,
        "Origin": "https://exotic-drive-official.streamlit.app"
    }

    response = requests.post(
        url,
        headers=headers,
        json=metadata,
        timeout=60
    )

    if response.status_code not in (200, 201):
        raise RuntimeError(
            "Gagal membuat sesi upload: "
            + response.text[:1000]
        )

    upload_url = response.headers.get("Location")

    if not upload_url:
        raise RuntimeError(
            "Google tidak memberikan alamat upload."
        )

    return upload_url


# =====================================================
# BROWSER DIRECT UPLOAD
# =====================================================

def upload_widget(upload_url):

    safe_url = json.dumps(upload_url)

    html = """
    <!DOCTYPE html>
    <html>
    <head>
    <style>
    body {
        font-family: Arial, sans-serif;
        background: transparent;
        color: inherit;
    }

    .panel {
        border: 1px solid #777;
        border-radius: 12px;
        padding: 16px;
    }

    button {
        background: #16834a;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 20px;
        margin-top: 12px;
        cursor: pointer;
        font-weight: bold;
    }

    progress {
        width: 100%;
        height: 18px;
        margin-top: 15px;
    }

    #status {
        margin-top: 12px;
        font-size: 14px;
        overflow-wrap: anywhere;
    }
    </style>
    </head>

    <body>

    <div class="panel">

        <h3>🏁 EXOTIC DRIVE VIDEO UPLOAD</h3>

        <p>
        Pilih video dari HP atau komputer.
        Video akan dikirim langsung ke Google Drive
        secara bertahap.
        </p>

        <input
            type="file"
            id="file"
            accept="video/mp4,video/quicktime,video/x-m4v,video/x-matroska"
        />

        <br>

        <button id="upload">
            MULAI UPLOAD
        </button>

        <progress
            id="progress"
            value="0"
            max="100"
        ></progress>

        <div id="status">
            Menunggu video...
        </div>

    </div>

    <script>

    const uploadURL = """ + safe_url + """;

    const input = document.getElementById("file");
    const button = document.getElementById("upload");
    const progress = document.getElementById("progress");
    const status = document.getElementById("status");

    const CHUNK = 8 * 1024 * 1024;

    button.onclick = async function() {

        const file = input.files[0];

        if (!file) {
            status.innerText = "Pilih video terlebih dahulu.";
            return;
        }

        if (!file.type.startsWith("video/")) {
            status.innerText = "File harus berupa video.";
            return;
        }

        button.disabled = true;

        let start = 0;

        try {

            while (start < file.size) {

                const end = Math.min(
                    start + CHUNK,
                    file.size
                );

                const chunk = file.slice(start, end);

                status.innerText =
                    "Mengunggah " +
                    (start / 1024 / 1024).toFixed(1) +
                    " MB dari " +
                    (file.size / 1024 / 1024).toFixed(1) +
                    " MB";

                const response = await fetch(
                    uploadURL,
                    {
                        method: "PUT",

                        headers: {
                            "Content-Type": file.type,
                            "Content-Range":
                                "bytes " +
                                start +
                                "-" +
                                (end - 1) +
                                "/" +
                                file.size
                        },

                        body: chunk
                    }
                );

                if (
                    response.status === 200 ||
                    response.status === 201
                ) {

                    const data = await response.json();

                    progress.value = 100;

                    status.innerText =
                        "UPLOAD BERHASIL! " +
                        data.name +
                        " | ID: " +
                        data.id;

                    button.disabled = false;
                    return;
                }

                if (response.status !== 308) {

                    const errorText =
                        await response.text();

                    throw new Error(
                        "Google Drive: " +
                        response.status +
                        " " +
                        errorText
                    );
                }

                start = end;

                progress.value =
                    (start / file.size) * 100;
            }

        } catch (error) {

            status.innerText =
                "UPLOAD GAGAL: " + error.message;

        }

        button.disabled = false;
    };

    </script>

    </body>
    </html>
    """

    components.html(
        html,
        height=310,
        scrolling=True
    )


# =====================================================
# GOOGLE DRIVE FILE LIST
# =====================================================

def list_videos(service, folder_id):

    result = service.files().list(
        q=(
            "'" + folder_id + "' in parents "
            "and trashed=false"
        ),
        fields="files(id,name,size,mimeType,createdTime)",
        pageSize=100,
        orderBy="createdTime desc"
    ).execute()

    return [
        f for f in result.get("files", [])
        if f.get("mimeType", "").startswith("video/")
    ]


# =====================================================
# DOWNLOAD FROM GOOGLE DRIVE TO SERVER DISK
# =====================================================


def analyze_video(video, duration, clip_seconds=20, max_results=8):

    SAMPLE_INTERVAL = 2
    FRAME_WIDTH = 128
    FRAME_HEIGHT = 72
    FRAME_BYTES = FRAME_WIDTH * FRAME_HEIGHT

    process = None
    previous = None

    try:
        command = [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel", "error",
            "-threads", "1",
            "-filter_threads", "1",
            "-i", str(video),
            "-t", str(duration),
            "-an",
            "-sn",
            "-dn",
            "-vf",
            f"fps=1/{SAMPLE_INTERVAL},"
            f"scale={FRAME_WIDTH}:{FRAME_HEIGHT}:flags=bilinear,"
            "format=gray",
            "-threads", "1",
            "-f", "rawvideo",
            "-pix_fmt", "gray",
            "pipe:1"
        ]

        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=FRAME_BYTES * 4
        )

        motion_values = []

        while True:

            buffer = bytearray()

            while len(buffer) < FRAME_BYTES:

                chunk = process.stdout.read(
                    FRAME_BYTES - len(buffer)
                )

                if not chunk:
                    break

                buffer.extend(chunk)

            if len(buffer) != FRAME_BYTES:
                break

            image = Image.frombytes(
                "L",
                (FRAME_WIDTH, FRAME_HEIGHT),
                bytes(buffer)
            )

            index = len(motion_values)
            timestamp = index * SAMPLE_INTERVAL

            if previous is None:
                motion = 0.0
            else:
                difference = ImageChops.difference(
                    previous,
                    image
                )

                motion = (
                    ImageStat.Stat(difference).mean[0] / 255.0
                )

                difference.close()

            motion_values.append({
                "time": float(timestamp),
                "motion": motion
            })

            if previous is not None:
                previous.close()

            previous = image

        process.stdout.close()
        return_code = process.wait()
        process = None

        if return_code != 0:
            raise RuntimeError(
                "FFmpeg gagal membaca video. "
                "Periksa format dan kondisi file."
            )

        if previous is not None:
            previous.close()
            previous = None

        if len(motion_values) < 2:
            raise RuntimeError(
                "Frame video tidak dapat dibaca."
            )

        length = max(
            5,
            min(
                int(clip_seconds),
                int(math.ceil(duration))
            )
        )

        max_start = max(
            0,
            int(duration) - length
        )

        step = max(5, length // 4)

        # Prefix sum untuk mempercepat perhitungan rata-rata.
        prefix = [0.0]

        for item in motion_values:
            prefix.append(
                prefix[-1] + item["motion"]
            )

        candidates = []

        for start in range(0, max_start + 1, step):

            end = min(
                duration,
                start + length
            )

            first_index = max(
                0,
                int(start // SAMPLE_INTERVAL)
            )

            last_index = min(
                len(motion_values),
                int(end // SAMPLE_INTERVAL) + 1
            )

            if last_index <= first_index:
                continue

            count = last_index - first_index

            average_motion = (
                prefix[last_index] - prefix[first_index]
            ) / count

            peak_motion = max(
                item["motion"]
                for item in motion_values[
                    first_index:last_index
                ]
            )

            activity = (
                0.80 * average_motion
                + 0.20 * peak_motion
            )

            candidates.append({
                "activity": activity,
                "average_motion": average_motion,
                "peak_motion": peak_motion,
                "start": float(start),
                "end": float(end)
            })

        candidates.sort(
            key=lambda item: item["activity"],
            reverse=True
        )

        selected = []

        for candidate in candidates:

            start_time = candidate["start"]
            end_time = candidate["end"]

            if all(
                end_time <= item["start"]
                or start_time >= item["end"]
                for item in selected
            ):
                selected.append(candidate)

            if len(selected) >= max(
                1, int(max_results)
            ):
                break

        results = []

        for item in selected:

            activity_score = round(
                100 * (
                    1 - math.exp(-5 * item["activity"])
                )
            )

            activity_score = max(
                0,
                min(100, activity_score)
            )

            results.append({
                "start": item["start"],
                "end": item["end"],
                "score": activity_score,
                "average_motion": round(
                    item["average_motion"], 4
                ),
                "peak_motion": round(
                    item["peak_motion"], 4
                ),
                "reason": (
                    "Skor berdasarkan intensitas perubahan "
                    "visual dan gerakan dalam video."
                )
            })

        return results

    finally:

        if previous is not None:
            previous.close()

        if process is not None:

            if process.poll() is None:
                process.kill()

            process.wait()

            if process.stdout:
                process.stdout.close()

def run_command(command, timeout=None):

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout
        )

        if result.returncode != 0:
            error_message = (
                result.stderr[-2000:]
                if result.stderr
                else "Tidak ada detail error dari FFmpeg."
            )

            raise RuntimeError(
                "Proses FFmpeg gagal: " + error_message
            )

        return result

    except subprocess.TimeoutExpired:
        raise RuntimeError(
            "Proses FFmpeg melewati batas waktu."
        )

    except FileNotFoundError:
        raise RuntimeError(
            "FFmpeg tidak ditemukan di server."
        )

def probe_duration(video_path):

    video_path = Path(video_path)

    if not video_path.exists():
        raise RuntimeError(
            "File video tidak ditemukan."
        )

    command = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path)
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=60
    )

    if result.returncode != 0:
        raise RuntimeError(
            "FFprobe gagal membaca durasi video: "
            + result.stderr[-1000:]
        )

    try:
        duration = float(result.stdout.strip())
    except (ValueError, TypeError):
        raise RuntimeError(
            "Durasi video tidak valid."
        )

    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError(
            "Durasi video tidak valid atau kosong."
        )

    return duration

def download_drive_file(service, file_id, destination):

    from googleapiclient.http import MediaIoBaseDownload

    destination = Path(destination)
    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    request = service.files().get_media(
        fileId=file_id
    )

    try:
        with open(destination, "wb") as file_handle:

            downloader = MediaIoBaseDownload(
                file_handle,
                request,
                chunksize=8 * 1024 * 1024
            )

            done = False

            while not done:
                status, done = downloader.next_chunk()

        if not destination.exists():
            raise RuntimeError(
                "File video tidak berhasil dibuat."
            )

        if destination.stat().st_size <= 0:
            raise RuntimeError(
                "File video hasil download kosong."
            )

        return destination

    except Exception:
        if destination.exists():
            destination.unlink()
        raise


# =====================================================
# UNIQUE CAPTIONS FOR EACH REEL
# =====================================================

def make_reel_caption(clip_index, activity_score, video_name):
    """
    Membuat caption berbeda untuk setiap klip.
    Caption bersifat generik karena analisis gratis saat ini
    mengukur gerakan visual, bukan memahami objek/aksi secara semantik.
    """
    captions = [
        (
            "When the dirt flies, the adrenaline takes over! "
            "Which moment was your favorite? 🏁🔥",
            "#TrophyTruck #OffRoadAction #DirtFlying"
        ),
        (
            "Full throttle, raw power, and pure off-road excitement! "
            "Would you ride along? 🚙💨",
            "#OffRoadRacing #TruckAction #FullThrottle"
        ),
        (
            "This is what unstoppable off-road energy looks like! "
            "Turn up the volume and enjoy the ride! 🔥",
            "#OffRoadLife #RaceTruck #AdrenalineRush"
        ),
        (
            "Big tires. Wild terrain. Nothing but serious action! "
            "Who else loves this? 🤘",
            "#BigTires #OffRoadAdventure #TruckLife"
        ),
        (
            "The terrain is tough, but the action is even tougher! "
            "Rate this run from 1 to 10! 🏁",
            "#DesertRacing #OffRoadFans #Motorsports"
        ),
        (
            "A little dirt, a lot of horsepower, and endless excitement! "
            "Share this with an off-road fan! 💥",
            "#Horsepower #TrophyTruckRacing #OffRoadCommunity"
        ),
        (
            "No smooth roads needed when the adventure is this good! "
            "Would you take on this course? 🌵",
            "#RoughTerrain #DesertTruck #AdventureRacing"
        ),
        (
            "The kind of off-road action that keeps you watching! "
            "Stay until the end! 👀🔥",
            "#ActionReplay #OffRoadVideo #RaceDay"
        ),
        (
            "Power meets dirt in this wild off-road moment! "
            "Drop a 🏁 if you want more! 🚀",
            "#OffRoadPower #TruckRacing #DirtAction"
        ),
        (
            "Real machines. Rugged terrain. Unforgettable moments! "
            "Which truck would you choose? 🛻",
            "#MonsterTruck #OffRoadWorld #MotorsportFans"
        ),
        (
            "Every second brings another dose of off-road adrenaline! "
            "Follow for more action! 🔥🏁",
            "#AdrenalineJunkies #OffRoadClips #RacingAction"
        ),
        (
            "Built for the rough stuff and made for moments like this! "
            "Let us know what you think! 💪",
            "#BuiltForOffRoad #TrophyTrucks #ExtremeTerrain"
        ),
    ]

    # Seed berdasarkan nama video supaya variasi tetap konsisten
    # ketika dashboard dirender ulang.
    seed = sum(ord(char) for char in str(video_name))
    choice = (seed + int(clip_index)) % len(captions)
    caption, hashtags = captions[choice]

    score_line = (
        "High-activity moment!" if activity_score >= 90
        else "A strong off-road moment!" if activity_score >= 75
        else "A great off-road moment!"
    )

    return f"{caption}\n\n{score_line}\n\n#ExoticDrive {hashtags}"


# =====================================================
# WATERMARK
# =====================================================

def create_watermark(path):

    image = Image.new(
        "RGBA",
        (900, 110),
        (0, 0, 0, 0)
    )

    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype(
            "DejaVuSans-Bold.ttf",
            48
        )
    except Exception:
        font = ImageFont.load_default()

    draw.text(
        (18, 15),
        "EXOTIC DRIVE",
        font=font,
        fill=(255, 255, 255, 225),
        stroke_width=2,
        stroke_fill=(0, 0, 0, 180)
    )

    image.save(path)


# =====================================================
# RENDER VERTICAL REELS
# =====================================================


def render_reel(
    source,
    start,
    end,
    destination,
    watermark=True
):
    duration = max(0.1, float(end) - float(start))

    command = [
        "ffmpeg",
        "-y",
        "-threads", "2",
        "-filter_threads", "1",
        "-ss", str(start),
        "-i", str(source),
        "-t", str(duration)
    ]

    # Scaling lebih ringan untuk menghemat CPU
    video_filter = (
        "setpts=PTS-STARTPTS,"
        "scale=1080:1920:"
        "force_original_aspect_ratio=increase:"
        "flags=bilinear,"
        "crop=1080:1920,"
        "setsar=1"
    )

    if watermark:
        watermark_path = WORK / "watermark.png"

        # Buat watermark hanya jika belum tersedia
        if not watermark_path.exists():
            create_watermark(watermark_path)

        command += [
            "-i", str(watermark_path),
            "-filter_complex",
            f"[0:v]{video_filter}[v];"
            "[v][1:v]overlay=40:40[vout]",
            "-map", "[vout]",
            "-map", "0:a?",
            "-af",
            "asetpts=PTS-STARTPTS"
        ]

    else:
        command += [
            "-vf", video_filter,
            "-map", "0:v:0",
            "-map", "0:a?",
            "-af",
            "asetpts=PTS-STARTPTS"
        ]

    command += [
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "23",
        "-threads", "2",
        "-c:a", "aac",
        "-b:a", "128k",
        "-pix_fmt", "yuv420p",
        "-t", str(duration),
        "-movflags", "+faststart",
        str(destination)
    ]

    run_command(command)


# =====================================================
# MAIN DASHBOARD
# =====================================================

st.title("🏁 EXOTIC DRIVE AI")

st.caption(
    "Direct Google Drive Upload • Free Auto Cut "
    "• Hook Finder • Reels 9:16"
)

try:

    service, credentials = get_drive()
    folder_id = get_folder(service)

    st.success(
        "Google Drive berhasil terhubung."
    )

except Exception as error:

    st.error(
        "Koneksi Google Drive gagal: "
        + str(error)
    )

    st.stop()


# =====================================================
# FACEBOOK CONNECTION TEST
# =====================================================

st.divider()
st.subheader("📘 Koneksi Facebook Exotic Drive")

if st.button(
    "🔍 TEST KONEKSI FACEBOOK",
    use_container_width=True
):
    try:
        with st.spinner("Memeriksa koneksi Facebook..."):
            page_info = test_facebook_connection()

        st.success(
            "KONEKSI FACEBOOK BERHASIL!"
        )

        st.write("Nama Page:", page_info.get("name"))
        st.write("Page ID:", page_info.get("id"))

    except Exception as error:
        st.error(
            "Koneksi Facebook gagal: " + str(error)
        )

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.header("⚙️ Pengaturan")

    clip_seconds = st.slider(
        "Durasi Reels",
        10,
        30,
        20
    )

    add_watermark = st.checkbox(
        "Watermark EXOTIC DRIVE",
        value=True
    )

    st.info(
        "Mode gratis mengukur perubahan visual. "
        "Caption tiap Reels dibuat bervariasi; skor "
        "dibandingkan dengan bagian lain dalam video."
    )

# =====================================================
# TEST SMART OBJECT TRACKING MODEL
# =====================================================

st.divider()
st.subheader("🤖 Smart Object Tracking AI")

if st.button(
    "⬇️ DOWNLOAD & TEST YOLO NANO",
    use_container_width=True
):

    try:

        with st.spinner(
            "Mengunduh dan memuat model AI YOLO Nano..."
        ):

            session = get_yolo_session()

        st.success(
            "MODEL YOLO NANO BERHASIL DIMUAT!"
        )

        st.write(
            "Input model:",
            session.get_inputs()[0].shape
        )

        st.write(
            "Output model:",
            session.get_outputs()[0].shape
        )

        st.info(
            "Model siap untuk tahap deteksi dan pelacakan truk."
        )

    except Exception as error:

        st.error(
            "Gagal memuat model YOLO: " + str(error)
        )
# =====================================================
# UPLOAD SECTION
# =====================================================

st.subheader("1. Upload Video Besar")

st.write(
    "Pilih nama video terlebih dahulu. "
    "Setelah itu gunakan pemilih file di bawah."
)

filename = st.text_input(
    "Nama file video",
    placeholder="contoh: trophy_truck_race.mp4"
)

if st.button(
    "Buat Sesi Upload",
    type="primary",
    use_container_width=True
):

    if not filename.strip():

        st.error("Masukkan nama file.")

    else:

        try:

            upload_url = create_upload_session(
                credentials,
                folder_id,
                filename,
                "video/mp4"
            )

            st.session_state["upload_url"] = upload_url

            st.success(
                "Sesi upload berhasil dibuat. "
                "Pilih video dengan nama yang sama."
            )

        except Exception as error:

            st.error(str(error))


if st.session_state.get("upload_url"):

    st.warning(
        "Pilih file video dengan nama yang sama "
        "dengan nama yang didaftarkan sebelumnya."
    )

    upload_widget(
        st.session_state["upload_url"]
    )

    st.caption(
        "Jika upload berhasil, tekan tombol "
        "Perbarui Daftar Video di bawah."
    )


# =====================================================
# DRIVE VIDEO LIST
# =====================================================

st.divider()

st.subheader("2. Video di Google Drive")

if st.button(
    "🔄 Perbarui Daftar Video"
):

    st.session_state["refresh_files"] = True


try:

    videos = list_videos(
        service,
        folder_id
    )

except Exception as error:

    st.error(str(error))
    videos = []


if not videos:

    st.info(
        "Belum ada video di folder upload."
    )

else:

    options = {
        f"{item['name']} | "
        f"{int(item.get('size', 0)) / 1024 / 1024:.1f} MB":
        item["id"]
        for item in videos
    }

    selected_label = st.selectbox(
        "Pilih video untuk Auto Cut",
        list(options.keys())
    )

    selected_id = options[selected_label]

    selected_file = next(
        item for item in videos
        if item["id"] == selected_id
    )

    size_mb = (
        int(selected_file.get("size", 0))
        / 1024 / 1024
    )

    st.write(
        f"Ukuran video: {size_mb:.1f} MB"
    )
    
    # =================================================
    # TEST YOLO VEHICLE DETECTION
    # =================================================

    if st.button(
        "🚙 TEST DETEKSI KENDARAAN YOLO",
        use_container_width=True
    ):

        try:

            source_test = WORK / (
                "yolo_test_" +
                selected_id + "_" +
                Path(selected_file["name"]).name
            )

            with st.spinner(
                "Memuat model YOLO dan mengunduh video..."
            ):

                session = get_yolo_session()

                download_drive_file(
                    service,
                    selected_id,
                    source_test
                )

            with st.spinner(
                "YOLO sedang mendeteksi kendaraan..."
            ):

                test_result = test_vehicle_detection(
                    source_test,
                    session,
                    sample_interval=2,
                    max_frames=20
                )

            st.success(
                "PENGUJIAN YOLO SELESAI!"
            )

            st.metric(
                "Total kendaraan terdeteksi",
                test_result["total_detections"]
            )

            st.write(
                "Jumlah frame diperiksa:",
                test_result["frames_checked"]
            )

            detection_rows = []

            for item in test_result["results"]:

                for vehicle in item["vehicles"]:

                    detection_rows.append({
                        "Waktu (detik)": item["time"],
                        "Objek": vehicle["class_name"],
                        "Confidence": round(
                            vehicle["confidence"], 3
                        ),
                        "Posisi": vehicle["center"]
                    })

            if detection_rows:

                st.dataframe(
                    detection_rows,
                    use_container_width=True
                )

            else:

                st.warning(
                    "Belum ada kendaraan terdeteksi. "
                    "Coba video lain yang menampilkan truk dengan jelas."
                )

        except Exception as error:

            st.error(
                "Pengujian YOLO gagal: " + str(error)
            )

    st.divider()

    st.markdown("#### 🗑️ Hapus Video dari Google Drive")

    st.warning(
        "Video yang dihapus akan dihapus permanen "
        "dari Google Drive."
    )

    confirm_delete = st.checkbox(
        "Saya yakin ingin menghapus video yang dipilih secara permanen.",
        key=f"confirm_delete_{selected_id}"
    )

    if st.button(
        "🗑️ HAPUS PERMANEN VIDEO TERPILIH",
        type="primary",
        use_container_width=True,
        key=f"delete_video_{selected_id}",
        disabled=not confirm_delete
    ):
        try:
            with st.spinner("Menghapus video dari Google Drive..."):

                service.files().delete(
                    fileId=selected_id
                ).execute()

            st.success("Video berhasil dihapus permanen dari Google Drive.")

            st.rerun()

        except Exception as error:
            st.error(
                "Gagal menghapus video: " + str(error)
            )


    # =================================================
    # ANALYZE SELECTED VIDEO
    # =================================================

    if st.button(
        "🔎 ANALISIS HOOK & HIGHLIGHT",
        type="primary",
        use_container_width=True
    ):

        try:

            source = WORK / (
                selected_id + "_" +
                Path(selected_file["name"]).name
            )

            with st.spinner(
                "Mengunduh video dari Google Drive..."
            ):

                download_drive_file(
                    service,
                    selected_id,
                    source
                )

            with st.spinner(
                "Menganalisis aktivitas video..."
            ):

                duration = probe_duration(source)

                clips = analyze_video(
                    source,
                    duration,
                    clip_seconds
                )

                # Caption berbeda untuk setiap klip/Reels.
                for clip_index, clip in enumerate(clips):
                    clip["caption"] = make_reel_caption(
                        clip_index,
                        clip["score"],
                        selected_file["name"]
                    )

            st.session_state["analysis"] = {
                "source": str(source),
                "name": selected_file["name"],
                "duration": duration,
                "clips": clips
            }

            st.success(
                "Analisis selesai!"
            )

        except Exception as error:

            st.error(
                "Gagal menganalisis video: "
                + str(error)
            )


# =====================================================
# RESULTS & RENDER
# =====================================================

analysis = st.session_state.get("analysis")

if analysis:

    st.divider()

    st.subheader(
        "3. Pilihan Hook dan Highlight"
    )

    st.write(
        "Video: " + analysis["name"]
    )

    st.success(
        f"Semua hasil highlight ditampilkan: "
        f"{len(analysis['clips'])} klip. "
        "Daftar diurutkan dari Activity Score tertinggi."
    )

    st.info(
        "Activity Score dihitung dari perubahan piksel dan area gambar "
        "yang berubah. Skor membantu membandingkan intensitas visual, "
        "tetapi gerakan kamera juga dapat memengaruhi nilai dan "
        "skor bukan jaminan viral."
    )

    # Render semua highlight sekaligus dan kemas hasilnya ke ZIP.
    st.markdown("### 🎬 Proses semua highlight sekaligus")
    st.caption(
        "Semua klip di bawah akan dibuat dalam format MP4 vertikal 9:16. "
        "Setelah selesai, hasilnya bisa diunduh dalam satu file ZIP."
    )

    if st.button(
        f"🎬 BUAT SEMUA REELS ({len(analysis['clips'])} KLIP)",
        type="primary",
        use_container_width=True,
        key="render_all_reels"
    ):
        source_path = Path(analysis["source"])

        if not source_path.exists():
            st.error(
                "File sumber tidak ditemukan di server. "
                "Silakan jalankan analisis video kembali."
            )

        elif not analysis["clips"]:
            st.warning("Tidak ada klip untuk dibuat.")

        else:
            created_files = []
            failures = []
            total_clips = len(analysis["clips"])

            progress = st.progress(0)
            status = st.empty()

            for batch_index, batch_clip in enumerate(
                analysis["clips"]
            ):
                batch_destination = OUT / (
                    Path(analysis["name"]).stem
                    + f"_reel_{batch_index + 1}.mp4"
                )

                # Gunakan hasil lama jika file sudah tersedia
                if (
                    batch_destination.exists()
                    and batch_destination.stat().st_size > 0
                ):
                    created_files.append(batch_destination)

                    status.write(
                        f"Reels {batch_index + 1}: "
                        "menggunakan hasil yang sudah tersedia."
                    )

                else:
                    status.write(
                        f"Membuat Reels {batch_index + 1} "
                        f"dari {total_clips}..."
                    )

                    try:
                        render_reel(
                            source_path,
                            batch_clip["start"],
                            batch_clip["end"],
                            batch_destination,
                            add_watermark
                        )

                        if (
                            not batch_destination.exists()
                            or batch_destination.stat().st_size == 0
                        ):
                            raise RuntimeError(
                                "File hasil kosong atau tidak ditemukan."
                            )

                        created_files.append(batch_destination)

                    except Exception as batch_error:
                        failures.append(
                            f"Reels {batch_index + 1}: {batch_error}"
                        )

                        if batch_destination.exists():
                            batch_destination.unlink()

                progress.progress(
                    (batch_index + 1) / total_clips
                )

            if created_files:
                zip_path = OUT / (
                    Path(analysis["name"]).stem
                    + "_ALL_REELS.zip"
                )

                status.write("Menyiapkan file ZIP...")

                # MP4 sudah terkompresi.
                # ZIP_STORED menghindari kompresi ulang yang membebani CPU.
                with zipfile.ZipFile(
                    zip_path,
                    "w",
                    compression=zipfile.ZIP_STORED
                ) as archive:

                    for video_path in created_files:
                        archive.write(
                            video_path,
                            arcname=video_path.name
                        )

                st.session_state["all_reels_zip"] = str(zip_path)

                st.success(
                    f"Selesai! {len(created_files)} dari "
                    f"{total_clips} Reels tersedia."
                )

                if failures:
                    st.warning(
                        "Beberapa klip gagal dibuat:\n"
                        + "\n".join(failures)
                    )

                status.write("Semua proses batch selesai.")

            else:
                st.error(
                    "Tidak ada Reels yang berhasil dibuat. "
                    + " | ".join(failures)
                )

    saved_zip = st.session_state.get("all_reels_zip")
    if saved_zip and Path(saved_zip).exists():
        zip_file = Path(saved_zip)
        with open(zip_file, "rb") as zip_data:
            st.download_button(
                "⬇️ DOWNLOAD SEMUA REELS (ZIP)",
                data=zip_data,
                file_name=zip_file.name,
                mime="application/zip",
                key="download_all_reels_zip",
                use_container_width=True
            )

    st.divider()
    st.markdown("### 🎬 Pilih dan buat Reels satu per satu")

    for index, clip in enumerate(analysis["clips"]):

        start = clip["start"]
        end = clip["end"]

        destination = OUT / (
            Path(analysis["name"]).stem
            + f"_reel_{index + 1}.mp4"
        )

        expected_duration = max(0.1, end - start)

        caption_key = f"caption_{index}"
        approval_key = f"approve_facebook_{index}"

        published_key = (
            "facebook_published_"
            + Path(analysis["name"]).stem
            + f"_{index + 1}"
        )

        st.markdown(f"### Highlight {index + 1}")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Activity Score",
            str(clip["score"]) + "/100"
        )

        col2.metric(
            "Durasi target",
            f"{expected_duration:.1f} detik"
        )

        col3.write(
            f"{start:.1f}s – {end:.1f}s"
        )

        st.caption(clip["reason"])

        st.markdown("**Caption Facebook Reels**")

        caption_value = st.text_area(
            "Edit caption sebelum upload",
            value=clip.get(
                "caption",
                make_reel_caption(
                    index,
                    clip["score"],
                    analysis["name"]
                )
            ),
            height=125,
            key=caption_key
        )

        st.markdown("**📋 Caption siap disalin**")
        st.code(caption_value, language=None)

        if st.button(
            f"✂️ BUAT / ULANGI REELS {index + 1}",
            key=f"render_{index}",
            use_container_width=True
        ):

            try:
                with st.spinner(
                    "Membuat Reels dengan durasi yang ditentukan..."
                ):
                    render_reel(
                        analysis["source"],
                        start,
                        end,
                        destination,
                        add_watermark
                    )

                st.success(
                    "REELS SELESAI — SIAP UPLOAD KE FACEBOOK!"
                )

            except Exception as error:
                st.error(
                    "Gagal membuat Reels: " + str(error)
                )

        if destination.exists():

            st.success(
                "✅ REELS SELESAI — SIAP UPLOAD KE FACEBOOK"
            )

            try:
                actual_duration = probe_duration(destination)

                st.write(
                    f"Durasi target: {expected_duration:.2f} detik"
                )

                st.write(
                    f"Durasi hasil: {actual_duration:.2f} detik"
                )

            except Exception:
                st.warning(
                    "Durasi hasil belum dapat diperiksa."
                )

            st.video(str(destination))

            st.markdown("#### 🗓️ Jadwalkan Publikasi Facebook")
            st.caption("Zona waktu: WIB – Indonesia")

            schedule_date = st.date_input(
                "Tanggal publikasi",
                value=datetime.now(LOCAL_ZONE).date(),
                key=f"schedule_date_{destination.stem}_{index}"
            )

            schedule_clock = st.time_input(
                "Jam publikasi",
                value=time(19, 0),
                key=f"schedule_time_{destination.stem}_{index}"
            )

            scheduled_dt = datetime.combine(
                schedule_date,
                schedule_clock
            ).replace(tzinfo=LOCAL_ZONE)

            st.info(
                "Jadwal: " +
                scheduled_dt.strftime("%d-%m-%Y, %H:%M WIB")
            )

            scheduled_key = f"facebook_scheduled_{destination.stem}_{index}"

            if st.session_state.get(scheduled_key):
                st.success("✅ REELS SUDAH DIJADWALKAN")
                st.write("Waktu:", st.session_state[scheduled_key])

            else:
                if st.button(
                    f"🗓️ SETUJUI & JADWALKAN REELS {index + 1}",
                    key=f"schedule_reel_{index}",
                    use_container_width=True
                ):
                    now_local = datetime.now(LOCAL_ZONE)

                    if scheduled_dt < now_local + timedelta(minutes=10):
                        st.error(
                            "Jadwal harus minimal 10 menit "
                            "dari waktu sekarang."
                        )

                    elif scheduled_dt > now_local + timedelta(days=180):
                        st.error(
                            "Jadwal tidak boleh lebih dari 6 bulan."
                        )

                    else:
                        try:
                            with st.spinner(
                                "Mengirim Reels dan jadwal ke Facebook..."
                            ):
                                schedule_result = publish_facebook_reel(
                                    destination,
                                    caption_value,
                                    scheduled_time=scheduled_dt
                                )

                            st.session_state[scheduled_key] = (
                                scheduled_dt.strftime(
                                    "%d-%m-%Y, %H:%M WIB"
                                )
                            )

                            st.success(
                                "JADWAL BERHASIL DIKIRIM KE FACEBOOK!"
                            )
                            st.rerun()

                        except Exception as error:
                            st.error(
                                "Gagal menjadwalkan Reels: " + str(error)
                            )
# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "EXOTIC DRIVE AI | Google Drive Storage "
    "| Free Motion Analysis | Vertical 9:16"
)

st.caption(
    "Catatan: Activity Score mengukur perubahan visual, bukan prediksi viral. "
    "Video 8K asli tidak dijamin; output saat ini "
    "adalah 1080 × 1920."
)
