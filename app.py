import json, math, subprocess, zipfile
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import onnxruntime as ort
import requests
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageFont
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

st.set_page_config(page_title="EXOTIC DRIVE AI", page_icon="🏁", layout="wide")

BASE = Path(__file__).parent
WORK, OUT, MODEL_DIR = BASE / "work", BASE / "outputs", BASE / "models"
for folder in (WORK, OUT, MODEL_DIR):
    folder.mkdir(parents=True, exist_ok=True)

LOCAL_ZONE = ZoneInfo("Asia/Jakarta")
SCOPES = ["https://www.googleapis.com/auth/drive.file"]
MODEL_PATH = MODEL_DIR / "yolov8n.onnx"
MODEL_URL = "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx"


# ========================== GOOGLE DRIVE ==========================

def get_drive():
    if "google_drive" not in st.secrets:
        raise RuntimeError("Bagian [google_drive] belum tersedia di Streamlit Secrets.")
    raw = st.secrets["google_drive"].get("token_json", "")
    if not str(raw).strip():
        raise RuntimeError("google_drive.token_json masih kosong.")
    try:
        info = json.loads(str(raw))
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "google_drive.token_json bukan JSON valid. Salin seluruh isi token.json "
            "ke Secrets di antara tiga tanda petik tunggal."
        ) from exc

    creds = Credentials.from_authorized_user_info(info, scopes=SCOPES)
    if creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except Exception as exc:
            raise RuntimeError(
                "Refresh Token Google Drive gagal/kedaluwarsa. Perbarui token_json."
            ) from exc
    if not creds.valid:
        raise RuntimeError("Token Google Drive tidak valid. Hubungkan ulang Google Drive.")
    return build("drive", "v3", credentials=creds, cache_discovery=False), creds


def get_folder(service):
    name = "EXOTIC DRIVE AI UPLOADS"
    query = f"name = '{name}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false"
    data = service.files().list(
        q=query, spaces="drive", fields="files(id,name)", pageSize=10
    ).execute()
    if data.get("files"):
        return data["files"][0]["id"]
    folder = service.files().create(
        body={"name": name, "mimeType": "application/vnd.google-apps.folder"},
        fields="id"
    ).execute()
    return folder["id"]


def create_upload_session(creds, folder_id, filename, mime_type):
    # Perbaikan: endpoint resmi Google Drive API, bukan google.com.
    url = ("https://www.googleapis.com/upload/drive/v3/files"
           "?uploadType=resumable&fields=id,name,size,mimeType,webViewLink")
    metadata = {
        "name": Path(filename).name,
        "mimeType": mime_type,
        "parents": [folder_id]
    }
    headers = {
        "Authorization": "Bearer " + creds.token,
        "Content-Type": "application/json; charset=UTF-8",
        "X-Upload-Content-Type": mime_type
    }
    response = requests.post(url, headers=headers, json=metadata, timeout=60)
    if response.status_code not in (200, 201):
        raise RuntimeError(
            f"Gagal membuat sesi upload ({response.status_code}): {response.text[:1000]}"
        )
    location = response.headers.get("Location")
    if not location:
        raise RuntimeError("Google Drive tidak memberikan URL sesi upload.")
    return location


def upload_widget(upload_url):
    safe_url = json.dumps(upload_url)
    html = """
    <!doctype html><html><head><meta charset="utf-8"><style>
    body{font-family:Arial;background:transparent;color:inherit}
    .panel{border:1px solid #777;border-radius:10px;padding:15px}
    button{background:#16834a;color:white;border:0;border-radius:7px;padding:11px 18px;margin-top:12px}
    progress{width:100%;height:18px;margin-top:12px}
    #status{margin-top:10px;overflow-wrap:anywhere;font-size:13px}
    </style></head><body><div class="panel">
    <h3>🏁 EXOTIC DRIVE VIDEO UPLOAD</h3>
    <p>Pilih video dari komputer atau HP untuk dikirim ke Google Drive.</p>
    <input type="file" id="file" accept="video/*"><br>
    <button id="upload">MULAI UPLOAD</button>
    <progress id="progress" value="0" max="100"></progress>
    <div id="status">Menunggu video...</div></div>
    <script>
    const uploadURL = """ + safe_url + """;
    const input=document.getElementById("file"), button=document.getElementById("upload");
    const progress=document.getElementById("progress"), status=document.getElementById("status");
    const CHUNK=8*1024*1024;
    button.onclick=async()=>{
      const file=input.files[0];
      if(!file){status.innerText="Pilih video terlebih dahulu.";return;}
      if(!file.type.startsWith("video/")){status.innerText="File harus berupa video.";return;}
      button.disabled=true; let start=0;
      try{
        while(start<file.size){
          const end=Math.min(start+CHUNK,file.size);
          const response=await fetch(uploadURL,{method:"PUT",
            headers:{"Content-Type":file.type||"application/octet-stream",
            "Content-Range":`bytes ${start}-${end-1}/${file.size}`},
            body:file.slice(start,end)});
          if(response.status===200||response.status===201){
            const data=await response.json(); progress.value=100;
            status.innerText="UPLOAD BERHASIL: "+data.name+" | ID: "+data.id;
            button.disabled=false; return;
          }
          if(response.status!==308){
            throw new Error("Google Drive "+response.status+": "+(await response.text()).slice(0,400));
          }
          start=end; progress.value=start/file.size*100;
          status.innerText="Mengunggah "+(start/1048576).toFixed(1)+" MB dari "+(file.size/1048576).toFixed(1)+" MB";
        }
      }catch(e){
        status.innerText="UPLOAD GAGAL: "+e.message+
          ". Jika Failed to fetch, browser mungkin memblokir CORS.";
      }
      button.disabled=false;
    };
    </script></body></html>
    """
    components.html(html, height=290, scrolling=True)


def list_videos(service, folder_id):
    data = service.files().list(
        q=f"'{folder_id}' in parents and trashed=false",
        fields="files(id,name,size,mimeType,createdTime)",
        pageSize=100, orderBy="createdTime desc"
    ).execute()
    return [x for x in data.get("files", [])
            if x.get("mimeType", "").startswith("video/")]


def download_drive_file(service, file_id, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = service.files().get_media(fileId=file_id)
    try:
        with open(destination, "wb") as handle:
            downloader = MediaIoBaseDownload(handle, request, chunksize=8*1024*1024)
            done = False
            while not done:
                _, done = downloader.next_chunk()
        if not destination.exists() or destination.stat().st_size == 0:
            raise RuntimeError("File video hasil download kosong.")
        return destination
    except Exception:
        if destination.exists():
            destination.unlink()
        raise


# ========================== YOLO ==========================

@st.cache_resource(show_spinner=False)
def get_yolo_session():
    if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 1_000_000:
        if MODEL_PATH.exists():
            MODEL_PATH.unlink()
        response = requests.get(MODEL_URL, stream=True, timeout=(30, 300))
        response.raise_for_status()
        with open(MODEL_PATH, "wb") as handle:
            for chunk in response.iter_content(1024*1024):
                if chunk:
                    handle.write(chunk)
    if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size == 0:
        raise RuntimeError("File model YOLO kosong/gagal diunduh.")
    return ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])


def detect_vehicles_yolo(frame, session, confidence=0.35):
    """YOLOv8 COCO classes: car=2, bus=5, truck=7."""
    height, width = frame.shape[:2]
    scale = min(640/width, 640/height)
    nw, nh = int(round(width*scale)), int(round(height*scale))
    resized = cv2.resize(frame, (nw, nh))
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    px, py = (640-nw)//2, (640-nh)//2
    canvas[py:py+nh, px:px+nw] = resized
    image = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
    image = np.transpose(image, (2, 0, 1))[None, ...]
    output = session.run(None, {session.get_inputs()[0].name: image})[0]
    predictions = output[0].T if output.ndim == 3 else output.T

    boxes, scores, classes = [], [], []
    for pred in predictions:
        if len(pred) < 5:
            continue
        class_scores = pred[4:]
        cls = int(np.argmax(class_scores))
        score = float(class_scores[cls])
        if cls not in (2, 5, 7) or score < confidence:
            continue
        cx, cy, bw, bh = map(float, pred[:4])
        x1 = max(0, min(width-1, int((cx-bw/2-px)/scale)))
        y1 = max(0, min(height-1, int((cy-bh/2-py)/scale)))
        x2 = max(0, min(width-1, int((cx+bw/2-px)/scale)))
        y2 = max(0, min(height-1, int((cy+bh/2-py)/scale)))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2-x1, y2-y1])
        scores.append(score)
        classes.append(cls)

    indices = cv2.dnn.NMSBoxes(boxes, scores, confidence, 0.45)
    result = []
    if len(indices):
        for i in np.array(indices).flatten():
            x, y, w, h = boxes[int(i)]
            cls = classes[int(i)]
            result.append({
                "class_id": cls,
                "class_name": {2:"car", 5:"bus", 7:"truck"}[cls],
                "confidence": float(scores[int(i)]),
                "box": [x, y, x+w, y+h],
                "center": [x+w//2, y+h//2]
            })
    return result


def test_vehicle_detection(video_path, session, sample_interval=2, max_frames=20):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Video tidak dapat dibuka untuk pengujian YOLO.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        cap.release()
        raise RuntimeError("FPS video tidak valid.")
    step = max(1, int(fps*sample_interval))
    rows, frame_no, sampled = [], 0, 0
    try:
        while sampled < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_no % step == 0:
                rows.append({"time": round(frame_no/fps, 2),
                             "vehicles": detect_vehicles_yolo(frame, session)})
                sampled += 1
            frame_no += 1
    finally:
        cap.release()
    return {
        "frames_checked": sampled,
        "total_detections": sum(len(x["vehicles"]) for x in rows),
        "results": rows
    }


# ========================== ANALYSIS / FFMPEG ==========================

def probe_duration(path):
    path = Path(path)
    if not path.exists():
        raise RuntimeError("File video tidak ditemukan.")
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, timeout=60
    )
    if result.returncode:
        raise RuntimeError("FFprobe gagal: " + result.stderr[-1000:])
    try:
        duration = float(result.stdout.strip())
    except (ValueError, TypeError):
        raise RuntimeError("Durasi video tidak valid.")
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError("Durasi video kosong/tidak valid.")
    return duration


def analyze_video(video, duration, clip_seconds=20, max_results=8,
                  use_yolo=True, session=None):
    """Skor menggabungkan motion visual dan deteksi kendaraan YOLO."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("Video tidak dapat dibuka untuk analisis.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        cap.release()
        raise RuntimeError("FPS video tidak valid.")

    frame_step = max(1, int(fps*2))
    samples, previous, frame_no, sampled = [], None, 0, 0
    max_samples = min(600, max(2, int(math.ceil(duration/2))))
    try:
        while sampled < max_samples:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_no % frame_step == 0:
                small = cv2.resize(frame, (128, 72), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                motion = 0.0 if previous is None else float(
                    cv2.absdiff(previous, gray).mean()/255.0
                )
                vehicle_conf, vehicle_count = 0.0, 0
                if use_yolo and session is not None:
                    detections = detect_vehicles_yolo(frame, session)
                    vehicle_count = len(detections)
                    if detections:
                        vehicle_conf = max(x["confidence"] for x in detections)
                samples.append({
                    "time": frame_no/fps, "motion": motion,
                    "vehicle": vehicle_conf, "count": vehicle_count
                })
                previous = gray
                sampled += 1
            frame_no += 1
    finally:
        cap.release()

    if len(samples) < 2:
        raise RuntimeError("Frame video tidak cukup untuk dianalisis.")

    length = max(5, min(int(clip_seconds), int(math.ceil(duration))))
    max_start, step = max(0, int(duration)-length), max(5, length//4)
    candidates = []
    for start in range(0, max_start+1, step):
        end = min(float(duration), float(start+length))
        window = [x for x in samples if start <= x["time"] < end]
        if not window:
            continue
        avg = sum(x["motion"] for x in window)/len(window)
        peak = max(x["motion"] for x in window)
        presence = sum(1 for x in window if x["count"])/len(window)
        conf = sum(x["vehicle"] for x in window)/len(window)
        if use_yolo and session is not None:
            activity = .45*avg + .15*peak + .25*presence + .15*conf
        else:
            activity = .80*avg + .20*peak
        candidates.append({
            "activity": activity, "average_motion": avg, "peak_motion": peak,
            "vehicle_count": sum(x["count"] for x in window),
            "start": float(start), "end": float(end)
        })

    candidates.sort(key=lambda x: x["activity"], reverse=True)
    selected = []
    for item in candidates:
        a, b = item["start"], item["end"]
        if all(b <= x["start"] or a >= x["end"] for x in selected):
            selected.append(item)
        if len(selected) >= max(1, int(max_results)):
            break

    results = []
    for item in selected:
        score = max(0, min(100, round(100*(1-math.exp(-4*item["activity"])))))
        reason = (
            f"Gerakan visual dan kendaraan YOLO terdeteksi "
            f"({item['vehicle_count']} deteksi sampel)."
            if use_yolo and session is not None and item["vehicle_count"]
            else "Skor berdasarkan perubahan visual/gerakan video."
        )
        results.append({
            "start": item["start"], "end": item["end"], "score": score,
            "average_motion": round(item["average_motion"], 4),
            "peak_motion": round(item["peak_motion"], 4),
            "vehicle_count": item["vehicle_count"], "reason": reason
        })
    return results


def run_command(command, timeout=1800):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Proses FFmpeg melewati batas waktu.") from exc
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg tidak ditemukan di server.") from exc
    if result.returncode:
        raise RuntimeError("FFmpeg gagal: " + (result.stderr[-2000:] or "Tidak ada detail."))
    return result


def create_watermark(path):
    image = Image.new("RGBA", (900, 110), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 48)
    except Exception:
        font = ImageFont.load_default()
    draw.text((18, 15), "EXOTIC DRIVE", font=font,
              fill=(255,255,255,225), stroke_width=2, stroke_fill=(0,0,0,180))
    image.save(path)


def render_reel(
    source, start, end, destination, watermark=True,
    session=None, use_tracking=True, detect_every=4
):
    """
    Render vertikal 9:16 dengan tracking kendaraan yang lebih halus.
    FPS sumber dipertahankan; kualitas akhir ditingkatkan dengan x264 CRF 18.
    """
    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.1, float(end) - float(start))

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError("Video sumber tidak dapat dibuka.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Informasi FPS/resolusi video tidak valid.")

    start_frame = max(0, int(round(float(start) * fps)))
    end_frame = min(
        total_frames if total_frames > 0 else start_frame + int(round(duration * fps)),
        int(round((float(start) + duration) * fps))
    )
    frame_count = max(1, end_frame - start_frame)

    # Rasio crop tepat 9:16, tanpa mengubah FPS sumber.
    crop_h = height
    crop_w = int(round(crop_h * 9 / 16))
    if crop_w > width:
        crop_w = width
        crop_h = int(round(crop_w * 16 / 9))
    crop_w = max(1, min(width, crop_w))
    crop_h = max(1, min(height, crop_h))

    temp_video = WORK / (destination.stem + "_tracking_tmp.mp4")
    writer = cv2.VideoWriter(
        str(temp_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (1080, 1920)
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("VideoWriter gagal membuat video sementara.")

    center_x, center_y = width / 2.0, height / 2.0
    desired_x, desired_y = center_x, center_y
    previous_target = None
    frame_index = 0
    detected_frames = 0
    detect_step = max(1, int(detect_every))

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        while frame_index < frame_count:
            ok, frame = cap.read()
            if not ok:
                break

            # YOLO dipanggil lebih sering, tetapi posisi crop bergerak bertahap
            # pada setiap frame agar tidak melompat.
            if use_tracking and session is not None and frame_index % detect_step == 0:
                detections = detect_vehicles_yolo(frame, session, confidence=0.30)

                if detections:
                    def object_rank(item):
                        x1, y1, x2, y2 = item["box"]
                        area = max(1, (x2 - x1) * (y2 - y1))
                        tx, ty = item["center"]
                        if previous_target is None:
                            distance = (
                                abs(tx - width / 2) / max(1, width)
                                + abs(ty - height / 2) / max(1, height)
                            )
                        else:
                            px, py = previous_target
                            distance = (
                                abs(tx - px) / max(1, width)
                                + abs(ty - py) / max(1, height)
                            )
                        # Utamakan objek besar dan kesinambungan objek antar-frame.
                        return area * item["confidence"] / (1.0 + 2.0 * distance)

                    target = max(detections, key=object_rank)
                    tx, ty = target["center"]
                    previous_target = (float(tx), float(ty))

                    # Target difilter agar perubahan deteksi tidak menggetarkan crop.
                    desired_x = 0.65 * desired_x + 0.35 * float(tx)
                    desired_y = 0.72 * desired_y + 0.28 * float(ty)
                    detected_frames += 1

            # Gerakkan crop setiap frame menuju target, bukan hanya saat YOLO
            # melakukan deteksi. Ini mengurangi efek langkah/staircase.
            next_x = center_x + (desired_x - center_x) * 0.24
            next_y = center_y + (desired_y - center_y) * 0.20

            # Batasi kecepatan gerak crop supaya kamera virtual tidak menyentak.
            max_step_x = max(8.0, crop_w * 0.035)
            max_step_y = max(8.0, crop_h * 0.035)
            center_x += max(-max_step_x, min(max_step_x, next_x - center_x))
            center_y += max(-max_step_y, min(max_step_y, next_y - center_y))

            x0 = int(round(center_x - crop_w / 2))
            y0 = int(round(center_y - crop_h / 2))
            x0 = max(0, min(width - crop_w, x0))
            y0 = max(0, min(height - crop_h, y0))

            cropped = frame[y0:y0 + crop_h, x0:x0 + crop_w]
            # Lanczos lebih baik untuk pembesaran crop vertikal daripada INTER_AREA.
            output_frame = cv2.resize(
                cropped, (1080, 1920), interpolation=cv2.INTER_LANCZOS4
            )
            writer.write(output_frame)
            frame_index += 1
    finally:
        cap.release()
        writer.release()

    if frame_index == 0 or not temp_video.exists() or temp_video.stat().st_size == 0:
        if temp_video.exists():
            temp_video.unlink()
        raise RuntimeError("Tidak ada frame yang berhasil diproses untuk Reels.")

    # Gabungkan audio asli satu kali. Encoding akhir lebih bersih dari versi lama.
    cmd = [
        "ffmpeg", "-y", "-nostdin",
        "-threads", "2", "-filter_threads", "1",
        "-i", str(temp_video),
        "-ss", str(start), "-t", str(duration), "-i", str(source)
    ]

    if watermark:
        wm = WORK / "watermark.png"
        if not wm.exists():
            create_watermark(wm)
        cmd += [
            "-i", str(wm),
            "-filter_complex", "[0:v][2:v]overlay=40:40:format=auto[vout]",
            "-map", "[vout]", "-map", "1:a?"
        ]
    else:
        cmd += ["-map", "0:v:0", "-map", "1:a?"]

    cmd += [
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-threads", "2",
        "-pix_fmt", "yuv420p",
        "-fps_mode", "cfr",
        "-c:a", "aac", "-b:a", "192k",
        "-t", str(duration),
        "-movflags", "+faststart",
        str(destination)
    ]

    try:
        run_command(cmd, timeout=3600)
    finally:
        if temp_video.exists():
            temp_video.unlink()

    if not destination.exists() or destination.stat().st_size <= 0:
        raise RuntimeError("FFmpeg tidak menghasilkan file Reels.")

    return {
        "frames": frame_index,
        "detected_frames": detected_frames,
        "tracking_used": bool(use_tracking and session is not None),
        "fps": round(float(fps), 3)
    }


# ========================== FACEBOOK ==========================

def get_facebook_config():
    if "facebook" not in st.secrets:
        raise RuntimeError("Bagian [facebook] belum tersedia di Secrets.")
    cfg = st.secrets["facebook"]
    page_id = str(cfg.get("page_id", "")).strip()
    token = str(cfg.get("page_access_token", "")).strip()
    version = str(cfg.get("graph_api_version", "v27.0")).strip()
    if not page_id or not token:
        raise RuntimeError("Page ID atau Page Access Token belum diatur.")
    return page_id, token, version


def facebook_request_check(response, action):
    try:
        data = response.json()
    except Exception as exc:
        raise RuntimeError(action + ": respons Facebook tidak dapat dibaca.") from exc
    if not response.ok or "error" in data:
        raise RuntimeError(action + " gagal: " +
                           str(data.get("error", {}).get("message", response.text[:1000])))
    return data


def test_facebook_connection():
    page_id, token, version = get_facebook_config()
    response = requests.get(
        f"https://graph.facebook.com/{version}/{page_id}",
        params={"fields": "id,name", "access_token": token}, timeout=30
    )
    return facebook_request_check(response, "Pemeriksaan Facebook")


def publish_facebook_reel(video_path, caption, scheduled_time=None):
    page_id, token, version = get_facebook_config()
    path = Path(video_path)
    if not path.exists() or path.stat().st_size <= 0:
        raise RuntimeError("File Reels tidak ditemukan/kosong.")
    endpoint = f"https://graph.facebook.com/{version}/{page_id}/video_reels"
    start = requests.post(endpoint, data={"upload_phase":"START",
                         "access_token":token}, timeout=60)
    data = facebook_request_check(start, "Memulai upload Reels")
    video_id, upload_url = data.get("video_id"), data.get("upload_url")
    if not video_id or not upload_url:
        raise RuntimeError("Facebook tidak memberikan video_id/upload_url.")
    headers = {"Authorization":"OAuth "+token, "offset":"0",
               "file_size":str(path.stat().st_size),
               "Content-Type":"application/octet-stream"}
    with open(path, "rb") as handle:
        uploaded = requests.post(upload_url, headers=headers, data=handle,
                                 timeout=(60,900))
    up_data = facebook_request_check(uploaded, "Mengunggah video")
    if up_data.get("success") is False:
        raise RuntimeError("Facebook menyatakan upload video gagal.")
    finish = {"upload_phase":"FINISH", "video_id":video_id,
              "description":caption, "access_token":token}
    if scheduled_time is not None:
        if scheduled_time.tzinfo is None:
            raise RuntimeError("Waktu jadwal harus memiliki zona waktu.")
        finish["video_state"] = "SCHEDULED"
        finish["scheduled_publish_time"] = int(scheduled_time.timestamp())
    else:
        finish["video_state"] = "PUBLISHED"
    result = facebook_request_check(
        requests.post(endpoint, data=finish, timeout=120),
        "Menyelesaikan publikasi Reels"
    )
    if result.get("success") is not True:
        raise RuntimeError("Facebook belum mengonfirmasi publikasi: "+str(result))
    return {"success":True, "video_id":video_id}


CAPTIONS = [
    "When the dirt flies, the adrenaline takes over! Which moment was your favorite? 🏁🔥\n\n#TrophyTruck #OffRoadAction #DirtFlying",
    "Full throttle, raw power, and pure off-road excitement! Would you ride along? 🚙💨\n\n#OffRoadRacing #TruckAction #FullThrottle",
    "This is what unstoppable off-road energy looks like! Turn up the volume! 🔥\n\n#OffRoadLife #RaceTruck #AdrenalineRush",
    "Big tires. Wild terrain. Nothing but serious action! Who else loves this? 🤘\n\n#BigTires #OffRoadAdventure #TruckLife",
    "The terrain is tough, but the action is even tougher! Rate this run from 1 to 10! 🏁\n\n#DesertRacing #OffRoadFans #Motorsports",
    "A little dirt, a lot of horsepower, and endless excitement! 💥\n\n#Horsepower #TrophyTruckRacing #OffRoadCommunity",
    "No smooth roads needed when the adventure is this good! 🌵\n\n#RoughTerrain #DesertTruck #AdventureRacing",
    "The kind of off-road action that keeps you watching! Stay until the end! 👀🔥\n\n#ActionReplay #OffRoadVideo #RaceDay"
]


def make_reel_caption(index, score, video_name):
    seed = sum(ord(ch) for ch in str(video_name))
    text = CAPTIONS[(seed+int(index)) % len(CAPTIONS)]
    score_text = "High-activity moment!" if score >= 90 else (
        "A strong off-road moment!" if score >= 75 else "A great off-road moment!"
    )
    return f"{text}\n\n{score_text}\n\n#ExoticDrive"


# ========================== MAIN DASHBOARD ==========================

st.title("🏁 EXOTIC DRIVE AI")
st.caption("Direct Google Drive Upload • YOLO Vehicle Detection • Auto Highlight • Reels 9:16")

try:
    service, credentials = get_drive()
    folder_id = get_folder(service)
    st.success("Google Drive berhasil terhubung.")
except Exception as error:
    st.error("Koneksi Google Drive gagal: " + str(error))
    st.stop()

with st.sidebar:
    st.header("⚙️ Pengaturan")
    clip_seconds = st.slider("Durasi Reels", 10, 30, 20)
    add_watermark = st.checkbox("Watermark EXOTIC DRIVE", value=True)
    use_yolo = st.checkbox("Gunakan YOLO untuk memilih highlight kendaraan", value=True)
    st.info("YOLO mendeteksi mobil, bus, dan truk. Saat membuat Reels, crop 9:16 dapat mengikuti posisi kendaraan yang terdeteksi.")

st.divider()
st.subheader("📘 Koneksi Facebook Exotic Drive")
if st.button("🔍 TEST KONEKSI FACEBOOK", use_container_width=True):
    try:
        with st.spinner("Memeriksa koneksi Facebook..."):
            page_info = test_facebook_connection()
        st.success("KONEKSI FACEBOOK BERHASIL!")
        st.write("Nama Page:", page_info.get("name"))
        st.write("Page ID:", page_info.get("id"))
    except Exception as error:
        st.error("Koneksi Facebook gagal: " + str(error))

st.divider()
st.subheader("🤖 Smart Object Detection AI")
if st.button("⬇️ DOWNLOAD & TEST YOLO NANO", use_container_width=True):
    try:
        with st.spinner("Mengunduh/memuat model YOLO Nano..."):
            session = get_yolo_session()
        st.success("MODEL YOLO NANO BERHASIL DIMUAT!")
        st.write("Input model:", session.get_inputs()[0].shape)
        st.write("Output model:", session.get_outputs()[0].shape)
        st.info("Model siap mendeteksi mobil, bus, dan truk.")
    except Exception as error:
        st.error("Gagal memuat model YOLO: " + str(error))

st.divider()
st.subheader("1. Upload Video Besar")
filename = st.text_input("Nama file video", placeholder="contoh: trophy_truck_race.mp4")
if st.button("Buat Sesi Upload", type="primary", use_container_width=True):
    if not filename.strip():
        st.error("Masukkan nama file video terlebih dahulu.")
    else:
        try:
            st.session_state["upload_url"] = create_upload_session(
                credentials, folder_id, filename.strip(), "video/mp4"
            )
            st.success("Sesi upload berhasil dibuat. Pilih video di bawah.")
        except Exception as error:
            st.error(str(error))
if st.session_state.get("upload_url"):
    st.warning("Pilih file video yang ingin diunggah.")
    upload_widget(st.session_state["upload_url"])
    st.caption("Setelah upload selesai, klik Perbarui Daftar Video.")

st.divider()
st.subheader("2. Video di Google Drive")
if st.button("🔄 Perbarui Daftar Video"):
    st.rerun()
try:
    videos = list_videos(service, folder_id)
except Exception as error:
    st.error("Gagal mengambil daftar video: "+str(error))
    videos = []

if not videos:
    st.info("Belum ada video di folder EXOTIC DRIVE AI UPLOADS.")
else:
    options = {f"{x['name']} | {int(x.get('size',0))/1048576:.1f} MB":x["id"] for x in videos}
    selected_label = st.selectbox("Pilih video untuk Auto Cut", list(options.keys()))
    selected_id = options[selected_label]
    selected_file = next(x for x in videos if x["id"] == selected_id)
    st.write(f"Ukuran video: {int(selected_file.get('size',0))/1048576:.1f} MB")

    if st.button("🚙 TEST DETEKSI KENDARAAN YOLO", use_container_width=True):
        test_path = WORK/("yolo_test_"+selected_id+".mp4")
        try:
            with st.spinner("Memuat model dan mengunduh video..."):
                session = get_yolo_session()
                download_drive_file(service, selected_id, test_path)
            with st.spinner("YOLO sedang mendeteksi kendaraan..."):
                result = test_vehicle_detection(test_path, session)
            st.success("PENGUJIAN YOLO SELESAI!")
            st.metric("Total kendaraan terdeteksi", result["total_detections"])
            st.write("Jumlah frame diperiksa:", result["frames_checked"])
            rows = []
            for item in result["results"]:
                for v in item["vehicles"]:
                    rows.append({"Waktu (detik)":item["time"], "Objek":v["class_name"],
                                 "Confidence":round(v["confidence"],3), "Posisi":v["center"]})
            if rows:
                st.dataframe(rows, use_container_width=True)
            else:
                st.warning("Tidak ada kendaraan terdeteksi pada sampel video.")
        except Exception as error:
            st.error("Pengujian YOLO gagal: "+str(error))

    st.divider()
    st.markdown("#### 🗑️ Hapus Video dari Google Drive")
    confirm_delete = st.checkbox(
        "Saya yakin ingin menghapus video terpilih secara permanen.",
        key=f"confirm_delete_{selected_id}"
    )
    if st.button("🗑️ HAPUS PERMANEN VIDEO TERPILIH",
                 type="primary", use_container_width=True,
                 key=f"delete_{selected_id}", disabled=not confirm_delete):
        try:
            service.files().delete(fileId=selected_id).execute()
            st.success("Video berhasil dihapus.")
            st.rerun()
        except Exception as error:
            st.error("Gagal menghapus video: "+str(error))

    if st.button("🔎 ANALISIS HOOK & HIGHLIGHT", type="primary", use_container_width=True):
        source = WORK/(selected_id+"_"+Path(selected_file["name"]).name)
        try:
            with st.spinner("Mengunduh video dari Google Drive..."):
                download_drive_file(service, selected_id, source)
            yolo_session = None
            if use_yolo:
                with st.spinner("Memuat model YOLO..."):
                    yolo_session = get_yolo_session()
            with st.spinner("Menganalisis gerakan dan kendaraan..."):
                duration = probe_duration(source)
                clips = analyze_video(source, duration, clip_seconds,
                                      max_results=8, use_yolo=use_yolo,
                                      session=yolo_session)
                for i, clip in enumerate(clips):
                    clip["caption"] = make_reel_caption(i, clip["score"], selected_file["name"])
            st.session_state["analysis"] = {
                "source":str(source), "name":selected_file["name"],
                "duration":duration, "clips":clips
            }
            st.success("Analisis selesai!")
        except Exception as error:
            st.error("Gagal menganalisis video: "+str(error))

analysis = st.session_state.get("analysis")
if analysis:
    st.divider()
    st.subheader("3. Pilihan Hook dan Highlight")
    st.write("Video:", analysis["name"])
    st.success(f"Ditemukan {len(analysis['clips'])} pilihan highlight.")
    st.info("Activity Score menggabungkan gerakan visual dan deteksi kendaraan. Skor bukan jaminan viral; gerakan kamera juga dapat memengaruhi hasil.")

    st.markdown("### 🎬 Buat semua Reels sekaligus")
    if st.button(
        f"🎬 BUAT SEMUA REELS ({len(analysis['clips'])} KLIP)",
        type="primary", use_container_width=True, key="render_all"
    ):
        source_path = Path(analysis["source"])
        if not source_path.exists():
            st.error("File sumber tidak ditemukan. Jalankan analisis ulang.")
        else:
            created, failures = [], []
            progress = st.progress(0)
            status = st.empty()
            clips = analysis["clips"]
            yolo_session = None
            if use_yolo:
                try:
                    with st.spinner("Memuat model YOLO untuk Smart Object Tracking..."):
                        yolo_session = get_yolo_session()
                except Exception as error:
                    st.error("Model YOLO gagal dimuat: " + str(error))
                    st.stop()

            for i, clip in enumerate(clips):
                dest = OUT / (Path(analysis["name"]).stem + f"_reel_{i+1}.mp4")
                try:
                    status.write(f"Membuat Reels {i+1} dari {len(clips)}...")
                    render_reel(
                        source_path, clip["start"], clip["end"], dest,
                        watermark=add_watermark, session=yolo_session,
                        use_tracking=use_yolo
                    )
                    if not dest.exists() or dest.stat().st_size == 0:
                        raise RuntimeError("File hasil kosong.")
                    created.append(dest)
                except Exception as error:
                    failures.append(f"Reels {i+1}: {error}")
                progress.progress((i + 1) / max(1, len(clips)))

            if created:
                zip_path = OUT / (Path(analysis["name"]).stem + "_ALL_REELS.zip")
                with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:
                    for path in created:
                        archive.write(path, arcname=path.name)
                st.session_state["all_reels_zip"] = str(zip_path)
                st.success(f"{len(created)} Reels berhasil dibuat.")
            if failures:
                st.warning("\n".join(failures))
            status.write("Proses pembuatan Reels selesai.")

    saved_zip = st.session_state.get("all_reels_zip")
    if saved_zip and Path(saved_zip).exists():
        zpath = Path(saved_zip)
        with open(zpath, "rb") as handle:
            st.download_button(
                "⬇️ DOWNLOAD SEMUA REELS (ZIP)", data=handle,
                file_name=zpath.name, mime="application/zip",
                use_container_width=True, key="download_zip"
            )

    st.divider()
    st.markdown("### 🎬 Pilih dan buat Reels satu per satu")
    for index, clip in enumerate(analysis["clips"]):
        start, end = clip["start"], clip["end"]
        target_duration = max(0.1, end - start)
        destination = OUT / (Path(analysis["name"]).stem + f"_reel_{index+1}.mp4")
        st.markdown(f"#### Highlight {index+1}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Activity Score", f"{clip['score']}/100")
        c2.metric("Durasi target", f"{target_duration:.1f} detik")
        c3.write(f"{start:.1f}s – {end:.1f}s")
        st.caption(clip["reason"])

        caption_value = st.text_area(
            "Edit caption Facebook Reels",
            value=clip.get("caption", make_reel_caption(index, clip["score"], analysis["name"])),
            height=120, key=f"caption_{Path(analysis['name']).stem}_{index}"
        )
        st.markdown("**Caption siap disalin**")
        st.code(caption_value, language=None)

        if st.button(
            f"✂️ BUAT / ULANGI REELS {index+1}",
            key=f"render_{Path(analysis['name']).stem}_{index}",
            use_container_width=True
        ):
            try:
                yolo_session = None
                if use_yolo:
                    with st.spinner("Memuat model YOLO..."):
                        yolo_session = get_yolo_session()
                with st.spinner("Membuat Reels 9:16 dan mengikuti kendaraan..."):
                    render_reel(
                        analysis["source"], start, end, destination,
                        watermark=add_watermark, session=yolo_session,
                        use_tracking=use_yolo
                    )
                st.success("REELS SELESAI — SIAP DIUNDUH!")
            except Exception as error:
                st.error("Gagal membuat Reels: " + str(error))

        if destination.exists() and destination.stat().st_size > 0:
            st.success("✅ REELS SELESAI — SIAP UPLOAD KE FACEBOOK")
            try:
                actual = probe_duration(destination)
                st.write(f"Durasi target: {target_duration:.2f} detik")
                st.write(f"Durasi hasil: {actual:.2f} detik")
            except Exception:
                st.warning("Durasi hasil belum dapat diperiksa.")
            st.video(str(destination))

            # Download MP4 setiap Reels
            try:
                with open(destination, "rb") as video_file:
                    st.download_button(
                        label=f"⬇️ DOWNLOAD REELS {index+1} (MP4)",
                        data=video_file, file_name=destination.name,
                        mime="video/mp4", use_container_width=True,
                        key=f"download_mp4_{destination.stem}"
                    )
            except Exception as error:
                st.error("Gagal menyiapkan download MP4: " + str(error))

            st.markdown("##### 🗓️ Jadwalkan Publikasi Facebook")
            st.caption("Zona waktu: WIB – Indonesia")
            schedule_date = st.date_input(
                "Tanggal publikasi", value=datetime.now(LOCAL_ZONE).date(),
                key=f"date_{destination.stem}"
            )
            schedule_clock = st.time_input(
                "Jam publikasi", value=time(19, 0), key=f"time_{destination.stem}"
            )
            scheduled_dt = datetime.combine(schedule_date, schedule_clock).replace(tzinfo=LOCAL_ZONE)
            st.info("Jadwal: " + scheduled_dt.strftime("%d-%m-%Y, %H:%M WIB"))
            schedule_key = "scheduled_" + destination.stem
            if st.session_state.get(schedule_key):
                st.success("✅ REELS SUDAH DIJADWALKAN")
                st.write("Waktu:", st.session_state[schedule_key])
            elif st.button(
                f"🗓️ SETUJUI & JADWALKAN REELS {index+1}",
                key=f"schedule_{destination.stem}", use_container_width=True
            ):
                now = datetime.now(LOCAL_ZONE)
                if scheduled_dt < now + timedelta(minutes=10):
                    st.error("Jadwal harus minimal 10 menit dari sekarang.")
                elif scheduled_dt > now + timedelta(days=180):
                    st.error("Jadwal tidak boleh lebih dari 6 bulan.")
                else:
                    try:
                        with st.spinner("Mengirim Reels dan jadwal ke Facebook..."):
                            publish_facebook_reel(destination, caption_value, scheduled_dt)
                        st.session_state[schedule_key] = scheduled_dt.strftime("%d-%m-%Y, %H:%M WIB")
                        st.success("JADWAL BERHASIL DIKIRIM KE FACEBOOK!")
                        st.rerun()
                    except Exception as error:
                        st.error("Gagal menjadwalkan Reels: " + str(error))

st.divider()
st.caption("EXOTIC DRIVE AI | Google Drive | YOLO Vehicle Detection | Free Motion Analysis | Vertical 1080 × 1920")
st.caption("Smart Object Tracking: YOLO membantu mengarahkan crop vertikal mengikuti kendaraan yang terdeteksi. Jika kendaraan tidak terdeteksi, crop kembali ke posisi terakhir/tengah.")
