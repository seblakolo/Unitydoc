"""
pose_detector.py — Jeu de Choregraphie pour L'Arene
Charge les poses de reference depuis macarena_poses.json,
joue macarena.mp4 en fond, synchronise l'evaluation de la pose
du joueur (webcam) avec la pose attendue, affiche le score en
temps reel et envoie les donnees via OSC vers Unity.
"""

import cv2
import json
import sys
import subprocess
import os
import bisect
import mediapipe as mp
import numpy as np
from pythonosc import udp_client
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import pygame

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
OSC_IP = "127.0.0.1"
OSC_PORT = 7000
SEUIL_VALIDATION = 60  # % minimum pour valider
VIDEO_PATH = "macarena.mp4"
AUDIO_PATH = "macarena_audio.wav"
POSES_PATH = "macarena_poses.json"
MODEL_PATH = "pose_landmarker.task"
GAME_DURATION = 45.0  # duree du jeu en secondes

# Landmarks utilises pour le scoring
LANDMARK_INDICES = [11, 12, 13, 14, 15, 16, 23, 24]

# Resolution webcam (plus bas = plus rapide)
CAM_W, CAM_H = 640, 480


def load_reference_poses(path: str) -> dict:
    """Charge les poses de reference depuis le JSON."""
    with open(path, "r") as f:
        data = json.load(f)
    print(f"Poses chargees: {len(data['frames'])} frames, duree {data['duration']}s")
    return data


def build_pose_index(ref_data: dict):
    """Pre-indexe les poses par timestamp pour lookup rapide (bisect)."""
    timestamps = []
    poses = []
    for frame in ref_data["frames"]:
        if frame["landmarks"]:
            timestamps.append(frame["timestamp"])
            poses.append(frame["landmarks"])
    return timestamps, poses


def get_reference_pose_fast(timestamps, poses, t):
    """Lookup O(log n) de la pose la plus proche du timestamp t."""
    if not timestamps:
        return None
    idx = bisect.bisect_left(timestamps, t)
    if idx == 0:
        return poses[0]
    if idx >= len(timestamps):
        return poses[-1]
    # Choisir le plus proche entre idx-1 et idx
    if (t - timestamps[idx - 1]) <= (timestamps[idx] - t):
        return poses[idx - 1]
    return poses[idx]


def calculate_score(player_landmarks, ref_landmarks):
    """Compare la pose du joueur aux landmarks de reference."""
    if not ref_landmarks:
        return 0
    total = 0
    count = 0
    for idx in LANDMARK_INDICES:
        str_idx = str(idx)
        if str_idx in ref_landmarks and idx < len(player_landmarks):
            ref = ref_landmarks[str_idx]
            lm = player_landmarks[idx]
            dx = lm.x - ref["x"]
            dy = lm.y - ref["y"]
            dist = np.sqrt(dx * dx + dy * dy)
            total += max(0, 1 - dist * 4)
            count += 1
    return round((total / count) * 100) if count > 0 else 0


def draw_reference_skeleton(frame, ref_landmarks, color=(0, 150, 255)):
    """Dessine le squelette de reference sur le frame."""
    if not ref_landmarks:
        return
    h, w, _ = frame.shape
    points = {}
    for idx in LANDMARK_INDICES:
        str_idx = str(idx)
        if str_idx in ref_landmarks:
            ref = ref_landmarks[str_idx]
            px, py = int(ref["x"] * w), int(ref["y"] * h)
            points[idx] = (px, py)
            cv2.circle(frame, (px, py), 8, color, -1)

    connections = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12), (11, 23), (12, 24)]
    for a, b in connections:
        if a in points and b in points:
            cv2.line(frame, points[a], points[b], color, 3)


def draw_player_skeleton(frame, landmarks):
    """Dessine le squelette du joueur."""
    h, w, _ = frame.shape
    points = {}
    for idx in LANDMARK_INDICES:
        if idx < len(landmarks):
            lm = landmarks[idx]
            px, py = int(lm.x * w), int(lm.y * h)
            points[idx] = (px, py)
            cv2.circle(frame, (px, py), 5, (0, 255, 0), -1)

    connections = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12), (11, 23), (12, 24)]
    for a, b in connections:
        if a in points and b in points:
            cv2.line(frame, points[a], points[b], (0, 255, 0), 2)


def extract_audio(video_path: str, audio_path: str):
    """Extrait l'audio du fichier video en WAV via ffmpeg."""
    if os.path.exists(audio_path):
        return
    print(f"Extraction audio de {video_path}...")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le",
             "-ar", "44100", "-ac", "2", audio_path],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        print(f"Audio extrait: {audio_path}")
    except FileNotFoundError:
        print("ATTENTION: ffmpeg non trouve. Installe-le avec: brew install ffmpeg")
        print("Le jeu fonctionnera sans musique.")
    except subprocess.CalledProcessError:
        print("ATTENTION: extraction audio echouee. Le jeu fonctionnera sans musique.")


def main():
    # OSC client
    osc_client = udp_client.SimpleUDPClient(OSC_IP, OSC_PORT)

    # Extraire l'audio si necessaire
    extract_audio(VIDEO_PATH, AUDIO_PATH)

    # Init audio
    audio_available = False
    if os.path.exists(AUDIO_PATH):
        pygame.mixer.init(frequency=44100, size=-16, channels=2)
        pygame.mixer.music.load(AUDIO_PATH)
        audio_available = True
        print("Audio charge avec succes")

    # Charger les poses de reference
    try:
        ref_data = load_reference_poses(POSES_PATH)
    except FileNotFoundError:
        print(f"Erreur: {POSES_PATH} introuvable. Lance d'abord extract_poses.py")
        sys.exit(1)

    # Pre-indexer les poses pour lookup rapide
    pose_timestamps, pose_list = build_pose_index(ref_data)

    # Init MediaPipe
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.PoseLandmarkerOptions(base_options=base_options)
    detector = vision.PoseLandmarker.create_from_options(options)

    # Webcam — resolution reduite pour la performance
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print("Erreur: impossible d'ouvrir la webcam")
        sys.exit(1)

    # Video de reference
    video_ref = cv2.VideoCapture(VIDEO_PATH)
    if not video_ref.isOpened():
        print(f"Erreur: impossible d'ouvrir {VIDEO_PATH}")
        sys.exit(1)

    video_fps = video_ref.get(cv2.CAP_PROP_FPS)

    # Etat du jeu
    playing = False
    start_time = 0.0
    scores = []
    score_actuel = 0
    player_landmarks = None
    jeu_termine = False
    video_frame_idx = -1  # frame video courante pour lecture sequentielle
    cached_thumb = None   # vignette video en cache
    frame_count = 0       # compteur pour skipper la detection 1 frame sur 2

    # Taille de la vignette video (coin haut-droit)
    THUMB_W, THUMB_H = 240, 180

    print("=== L'Arene - Choregraphie Macarena ===")
    print("Appuie sur ESPACE pour commencer, Q pour quitter")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # ── Ecran de fin ──
        if jeu_termine:
            moyenne = round(sum(scores) / len(scores)) if scores else 0
            osc_client.send_message("/game_over", 1)
            osc_client.send_message("/final_score", moyenne)

            cv2.putText(frame, f"SCORE FINAL: {moyenne}%", (w // 2 - 200, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 100), 4)
            cv2.putText(frame, "ESPACE = recommencer | Q = quitter",
                        (w // 2 - 250, h // 2 + 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow("Arene Choreographie - MACARENA", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                if audio_available:
                    pygame.mixer.music.stop()
                video_ref.set(cv2.CAP_PROP_POS_FRAMES, 0)
                video_frame_idx = -1
                cached_thumb = None
                playing = False
                jeu_termine = False
                scores = []
                score_actuel = 0
                player_landmarks = None
            elif key == ord('q'):
                break
            continue

        # ── Ecran d'attente ──
        if not playing:
            cv2.putText(frame, "MACARENA", (w // 2 - 150, h // 2 - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 200, 255), 4)
            cv2.putText(frame, "Appuie sur ESPACE pour commencer",
                        (w // 2 - 250, h // 2 + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow("Arene Choreographie - MACARENA", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                playing = True
                start_time = time.time()
                video_ref.set(cv2.CAP_PROP_POS_FRAMES, 0)
                video_frame_idx = -1
                cached_thumb = None
                if audio_available:
                    pygame.mixer.music.play()
                osc_client.send_message("/game_start", 1)
                print("C'est parti !")
            elif key == ord('q'):
                break
            continue

        # ── Jeu en cours ──
        elapsed = time.time() - start_time

        # Fin de la video
        if elapsed >= GAME_DURATION:
            if audio_available:
                pygame.mixer.music.stop()
            jeu_termine = True
            continue

        # Lire la video sequentiellement (bien plus rapide que seek)
        target_frame = int(elapsed * video_fps)
        while video_frame_idx < target_frame:
            ret_vid, video_frame = video_ref.read()
            video_frame_idx += 1
            if not ret_vid:
                break
        # Mettre a jour la vignette seulement toutes les ~3 frames video
        if ret_vid and video_frame is not None and (target_frame % 3 == 0 or cached_thumb is None):
            cached_thumb = cv2.resize(video_frame, (THUMB_W, THUMB_H))

        # Pose de reference au timestamp actuel (bisect rapide)
        ref_pose = get_reference_pose_fast(pose_timestamps, pose_list, elapsed)

        # Detection du joueur (1 frame sur 2 pour la perf)
        frame_count += 1
        if frame_count % 2 == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = detector.detect(mp_image)

            if results.pose_landmarks:
                player_landmarks = results.pose_landmarks[0]
                score_actuel = calculate_score(player_landmarks, ref_pose)
                scores.append(score_actuel)
            else:
                player_landmarks = None
                score_actuel = 0

        if player_landmarks is not None:
            draw_player_skeleton(frame, player_landmarks)

        # Dessiner le squelette de reference
        draw_reference_skeleton(frame, ref_pose)

        # Incrustation vignette video (coin haut-droit, coins arrondis)
        if cached_thumb is not None:
            th, tw = cached_thumb.shape[:2]
            if tw <= w and th <= h:
                x_start = w - tw - 8
                y_start = 8
                radius = 18
                # Masque coins arrondis
                mask = np.zeros((th, tw), dtype=np.uint8)
                cv2.rectangle(mask, (radius, 0), (tw - radius, th), 255, -1)
                cv2.rectangle(mask, (0, radius), (tw, th - radius), 255, -1)
                cv2.circle(mask, (radius, radius), radius, 255, -1)
                cv2.circle(mask, (tw - radius, radius), radius, 255, -1)
                cv2.circle(mask, (radius, th - radius), radius, 255, -1)
                cv2.circle(mask, (tw - radius, th - radius), radius, 255, -1)
                # Appliquer le masque
                roi = frame[y_start:y_start + th, x_start:x_start + tw]
                mask3 = cv2.merge([mask, mask, mask])
                blended = np.where(mask3 == 255, cached_thumb, roi)
                frame[y_start:y_start + th, x_start:x_start + tw] = blended
                # Bordure arrondie
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in contours:
                    c[:, :, 0] += x_start
                    c[:, :, 1] += y_start
                    cv2.drawContours(frame, [c], -1, (0, 200, 255), 2)

        # ── HUD ──
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 80), (w, h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

        # Score
        couleur_score = (0, 255, 0) if score_actuel >= SEUIL_VALIDATION else (0, 100, 255)
        cv2.putText(frame, f"Score: {score_actuel}%",
                    (20, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 1, couleur_score, 3)

        # Moyenne en cours
        if scores:
            moy = round(sum(scores) / len(scores))
            cv2.putText(frame, f"Moy: {moy}%",
                        (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        # Barre de progression
        progress = elapsed / GAME_DURATION
        bar_x = 250
        bar_w = w - bar_x - 20
        cv2.rectangle(frame, (bar_x, h - 55), (bar_x + bar_w, h - 35), (100, 100, 100), -1)
        cv2.rectangle(frame, (bar_x, h - 55),
                      (bar_x + int(bar_w * progress), h - 35), (0, 200, 255), -1)

        # Timer
        remaining = GAME_DURATION - elapsed
        cv2.putText(frame, f"{remaining:.0f}s",
                    (bar_x + bar_w + 5, h - 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # OSC
        osc_client.send_message("/score", score_actuel)
        osc_client.send_message("/elapsed", round(elapsed, 2))
        osc_client.send_message("/progress", round(progress, 3))

        cv2.imshow("Arene Choreographie - MACARENA", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    if audio_available:
        pygame.mixer.music.stop()
        pygame.mixer.quit()
    cap.release()
    video_ref.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
