"""
extract_poses.py — Extraction des poses de reference depuis macarena.mp4
Utilise MediaPipe PoseLandmarker pour extraire les landmarks frame par frame
et genere macarena_poses.json avec timestamps et coordonnees normalisees.
"""

import cv2
import json
import sys
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Landmarks d'interet (haut du corps + hanches)
LANDMARK_INDICES = [11, 12, 13, 14, 15, 16, 23, 24]
LANDMARK_NAMES = {
    11: "epaule_gauche", 12: "epaule_droite",
    13: "coude_gauche",  14: "coude_droit",
    15: "poignet_gauche", 16: "poignet_droit",
    23: "hanche_gauche", 24: "hanche_droite",
}

# Extraction a N fps (pas besoin de chaque frame de la video)
EXTRACT_FPS = 10


def extract_poses(video_path: str, model_path: str, output_path: str):
    # Init MediaPipe
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.PoseLandmarkerOptions(base_options=base_options)
    detector = vision.PoseLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Erreur: impossible d'ouvrir {video_path}")
        sys.exit(1)

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / video_fps
    frame_interval = max(1, int(video_fps / EXTRACT_FPS))

    print(f"Video: {video_path}")
    print(f"  FPS: {video_fps:.1f}, Frames: {total_frames}, Duree: {duration:.1f}s")
    print(f"  Extraction a {EXTRACT_FPS} fps (1 frame sur {frame_interval})")

    poses_data = {
        "video": video_path,
        "video_fps": video_fps,
        "extract_fps": EXTRACT_FPS,
        "duration": round(duration, 3),
        "landmark_indices": LANDMARK_INDICES,
        "landmark_names": LANDMARK_NAMES,
        "frames": []
    }

    frame_num = 0
    extracted = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_num % frame_interval == 0:
            timestamp = frame_num / video_fps

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = detector.detect(mp_image)

            frame_data = {
                "frame": frame_num,
                "timestamp": round(timestamp, 3),
                "landmarks": None
            }

            if results.pose_landmarks:
                landmarks = results.pose_landmarks[0]
                lm_dict = {}
                for idx in LANDMARK_INDICES:
                    if idx < len(landmarks):
                        lm = landmarks[idx]
                        lm_dict[str(idx)] = {
                            "x": round(lm.x, 4),
                            "y": round(lm.y, 4),
                            "z": round(lm.z, 4),
                            "visibility": round(lm.visibility, 4),
                            "name": LANDMARK_NAMES[idx]
                        }
                frame_data["landmarks"] = lm_dict

            poses_data["frames"].append(frame_data)
            extracted += 1

            if extracted % 50 == 0:
                print(f"  {extracted} frames extraites ({timestamp:.1f}s / {duration:.1f}s)")

        frame_num += 1

    cap.release()

    # Filtrer les frames sans detection
    frames_with_pose = sum(1 for f in poses_data["frames"] if f["landmarks"])
    frames_without = extracted - frames_with_pose
    print(f"\nExtraction terminee:")
    print(f"  {extracted} frames extraites")
    print(f"  {frames_with_pose} avec pose detectee")
    print(f"  {frames_without} sans detection")

    with open(output_path, "w") as f:
        json.dump(poses_data, f, indent=2)

    print(f"\nFichier sauvegarde: {output_path}")


if __name__ == "__main__":
    extract_poses(
        video_path="macarena.mp4",
        model_path="pose_landmarker.task",
        output_path="macarena_poses.json"
    )
