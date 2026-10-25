"""Kontrak data: nama kelas, nama fitur, dan skema kolom CSV.

Satu-satunya sumber kebenaran untuk nama kolom. Semua modul lain
mengimpor konstanta dari sini agar mode webcam dan video identik.
"""
from __future__ import annotations

# Empat kelas penelitian (urutan = urutan perekaman webcam).
CLASSES: tuple[str, ...] = ("tegak", "kepala_maju", "membungkuk", "miring")

# Fase data. Kalibrasi BUKAN sampel berlabel.
PHASE_CALIBRATION = "calibration"
PHASE_SAMPLE = "sample"

SOURCE_WEBCAM = "webcam"
SOURCE_VIDEO = "video"

# Nama dasar fitur geometris (tanpa prefiks). Lihat utils/geometry.py.
FEATURE_NAMES: tuple[str, ...] = (
    "nose_shoulder_vdist_norm",
    "nose_shoulder_hoffset_norm",
    "ear_shoulder_width_ratio",
    "shoulder_angle_deg",
    "ear_shoulder_vdist_norm",
)
# Fitur yang bergantung pada landmark telinga.
EAR_FEATURES: tuple[str, ...] = ("ear_shoulder_width_ratio", "ear_shoulder_vdist_norm")

RAW_FEATURE_COLUMNS: list[str] = [f"raw_{f}" for f in FEATURE_NAMES]
CAL_FEATURE_COLUMNS: list[str] = [f"cal_{f}" for f in FEATURE_NAMES]

# Landmark MediaPipe Pose yang dipakai (nama sesuai enum PoseLandmark).
LANDMARK_NAMES: tuple[str, ...] = (
    "NOSE", "LEFT_EAR", "RIGHT_EAR", "LEFT_SHOULDER", "RIGHT_SHOULDER",
)

# Kolom metadata yang ada di setiap CSV fitur berlabel (raw & calibrated).
METADATA_COLUMNS: list[str] = [
    "participant_id",
    "session_id",
    "sample_id",          # kunci relasi raw <-> calibrated (unik global)
    "label",
    "phase",
    "frame_index",        # indeks frame pada sumber (video/segmen webcam)
    "timestamp_seconds",  # waktu frame relatif awal sumber/segmen
    "source_mode",        # webcam | video
    "source_video",       # nama file video (mode video) atau "" (webcam)
    "source_segment",     # id segmen sumber; dipakai cek kebocoran kalibrasi
    "frame_width",
    "frame_height",
    "schema_version",
    "feature_version",
    "calibration_version",
    "landmark_quality",   # visibilitas minimum landmark wajib (0..1)
    "is_valid_frame",     # 1 = lolos kebijakan kualitas
    "ear_features_valid", # 1 = fitur telinga dapat dihitung
]

RAW_DATASET_COLUMNS: list[str] = METADATA_COLUMNS + RAW_FEATURE_COLUMNS
CAL_DATASET_COLUMNS: list[str] = METADATA_COLUMNS + CAL_FEATURE_COLUMNS

# Kolom landmark mentah (koordinat ternormalisasi MediaPipe) untuk diagnostik.
LANDMARK_COLUMNS: list[str] = [
    f"lm_{name.lower()}_{axis}" for name in LANDMARK_NAMES for axis in ("x", "y", "vis")
]

# CSV diagnostik (staging): SEMUA frame yang diproses, valid maupun ditolak.
DIAGNOSTIC_COLUMNS: list[str] = (
    METADATA_COLUMNS + ["rejection_reason"] + RAW_FEATURE_COLUMNS + LANDMARK_COLUMNS
)

# Kunci yang harus unik pada dataset berlabel.
UNIQUE_FRAME_KEY: list[str] = ["participant_id", "session_id", "label", "source_segment", "frame_index"]

COLUMN_DTYPES: dict[str, str] = {
    "participant_id": "str", "session_id": "str", "sample_id": "str",
    "label": "str", "phase": "str", "frame_index": "int",
    "timestamp_seconds": "float", "source_mode": "str", "source_video": "str",
    "source_segment": "str", "frame_width": "int", "frame_height": "int",
    "schema_version": "str", "feature_version": "str",
    "calibration_version": "str", "landmark_quality": "float",
    "is_valid_frame": "int", "ear_features_valid": "int",
    **{c: "float" for c in RAW_FEATURE_COLUMNS + CAL_FEATURE_COLUMNS},
}

# Pembacaan CSV dengan tipe teks yang eksplisit (hindari "001" -> 1).
STR_COLUMNS = [c for c, t in COLUMN_DTYPES.items() if t == "str"]


def make_sample_id(participant_id: str, session_id: str, label: str,
                   source_segment: str, frame_index: int) -> str:
    return f"{participant_id}_{session_id}_{label}_{source_segment}_{int(frame_index):07d}"


def read_csv_typed(path):
    """Membaca CSV pipeline dengan kolom teks sebagai string."""
    import pandas as pd

    df = pd.read_csv(path, dtype={c: str for c in STR_COLUMNS}, keep_default_na=True)
    for c in STR_COLUMNS:
        if c in df.columns:
            df[c] = df[c].fillna("")
    return df
