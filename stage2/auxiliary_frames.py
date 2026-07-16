"""COLMAP auxiliary-frame localization against a fixed keyframe model."""

from pathlib import Path
import shutil
import subprocess


def register_auxiliary_frames(database: Path, image_dir: Path, keyframe_model: Path,
                              output_model: Path, fixed_camera_params: bool = True) -> dict:
    output_model.parent.mkdir(parents=True, exist_ok=True)
    work_db = output_model.parent / "auxiliary.db"
    shutil.copy2(database, work_db)
    command = ["colmap", "image_registrator", "--database_path", str(work_db),
               "--input_path", str(keyframe_model), "--output_path", str(output_model)]
    if fixed_camera_params:
        command += ["--Mapper.ba_refine_focal_length", "false",
                    "--Mapper.ba_refine_principal_point", "false",
                    "--Mapper.ba_refine_extra_params", "false"]
    proc = subprocess.run(command, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-1000:] + proc.stderr[-3000:])
    return {"database": str(work_db), "model": str(output_model),
            "global_bundle_adjustment": False}
