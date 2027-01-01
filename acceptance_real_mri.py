"""Exercise the volumetric API with a real prepared MRI case and research checkpoint."""
import argparse
import json
import tempfile
import uuid
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import segmentation_service
from database import Base
from models import ApiKey
from volumetric_router import create_volumetric_router


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True, help="Prepared case directory")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    segmentation_service.MODEL_TUMOR_PATH = args.checkpoint.resolve()
    segmentation_service.MODEL_TUMOR_VERSION = args.checkpoint.name
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.report.parent, prefix="accept-", ignore_cleanup_errors=True) as temp:
        root = Path(temp)
        engine = create_engine(f"sqlite:///{(root / 'test.db').as_posix()}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(engine)
        factory = sessionmaker(bind=engine, expire_on_commit=False)
        with factory() as db:
            key = ApiKey(id=uuid.uuid4(), name="local-acceptance", key_hash=uuid.uuid4().hex, is_active=True)
            db.add(key)
            db.commit()

        def get_db():
            with factory() as db:
                yield db

        app = FastAPI()
        app.include_router(create_volumetric_router(
            require_api_key=lambda: key, get_db=get_db, session_factory_getter=lambda: factory,
            storage_root=root / "storage",
        ))
        image = nib.load(str(args.case / "image.nii"))
        metadata = json.loads((args.case / "metadata.json").read_text(encoding="utf-8"))
        names = {"T1": "t1", "T1ce": "t1ce", "T2": "t2", "FLAIR": "flair"}
        with ExitStack() as stack:
            files = {}
            for index, modality in enumerate(metadata["modalities_in_channel_order"]):
                path = root / (modality + ".nii")
                volume = nib.Nifti1Image(np.asarray(image.dataobj[..., index]), image.affine, image.header.copy())
                nib.save(volume, str(path))
                files[names[modality]] = (path.name, stack.enter_context(path.open("rb")))
            with TestClient(app) as client:
                response = client.post("/api/v1/analyze-nifti?wait=true", data={"task": "tumor"}, files=files)
                response.raise_for_status()
                result = response.json()
                if result.get("status") != "completed":
                    raise RuntimeError(f"Analysis did not complete: {result.get('status')}")
                scene = client.get(f"/api/v1/analyses/{result['analysis_id']}/scene")
                scene.raise_for_status()
                structures = scene.json()["structures"]
                if not structures:
                    raise RuntimeError("No tumour meshes were produced for this example.")
                brain_present = any(s["id"] == "anatomy_0" for s in structures)
                if not brain_present:
                    raise RuntimeError("The estimated brain surface was not generated.")
                mesh = client.get(structures[0]["mesh_url"])
                mesh.raise_for_status()
                if mesh.content[:4] != b"glTF":
                    raise RuntimeError("Mesh response was not a GLB.")
                report = {"status": result["status"], "task": result["task"],
                          "checkpoint": args.checkpoint.name, "mesh_count": len(structures),
                          "estimated_brain_surface": brain_present,
                          "mesh_download_verified": True, "tumor_volume_cm3": result["tumor_volume_cm3"]}
        engine.dispose()
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
