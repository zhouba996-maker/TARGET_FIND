from __future__ import annotations

import base64
import json
import logging
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from core.types import BBox, ReferenceView

logger = logging.getLogger(__name__)


class TargetProfileStore:
    """Disk persistence for multi-view target templates (profiles).

    Each profile is stored in `profiles/<profile_id>/`:
      - meta.json   : name, timestamps, view metadata, recommended matching params
      - features.pt : precomputed YOLOE VPE, DINOv2 prototypes, and HSV histograms
      - view_i.jpg  : highlighted reference crop thumbnails
    Loading a saved profile restores all embeddings directly in ~10ms with zero re-encoding.
    """

    def __init__(self, root_dir: Path):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def save_profile(
        self,
        name: str,
        views: list[ReferenceView],
        params: Optional[dict] = None,
        text_prompt: str = "",
        text_pe: Optional[object] = None,
    ) -> dict:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("档案名称不能为空。")
        if not views and text_pe is None:
            raise ValueError("当前目标既没有特征图也没有文本提示词，请先录入后再保存。")

        profile_id = uuid.uuid4().hex[:8]
        pdir = self.root_dir / profile_id
        pdir.mkdir(parents=True, exist_ok=True)

        views_meta = []
        views_feats = []

        for idx, v in enumerate(views):
            thumb_name = f"view_{idx}.jpg"
            if v.ref_crop_bgr is not None and v.ref_crop_bgr.size > 0:
                cv2.imwrite(str(pdir / thumb_name), v.ref_crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

            views_meta.append(
                {
                    "view_id": v.view_id,
                    "mode": v.mode,
                    "bbox": list(v.ref_bbox.as_xyxy()) if v.ref_bbox else [0, 0, 10, 10],
                    "thumb_file": thumb_name,
                }
            )
            views_feats.append(
                {
                    "view_id": v.view_id,
                    "dino_prototypes": v.dino_prototypes,
                    "color_hist": v.color_hist,
                    "yoloe_vpe": v.yoloe_vpe.detach().cpu() if isinstance(v.yoloe_vpe, torch.Tensor) else None,
                }
            )

        meta = {
            "profile_id": profile_id,
            "name": clean_name,
            "created_at": time.time(),
            "view_count": len(views),
            "text_prompt": text_prompt.strip(),
            "params": params or {},
            "views": views_meta,
        }

        payload = {
            "views": views_feats,
            "text_pe": text_pe.detach().cpu() if isinstance(text_pe, torch.Tensor) else None,
        }
        (pdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        torch.save(payload, str(pdir / "features.pt"))
        logger.info("Saved target profile [%s] '%s' (views=%d, text='%s')", profile_id, clean_name, len(views), text_prompt)
        return self._format_summary(pdir, meta)

    def list_profiles(self) -> list[dict]:
        items = []
        for pdir in sorted(self.root_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not pdir.is_dir():
                continue
            meta_file = pdir / "meta.json"
            feat_file = pdir / "features.pt"
            if not meta_file.exists() or not feat_file.exists():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                items.append(self._format_summary(pdir, meta))
            except Exception as exc:
                logger.warning("Skipping corrupt profile %s: %s", pdir.name, exc)
        return items

    def load_profile(
        self,
        profile_id: str,
        device: str = "cuda:0",
    ) -> tuple[str, list[ReferenceView], dict, str, Optional[torch.Tensor]]:
        pdir = self.root_dir / profile_id
        meta_file = pdir / "meta.json"
        feat_file = pdir / "features.pt"
        if not meta_file.exists() or not feat_file.exists():
            raise FileNotFoundError(f"目标档案不存在: {profile_id}")

        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        loaded = torch.load(str(feat_file), map_location="cpu", weights_only=False)
        # Backward compatible with legacy list-only features.pt
        if isinstance(loaded, dict):
            feats_list = loaded.get("views", [])
            raw_tpe = loaded.get("text_pe")
        else:
            feats_list = loaded
            raw_tpe = None

        target_dev = torch.device(device if torch.cuda.is_available() else "cpu")
        text_pe = raw_tpe.to(target_dev) if isinstance(raw_tpe, torch.Tensor) else None
        text_prompt = meta.get("text_prompt", "")

        views: list[ReferenceView] = []
        for vmeta, vfeat in zip(meta.get("views", []), feats_list):
            thumb_path = pdir / vmeta.get("thumb_file", "")
            crop = cv2.imread(str(thumb_path)) if thumb_path.exists() else None
            bbox_vals = vmeta.get("bbox", [0, 0, 10, 10])
            vpe = vfeat.get("yoloe_vpe")
            if isinstance(vpe, torch.Tensor):
                vpe = vpe.to(target_dev)
            views.append(
                ReferenceView(
                    view_id=vmeta.get("view_id", uuid.uuid4().hex[:8]),
                    mode=vmeta.get("mode", "mask"),
                    ref_crop_bgr=crop,
                    ref_bbox=BBox(*bbox_vals),
                    dino_prototypes=np.asarray(vfeat["dino_prototypes"], dtype=np.float32),
                    color_hist=np.asarray(vfeat["color_hist"], dtype=np.float32),
                    yoloe_vpe=vpe,
                )
            )

        if not views and text_pe is None:
            raise ValueError("该档案中不包含有效特征或文本提示。")

        return meta.get("name", profile_id), views, meta.get("params", {}), text_prompt, text_pe

    def append_views_to_profile(
        self,
        profile_id: str,
        new_views: list[ReferenceView],
        max_views: int = 6,
    ) -> dict:
        """Append newly annotated feature views into an existing saved profile."""
        if not new_views:
            raise ValueError("当前目标没有可补充的特征。")
        pdir = self.root_dir / profile_id
        meta_file = pdir / "meta.json"
        feat_file = pdir / "features.pt"
        if not meta_file.exists() or not feat_file.exists():
            raise FileNotFoundError(f"目标档案不存在: {profile_id}")

        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        loaded = torch.load(str(feat_file), map_location="cpu", weights_only=False)
        if isinstance(loaded, dict):
            feats_list = list(loaded.get("views", []))
            raw_tpe = loaded.get("text_pe")
        else:
            feats_list = list(loaded)
            raw_tpe = None
        views_meta = list(meta.get("views", []))

        room = max_views - len(views_meta)
        if room <= 0:
            raise ValueError(f"该已有档案已满（最多 {max_views} 个特征），请先在档案库删减后再补充。")

        added = 0
        for v in new_views[:room]:
            thumb_name = f"view_{uuid.uuid4().hex[:6]}.jpg"
            if v.ref_crop_bgr is not None and v.ref_crop_bgr.size > 0:
                cv2.imwrite(str(pdir / thumb_name), v.ref_crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            views_meta.append(
                {
                    "view_id": v.view_id,
                    "mode": v.mode,
                    "bbox": list(v.ref_bbox.as_xyxy()) if v.ref_bbox else [0, 0, 10, 10],
                    "thumb_file": thumb_name,
                }
            )
            feats_list.append(
                {
                    "view_id": v.view_id,
                    "dino_prototypes": v.dino_prototypes,
                    "color_hist": v.color_hist,
                    "yoloe_vpe": v.yoloe_vpe.detach().cpu() if isinstance(v.yoloe_vpe, torch.Tensor) else None,
                }
            )
            added += 1

        meta["views"] = views_meta
        meta["view_count"] = len(views_meta)
        meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        torch.save({"views": feats_list, "text_pe": raw_tpe}, str(feat_file))
        logger.info("Appended %d views into profile [%s] (total=%d)", added, profile_id, len(views_meta))
        return self._format_summary(pdir, meta)

    def delete_profile(self, profile_id: str) -> bool:
        pdir = self.root_dir / profile_id
        if not pdir.exists() or not pdir.is_dir():
            return False
        shutil.rmtree(pdir, ignore_errors=True)
        logger.info("Deleted target profile [%s]", profile_id)
        return True

    def delete_profile_view(self, profile_id: str, view_id: str) -> Optional[dict]:
        """Remove one feature view from a saved profile; delete profile if no views remain."""
        pdir = self.root_dir / profile_id
        meta_file = pdir / "meta.json"
        feat_file = pdir / "features.pt"
        if not meta_file.exists() or not feat_file.exists():
            raise FileNotFoundError(f"目标档案不存在: {profile_id}")

        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        loaded = torch.load(str(feat_file), map_location="cpu", weights_only=False)
        if isinstance(loaded, dict):
            feats_list = list(loaded.get("views", []))
            raw_tpe = loaded.get("text_pe")
        else:
            feats_list = list(loaded)
            raw_tpe = None

        old_views = meta.get("views", [])
        new_views = []
        new_feats = []
        for vm, vf in zip(old_views, feats_list):
            if vm.get("view_id") == view_id:
                tpath = pdir / vm.get("thumb_file", "")
                if tpath.exists():
                    try:
                        tpath.unlink()
                    except OSError:
                        pass
                continue
            new_views.append(vm)
            new_feats.append(vf)

        if not new_views and raw_tpe is None:
            self.delete_profile(profile_id)
            return None

        meta["views"] = new_views
        meta["view_count"] = len(new_views)
        meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        torch.save({"views": new_feats, "text_pe": raw_tpe}, str(feat_file))
        logger.info("Removed view [%s] from profile [%s] (remaining=%d)", view_id, profile_id, len(new_views))
        return self._format_summary(pdir, meta)

    def search_similar(self, query: str) -> list[dict]:
        """Fuzzy match saved profiles by substring or 2-char n-gram / token overlap."""
        q = query.strip().lower()
        if not q:
            return []

        # Extract candidate terms: whitespace tokens + 2-char CJK/alnum n-grams
        raw_tokens = [t for t in q.replace("_", " ").replace("-", " ").split() if len(t) >= 2]
        ngrams = set(raw_tokens)
        compact = "".join(ch for ch in q if ch.isalnum())
        if len(compact) >= 2:
            ngrams.add(compact)
            for i in range(len(compact) - 1):
                ngrams.add(compact[i : i + 2])

        matches = []
        for pf in self.list_profiles():
            pname = pf["name"].lower()
            if q in pname or pname in q or any(tok in pname for tok in ngrams):
                matches.append(pf)
        return matches

    @staticmethod
    def _encode_thumb(tpath: Path) -> str:
        if not tpath.exists():
            return ""
        img = cv2.imread(str(tpath))
        if img is None or img.size == 0:
            return ""
        ch, cw = img.shape[:2]
        scale = min(96.0 / max(ch, cw), 1.0)
        small = cv2.resize(img, (max(16, int(cw * scale)), max(16, int(ch * scale))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return ""
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    @classmethod
    def _format_summary(cls, pdir: Path, meta: dict) -> dict:
        views_meta = meta.get("views", [])
        views_out = []
        for idx, vm in enumerate(views_meta):
            tpath = pdir / vm.get("thumb_file", "")
            views_out.append(
                {
                    "index": idx + 1,
                    "view_id": vm.get("view_id", ""),
                    "mode": vm.get("mode", "mask"),
                    "thumb": cls._encode_thumb(tpath),
                }
            )
        return {
            "profile_id": meta.get("profile_id", pdir.name),
            "name": meta.get("name", pdir.name),
            "view_count": meta.get("view_count", len(views_out)),
            "text_prompt": meta.get("text_prompt", ""),
            "created_at": meta.get("created_at", 0.0),
            "params": meta.get("params", {}),
            "thumb": views_out[0]["thumb"] if views_out else "",
            "views": views_out,
        }
