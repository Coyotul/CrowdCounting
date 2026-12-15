from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from streamlit import runtime as st_runtime

if __name__ == "__main__" and not st_runtime.exists():
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(PROJECT_ROOT), env.get("PYTHONPATH", "")]).strip(os.pathsep)
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]],
        env=env,
        check=False,
    )
    raise SystemExit(0)

import h5py
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.evaluation.evaluate_model import upsample_density_map
from src.models import load_checkpoint, predict_density
from src.ui.helpers import (
    compute_density_quadrants,
    draw_crowd_points,
    make_blended_overlay,
    make_colored_heatmap,
)
from src.ui.inference import find_model_paths, preprocess_rgb


@st.cache_data(show_spinner=False)
def load_manifest(part: str) -> pd.DataFrame:
    path = PROJECT_ROOT / "data" / "processed" / "manifests" / f"{part}_manifest.csv"
    if not path.exists():
        st.error(f"Nu s-a gasit fisierul: {path}")
        return pd.DataFrame()
    df = pd.read_csv(path)
    return df[df["is_valid"]].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_json_file(path_str: str) -> dict:
    path = Path(path_str)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data(show_spinner=False)
def load_sample(img_rel: str, h5_rel: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img_path = PROJECT_ROOT / img_rel
    h5_path = PROJECT_ROOT / h5_rel

    img = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    with h5py.File(h5_path, "r") as hf:
        density = np.asarray(hf["density"], dtype=np.float32)
        points = np.asarray(hf["points"], dtype=np.float32) if "points" in hf else np.empty((0, 2), dtype=np.float32)
    return img, density, points


@st.cache_resource(show_spinner=False)
def load_cached_pytorch_model(ckpt_path_str: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_checkpoint(ckpt_path_str, device=device)
    return model


@st.cache_resource(show_spinner=False)
def load_cached_onnx_session(onnx_path_str: str):
    import onnxruntime as ort

    return ort.InferenceSession(onnx_path_str, providers=["CPUExecutionProvider"])


def run_cached_inference(img_rgb: np.ndarray, part: str, backend: str) -> tuple[np.ndarray, float, float]:
    paths = find_model_paths(PROJECT_ROOT, part)
    if backend == "ONNX" and "onnx" in paths:
        from src.models.csrnet import DOWNSAMPLE_FACTOR

        session = load_cached_onnx_session(str(paths["onnx"]))
        x = preprocess_rgb(img_rgb)
        h, w = x.shape[-2:]
        pad_h = (-h) % DOWNSAMPLE_FACTOR
        pad_w = (-w) % DOWNSAMPLE_FACTOR
        if pad_h or pad_w:
            x = np.pad(x, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)), mode="constant")
        t0 = time.perf_counter()
        (out,) = session.run(["density"], {"image": x})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out_map = np.maximum(out[0, 0], 0.0)[: max(1, -(-h // DOWNSAMPLE_FACTOR)), : max(1, -(-w // DOWNSAMPLE_FACTOR))]
        pred_count = float(out_map.sum())
        return upsample_density_map(out_map, img_rgb.shape[:2]), pred_count, elapsed_ms

    model = load_cached_pytorch_model(str(paths["pth"]))
    tensor = torch.from_numpy(preprocess_rgb(img_rgb))
    t0 = time.perf_counter()
    pred_ds, pred_count = predict_density(model, tensor, clamp_negative=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return upsample_density_map(pred_ds.numpy(), img_rgb.shape[:2]), pred_count, elapsed_ms


def main() -> None:
    st.set_page_config(
        page_title="Crowd Counting — CSRNet",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("Sistem de Numarare si Estimare a Densitatii de Multimi")
    st.caption("Analiza Continutului Imaginilor | Constantin Florin-George & Jugaru Cosmin-Alexandru")

    tabs = st.tabs([
        "Testare Imagine (CSRNet)",
        "Inspectie Dataset",
        "Metrici, Baseline & Grafice",
    ])

    # tab 1: live image upload & prediction
    with tabs[0]:
        st.subheader("Incarca o imagine pentru estimare CSRNet")

        col_cfg1, col_cfg2 = st.columns(2)
        with col_cfg1:
            model_part = st.selectbox(
                "Model antrenat",
                ["part_A", "part_B"],
                format_func=lambda x: "Part A (aglomeratii mari)" if x == "part_A" else "Part B (strada / moderat)",
            )
        avail = find_model_paths(PROJECT_ROOT, model_part)
        backend = "ONNX" if "onnx" in avail else "PyTorch"
        up_cmap = "jet"
        with col_cfg2:
            up_alpha = st.slider("Transparenta overlay", 0.0, 1.0, 0.65, 0.05, key="up_alpha")

        up = st.file_uploader("Alege o imagine (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
        if up is not None:
            user_img = np.asarray(Image.open(up).convert("RGB"), dtype=np.uint8)
            if not avail:
                st.error(f"Nu exista model antrenat in checkpoints/{model_part}/.")
            else:
                with st.spinner("Se calculeaza harta de densitate..."):
                    pred_density_map, pred_count, inf_ms = run_cached_inference(user_img, model_part, backend)

                heatmap, norm = make_colored_heatmap(pred_density_map, colormap_name=up_cmap)
                overlay = make_blended_overlay(user_img, heatmap, norm, alpha=up_alpha)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Persoane estimate", f"{pred_count:.1f}")
                m2.metric("Numar rotunjit", f"{int(round(pred_count))}")
                m3.metric("Timp inferenta", f"{inf_ms:.1f} ms")
                m4.metric("Rezolutie", f"{user_img.shape[1]}x{user_img.shape[0]}")

                v1, v2, v3 = st.columns(3)
                v1.image(user_img, caption="Imagine originala", width="stretch")
                v2.image(heatmap, caption=f"Harta densitate CSRNet ({up_cmap})", width="stretch")
                v3.image(overlay, caption=f"Suprapunere (alpha={up_alpha:.2f})", width="stretch")

                with st.expander("Distributie spatiala pe cadrane (2x2)"):
                    quads = compute_density_quadrants(pred_density_map)
                    q1, q2, q3, q4 = st.columns(4)
                    q1.metric("Stanga-Sus", f"{quads['top_left']:.1f}", f"{quads['pct_top_left']:.1f}%")
                    q2.metric("Dreapta-Sus", f"{quads['top_right']:.1f}", f"{quads['pct_top_right']:.1f}%")
                    q3.metric("Stanga-Jos", f"{quads['bottom_left']:.1f}", f"{quads['pct_bottom_left']:.1f}%")
                    q4.metric("Dreapta-Jos", f"{quads['bottom_right']:.1f}", f"{quads['pct_bottom_right']:.1f}%")

    # tab 2: dataset inspection + optional model comparison
    with tabs[1]:
        with st.sidebar:
            st.subheader("Selectie Date (Dataset)")
            part = st.radio(
                "Subset",
                ["part_A", "part_B"],
                format_func=lambda x: "Part A (aglomerat, rezolutii diferite)" if x == "part_A" else "Part B (strada, rezolutie fixa)",
            )

            df = load_manifest(part)
            if df.empty:
                st.warning("Nu exista date preprocesate.")
                st.stop()

            split = st.selectbox("Split", ["all", "train", "val", "test"])
            if split != "all":
                df = df[df["assigned_split"] == split].reset_index(drop=True)

            if "sample_idx" not in st.session_state:
                st.session_state.sample_idx = 0

            c_prev, c_rand, c_next = st.columns(3)
            if c_prev.button("Inapoi", width="stretch"):
                st.session_state.sample_idx = (st.session_state.sample_idx - 1) % len(df)
            if c_rand.button("Aleator", width="stretch"):
                st.session_state.sample_idx = random.randint(0, len(df) - 1)
            if c_next.button("Inainte", width="stretch"):
                st.session_state.sample_idx = (st.session_state.sample_idx + 1) % len(df)

            st.session_state.sample_idx = min(st.session_state.sample_idx, len(df) - 1)
            selected_idx = st.selectbox(
                f"Imagine ({len(df)} in lista)",
                options=range(len(df)),
                index=st.session_state.sample_idx,
                format_func=lambda i: f"{Path(df.iloc[i]['image_path']).name} ({int(df.iloc[i]['clean_count'])} pers)",
            )
            st.session_state.sample_idx = selected_idx

            st.markdown("---")
            st.subheader("Afisare")
            colormap_name = st.selectbox("Colormap", ["jet", "viridis", "magma", "plasma"], index=0)
            alpha = st.slider("Transparenta overlay", 0.0, 1.0, 0.65, 0.05)
            show_pts = st.checkbox("Afiseaza puncte GT", value=True)
            dot_radius = st.slider("Raza puncte (px)", 1, 4, 2) if show_pts else 2
            ds_avail = find_model_paths(PROJECT_ROOT, part)
            run_pred_ds = st.checkbox("Ruleaza predictie CSRNet", value=bool(ds_avail), disabled=not bool(ds_avail))

        rec = df.iloc[st.session_state.sample_idx]
        img, density, points = load_sample(rec["clean_image_path"], rec["density_path"])

        heatmap, norm = make_colored_heatmap(density, colormap_name=colormap_name)
        overlay = make_blended_overlay(img, heatmap, norm, alpha=alpha)
        img_with_points = draw_crowd_points(img, points, radius=dot_radius) if show_pts else img

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Numar persoane GT", f"{int(rec['clean_count'])}")
        c2.metric("Integrala H5", f"{float(density.sum()):.2f}")
        if run_pred_ds and ds_avail:
            pred_map, pred_c, pred_ms = run_cached_inference(img, part, "ONNX" if "onnx" in ds_avail else "PyTorch")
            c3.metric("Predictie CSRNet", f"{pred_c:.1f}", f"{pred_c - float(rec['clean_count']):+.1f}")
            c4.metric("Timp / Rezolutie", f"{pred_ms:.0f} ms | {int(rec['width'])}x{int(rec['height'])}")
        else:
            diff = abs(float(density.sum()) - float(rec["clean_count"]))
            c3.metric("Diferenta masa", f"{diff:.5f}")
            c4.metric("Rezolutie", f"{int(rec['width'])}x{int(rec['height'])}")
            pred_map = None

        col1, col2, col3, col4 = st.columns(4)
        col1.image(img, caption="Imagine originala", width="stretch")
        col2.image(img_with_points, caption=f"Puncte GT ({len(points)})", width="stretch")
        col3.image(heatmap, caption=f"GT Densitate ({colormap_name})", width="stretch")
        if pred_map is not None:
            pred_hm, _ = make_colored_heatmap(pred_map, colormap_name=colormap_name)
            col4.image(pred_hm, caption=f"CSRNet Densitate ({pred_c:.1f})", width="stretch")
        else:
            col4.image(overlay, caption=f"Suprapunere GT (alpha={alpha:.2f})", width="stretch")

        with st.expander("Distributie pe cadrane (grila 2x2)"):
            quads = compute_density_quadrants(density)
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Stanga-Sus", f"{quads['top_left']:.1f}", f"{quads['pct_top_left']:.1f}%")
            q2.metric("Dreapta-Sus", f"{quads['top_right']:.1f}", f"{quads['pct_top_right']:.1f}%")
            q3.metric("Stanga-Jos", f"{quads['bottom_left']:.1f}", f"{quads['pct_bottom_left']:.1f}%")
            q4.metric("Dreapta-Jos", f"{quads['bottom_right']:.1f}", f"{quads['pct_bottom_right']:.1f}%")

    # tab 3: baseline & CSRNet test evaluation
    with tabs[2]:
        st.subheader("Comparatie CSRNet vs Baseline pe Test Set")
        b_data = load_json_file(str(PROJECT_ROOT / "data" / "processed" / "manifests" / "baseline_benchmark.json"))

        c_p1, c_p2 = st.columns(2)
        for col, part_key, label in [(c_p1, "part_A", "Part A (182 imagini test)"), (c_p2, "part_B", "Part B (316 imagini test)")]:
            with col:
                st.write(f"**{label}**")
                rows = []
                if b_data and part_key in b_data:
                    for name, d in b_data[part_key].get("baselines", {}).items():
                        rows.append({
                            "Metoda": name,
                            "MAE": d.get("mae", 0.0),
                            "RMSE": d.get("rmse", 0.0),
                            "NAE": d.get("nae", 0.0),
                        })
                eval_data = load_json_file(str(PROJECT_ROOT / "checkpoints" / part_key / f"eval_{part_key}_test.json"))
                if eval_data:
                    rows.append({
                        "Metoda": f"CSRNet (epoch {eval_data.get('epoch', '?')})",
                        "MAE": eval_data.get("mae", 0.0),
                        "RMSE": eval_data.get("rmse", 0.0),
                        "NAE": eval_data.get("nae", 0.0),
                    })
                if rows:
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                if eval_data:
                    st.caption(
                        f"GAME(0)={eval_data.get('game_0')} | GAME(1)={eval_data.get('game_1')} | "
                        f"GAME(2)={eval_data.get('game_2')} | GPU FPS={eval_data.get('fps')}"
                    )

        st.markdown("---")
        fig_part = st.radio("Grafice pentru subset", ["part_A", "part_B"], horizontal=True)
        fig_dir = PROJECT_ROOT / "checkpoints" / fig_part / "figures"
        if fig_dir.is_dir():
            f1, f2 = st.columns(2)
            for idx, fname in enumerate([
                f"training_curves_{fig_part}.png",
                f"baseline_vs_csrnet_{fig_part}.png",
                f"predictions_scatter_{fig_part}.png",
                f"qualitative_samples_{fig_part}.png",
            ]):
                fpath = fig_dir / fname
                if fpath.is_file():
                    (f1 if idx % 2 == 0 else f2).image(str(fpath), width="stretch")


if __name__ == "__main__":
    main()
