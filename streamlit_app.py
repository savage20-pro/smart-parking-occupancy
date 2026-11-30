# Smart Parking Occupancy Detection - Streamlit web app
# Student project (Deep Learning, Vizja University) - Emir Anis
# leadingindia.ai Teaching Project #84
import json
import os
import time

import numpy as np
import onnxruntime as ort
import requests
import streamlit as st
from PIL import Image, ImageDraw

IMG = 96                      # the model looks at every parking space as a 96x96 crop
HERE = os.path.dirname(os.path.abspath(__file__))
UNSURE = (0.35, 0.65)         # probabilities in this range are shown as "please check"
LOTS = {"pucpr": "PUCPR (large lot, 10th floor view)",
        "ufpr04": "UFPR04 (small lot, side view)",
        "ufpr05": "UFPR05 (medium lot, side view)"}
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GEMINI_MODELS = ["gemini-3.5-flash", "gemini-3.6-flash", "gemini-flash-latest"]


@st.cache_resource
def load_model():
    # the ONNX file is stored in 3 parts (GitHub web upload limit); join them in memory
    parts = sorted(f for f in os.listdir(os.path.join(HERE, "model")) if f.startswith("parking_model.onnx.part"))
    data = b"".join(open(os.path.join(HERE, "model", f), "rb").read() for f in parts)
    return ort.InferenceSession(data, providers=["CPUExecutionProvider"])


@st.cache_data
def load_layouts():
    with open(os.path.join(HERE, "layouts.json")) as f:
        return json.load(f)


@st.cache_data
def load_samples():
    with open(os.path.join(HERE, "samples", "samples.json")) as f:
        return json.load(f)


def get_secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name)


def analyze(image, spaces):
    """Crop every parking space from the camera frame and classify it (empty / occupied)."""
    img = image.convert("RGB")
    W, H = img.size
    crops, kept = [], []
    for sp in spaces:
        xs = [p[0] * W for p in sp["points"]]
        ys = [p[1] * H for p in sp["points"]]
        box = (max(0, int(min(xs))), max(0, int(min(ys))), min(W, int(max(xs)) + 1), min(H, int(max(ys)) + 1))
        if box[2] - box[0] < 5 or box[3] - box[1] < 5:
            continue
        crops.append(np.asarray(img.crop(box).resize((IMG, IMG)), dtype=np.float32))
        kept.append(sp)
    probs = load_model().run(None, {"image": np.stack(crops)})[0].ravel()
    return kept, probs


def zone_of(sp):
    """Left / centre / right part of the camera view, used to tell drivers where to go."""
    x = np.mean([p[0] for p in sp["points"]])
    return "left" if x < 1 / 3 else ("centre" if x < 2 / 3 else "right")


def draw(image, spaces, probs):
    img = image.convert("RGB").copy()
    W, H = img.size
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for sp, p in zip(spaces, probs):
        pts = [(q[0] * W, q[1] * H) for q in sp["points"]]
        if UNSURE[0] <= p <= UNSURE[1]:
            color = (255, 200, 0)          # yellow = unsure
        elif p > 0.5:
            color = (230, 40, 40)          # red = occupied
        else:
            color = (30, 200, 80)          # green = empty
        d.polygon(pts, fill=color + (90,), outline=color + (255,))
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


def basic_advice(free, total):
    """Simple rule-based text, shown only when the LLM is not available."""
    if free == 0:
        return "The lot is full: show 'FULL' on the entrance sign and send drivers to another parking."
    if free / total < 0.1:
        return f"Only {free} spaces are free: drivers should hurry, the operator can prepare the 'FULL' sign."
    return f"{free} of {total} spaces are free: it is worth coming. Unsure spaces should be checked by a person."


def ask_llm(summary):
    """Returns (text, model) or (None, reason). Only successful answers are cached."""
    key = get_secret("GEMINI_API_KEY")
    if not key:
        return None, "no GEMINI_API_KEY in the app secrets"
    try:
        return _ask_gemini(summary, key)
    except RuntimeError as e:
        return None, str(e)


@st.cache_data(ttl=3600, show_spinner=False)
def _ask_gemini(summary, key):
    prompt = ("You help drivers and the operator of a parking lot. A camera model counted the spaces: "
              f"{summary}. Write 3 short sentences: one for drivers (is it worth coming, which area to go to), "
              "one for the operator (any action, e.g. show 'FULL' on the entrance sign), and one reminding that "
              "unsure spaces should be checked by a person.")
    errors = []
    for attempt in range(2):                     # Gemini free tier is sometimes busy (HTTP 503/429)
        for model in GEMINI_MODELS:
            try:
                body = {"model": model, "max_tokens": 1000, "reasoning_effort": "low",
                        "messages": [{"role": "user", "content": prompt}]}
                r = requests.post(GEMINI_URL, headers={"Authorization": f"Bearer {key}"}, timeout=30, json=body)
                if r.status_code == 400:        # some models do not accept reasoning_effort
                    body.pop("reasoning_effort")
                    r = requests.post(GEMINI_URL, headers={"Authorization": f"Bearer {key}"}, timeout=30, json=body)
                if r.status_code == 200:
                    text = r.json()["choices"][0]["message"]["content"]
                    if text and text.strip():
                        return text.strip(), model
                    errors.append(f"{model}: empty answer")
                else:
                    errors.append(f"{model}: HTTP {r.status_code}")
            except Exception as e:
                errors.append(f"{model}: {type(e).__name__}")
        time.sleep(3)
    raise RuntimeError("; ".join(errors[-3:]))   # exceptions are not cached, so the next visit tries again


st.set_page_config(page_title="Smart Parking", page_icon="🅿️", layout="wide")
st.title("🅿️ Smart Parking Occupancy Detection")
st.write("A fixed camera looks at a parking lot. The model checks every marked space and shows which ones are free, "
         "so drivers know where to park before they arrive.")
st.caption("Student project (Deep Learning, Vizja University) by Emir Anış — prototype on the public PKLot dataset. "
           "A person must check unsure results.")

layouts, samples = load_layouts(), load_samples()
lot = st.selectbox("Camera / parking lot", list(LOTS), format_func=lambda k: LOTS[k])
mode = st.radio("Camera frame", ["Use a sample frame from this camera", "Upload a frame from this camera"], horizontal=True)

image = None
spaces_layout, truth = layouts[lot], None
if mode.startswith("Use"):
    options = [s for s in samples if s["source"] == lot]
    pick = st.selectbox("Sample frame", options, format_func=lambda s: f"{s['weather']} — {s['time']}")
    image = Image.open(os.path.join(HERE, "samples", pick["file"]))
    spaces_layout = pick["layout"]          # space positions marked for this camera position
    truth = (pick["true_free"], pick["spaces"])
else:
    up = st.file_uploader("Camera frame (JPG/PNG, same camera position as the selected lot)", type=["jpg", "jpeg", "png"])
    if up is not None:
        try:
            image = Image.open(up)
            w, h = image.size
            if abs(w / h - 16 / 9) > 0.05:
                st.warning(f"This image is {w}×{h}. The space positions were marked on 16:9 frames from this camera, "
                           "so the result may be wrong for other images.")
        except Exception:
            st.error("This file could not be opened as an image.")
            image = None

if image is not None:
    spaces, probs = analyze(image, spaces_layout)
    occupied = probs > 0.5
    unsure = (probs >= UNSURE[0]) & (probs <= UNSURE[1])
    total, free = len(probs), int((~occupied).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Spaces", total)
    c2.metric("Free", free)
    c3.metric("Occupied", total - free)
    c4.metric("Unsure (check)", int(unsure.sum()))

    if truth:
        st.caption(f"Ground truth for this sample frame (PKLot labels): {truth[0]} free of {truth[1]} spaces.")
    st.image(draw(image, spaces, probs), caption="Green = free, red = occupied, yellow = unsure", width="stretch")

    zones = {}
    for sp, occ in zip(spaces, occupied):
        z = zone_of(sp)
        zones.setdefault(z, [0, 0])
        zones[z][0] += 1
        zones[z][1] += int(not occ)
    st.write("**Free spaces by area:** " + ", ".join(f"{z}: {zones[z][1]}/{zones[z][0]}" for z in ["left", "centre", "right"] if z in zones))

    summary = (f"{LOTS[lot]}; {total} spaces, {free} free ({free / total:.0%}), {int(unsure.sum())} unsure; "
               "free by area: " + ", ".join(f"{z} {zones[z][1]} of {zones[z][0]}" for z in zones))
    st.subheader("Advice (LLM)")
    with st.spinner("Asking the LLM..."):
        text, info = ask_llm(summary)
    if text:
        st.write(text)
        st.caption(f"Model: {info} (Google Gemini API)")
    else:
        st.write(basic_advice(free, total))
        st.caption(f"The LLM is not available right now ({info}), so this is a simple automatic text. Try again later.")

with st.expander("About the model"):
    st.markdown(
        "- **Data:** PKLot (UFPR, Brazil) — camera frames from 3 parking lots in sunny, cloudy and rainy weather. "
        "Every space was cut out of the frame and labelled empty / occupied. Train, validation and test frames come "
        "from **different days**.\n"
        "- **Models compared:** pretrained YOLOv8n car detector (no training), a small CNN (baseline) and "
        "MobileNetV2 transfer learning (used in this app).\n"
        "- **How it works:** the positions of the spaces are marked once per camera; every new frame is cut into "
        "spaces and each space is classified.\n"
        "- **Limitations:** works only for the cameras whose spaces are marked. If the camera moves, the spaces must be "
        "marked again (this happened in the UFPR04 data: with the old marks the free count was wrong). Night and snow "
        "are not in the data. Yellow spaces must be checked by a person.")
