import streamlit as st
import numpy as np
from PIL import Image, ImageDraw
import plotly.graph_objects as go

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Urine Strip Analyzer", layout="centered")

# ---------------- FONT ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sarabun:wght@300;400;600&display=swap');
html, body, [class*="css"] {
    font-family: 'Sarabun', sans-serif;
}
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.title("🧪 ระบบวิเคราะห์แถบตรวจปัสสาวะ")
st.write("Glucose / Protein (Cybow 2GP)")
st.info("⚠️ โปรแกรมนี้เป็นเพียงการตรวจคัดกรองเบื้องต้น ไม่ใช่การวินิจฉัยโรค")

# ---------------- INPUT ----------------
col1, col2 = st.columns(2)
with col1:
    source = st.radio("แหล่งที่มาของภาพ", ["อัปโหลดภาพ", "ใช้กล้องถ่ายภาพ"])
with col2:
    test_type = st.selectbox("เลือกชนิดการตรวจ", ["Glucose", "Protein"])

image = None
if source == "อัปโหลดภาพ":
    uploaded = st.file_uploader("อัปโหลดภาพแถบตรวจ", type=["jpg", "png", "jpeg"])
    if uploaded:
        image = Image.open(uploaded)
else:
    cam = st.camera_input("จัดแถบตรวจให้อยู่ในภาพแล้วถ่าย")
    if cam:
        image = Image.open(cam)

# ---------------- COLOR REFERENCES (HSV) ----------------
# H: 0–180, S/V: 0–255 (เรียงตามระดับความรุนแรง)

glucose_ref = {
    "ปกติ": (102, 120, 187),
    "20-30%": (60, 90, 152),
    "40-60%": (35, 120, 128),
    "70-80%": (20, 120, 124),
    ">90%": (10, 140, 129)
}

protein_ref = {
    "ปกติ": (40, 150, 162),
    "10-20%": (45, 140, 167),
    "30-40%": (50, 120, 161),
    "50-60%": (60, 100, 143),
    "70-80%": (75, 80, 155),
    ">90%": (90, 60, 151)
}

risk_map = {
    "ปกติ": 10,
    "10-20%": 20,
    "20-30%": 30,
    "30-40%": 40,
    "40-60%": 55,
    "50-60%": 60,
    "70-80%": 80,
    ">90%": 95
}

# ---------------- FUNCTIONS ----------------
def rgb_to_hsv_np(rgb):
    rgb = rgb / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.max(rgb, axis=-1)
    cmin = np.min(rgb, axis=-1)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta != 0

    h[(cmax == r) & mask] = ((g - b) / delta % 6)[(cmax == r) & mask]
    h[(cmax == g) & mask] = ((b - r) / delta + 2)[(cmax == g) & mask]
    h[(cmax == b) & mask] = ((r - g) / delta + 4)[(cmax == b) & mask]

    h = h * 30  # 0–180
    s = np.where(cmax == 0, 0, delta / cmax) * 255
    v = cmax * 255

    return np.stack([h, s, v], axis=-1)


def avg_hsv(img):
    hsv = rgb_to_hsv_np(np.array(img))
    return np.mean(hsv.reshape(-1, 3), axis=0)


def match_color(sample, ref_dict):
    sample = np.array(sample)
    return min(ref_dict, key=lambda k: np.linalg.norm(sample - np.array(ref_dict[k])))


def calc_risk(sample, ref_dict, level):
    """
    % จะเปลี่ยนตามตำแหน่งของ HSV ระหว่าง reference
    """
    keys = list(ref_dict.keys())
    idx = keys.index(level)

    sample = np.array(sample)
    ref_now = np.array(ref_dict[level])

    if idx < len(keys) - 1:
        ref_next = np.array(ref_dict[keys[idx + 1]])
    else:
        ref_next = ref_now

    dist_now = np.linalg.norm(sample - ref_now)
    dist_total = np.linalg.norm(ref_next - ref_now)

    ratio = 0 if dist_total == 0 else min(1.0, dist_now / dist_total)

    base = risk_map[level]
    dynamic_range = 15   # % ที่ขยับได้ภายใน 1 ระดับ

    return round(min(100, base + ratio * dynamic_range), 1)


def gauge(risk, test_type):
    color = "#4da3ff" if test_type == "Glucose" else "#f4c430"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk,
        number={'suffix': "%"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': color},
            'steps': [
                {'range': [0, 30], 'color': "#d4f4dd"},
                {'range': [30, 60], 'color': "#fff3cd"},
                {'range': [60, 100], 'color': "#f8d7da"}
            ]
        }
    ))
    fig.update_layout(height=300)
    return fig


def advice(level):
    if level == "ปกติ":
        return "✅ ดื่มน้ำให้เพียงพอ ออกกำลังกายสม่ำเสมอ"
    elif level in ["10-20%", "20-30%"]:
        return "⚠️ ควรควบคุมอาหารและพักผ่อนให้เพียงพอ"
    elif level in ["30-40%", "40-60%", "50-60%"]:
        return "⚠️⚠️ ควรตรวจซ้ำและปรึกษาบุคลากรทางการแพทย์"
    else:
        return "🚨 ความเสี่ยงสูง ควรพบแพทย์"

# ---------------- PROCESS ----------------
if image:
    image = image.convert("RGB")
    w, h = image.size

    st.subheader("ปรับตำแหน่งกรอบสแกนสี")

    box_size = st.slider("ขนาดกรอบ (%)", 10, 60, 30)
    x_pos = st.slider("ตำแหน่งแนวนอน", 0, w, w // 2)
    y_pos = st.slider("ตำแหน่งแนวตั้ง", 0, h, h // 2)

    bw = int(w * box_size / 100)
    bh = int(h * box_size / 100)

    x1 = max(0, min(w - bw, x_pos - bw // 2))
    y1 = max(0, min(h - bh, y_pos - bh // 2))
    x2, y2 = x1 + bw, y1 + bh

    roi = image.crop((x1, y1, x2, y2))

    draw = ImageDraw.Draw(image)
    draw.rectangle([x1, y1, x2, y2], outline="red", width=4)

    st.image(image, use_container_width=True)

    hsv = avg_hsv(roi)
    ref = glucose_ref if test_type == "Glucose" else protein_ref

    level = match_color(hsv, ref)
    risk = calc_risk(hsv, ref, level)

    st.subheader(f"ผลการตรวจ: {level}")
    st.plotly_chart(gauge(risk, test_type), use_container_width=True)
    st.write(f"**ความเสี่ยงโดยประมาณ: {risk}%**")
    st.caption(f"HSV → H={hsv[0]:.1f}, S={hsv[1]:.1f}, V={hsv[2]:.1f}")
    st.success(advice(level))
