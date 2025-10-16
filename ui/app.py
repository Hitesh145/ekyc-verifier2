import streamlit as st
import requests

st.set_page_config(page_title="eKYC Verifier", layout="centered")
st.title("🔐 eKYC Identity & Forgery Checker")

st.markdown("Upload two facial images to verify identity and detect manipulation.")

col1, col2 = st.columns(2)
with col1:
    file1 = st.file_uploader("Face Image 1", type=["jpg", "jpeg", "png"])
with col2:
    file2 = st.file_uploader("Face Image 2", type=["jpg", "jpeg", "png"])

if file1 and file2:
    if st.button("Verify"):
        files = {
            "file1": (file1.name, file1.getvalue(), file1.type),
            "file2": (file2.name, file2.getvalue(), file2.type)
        }
        try:
            response = requests.post("http://127.0.0.1:8000/verify", files=files)
            if response.status_code == 200:
                result = response.json()
                st.success("✅ Verification Complete")
                match_score = result["match_score"]
                liveness_score = result["liveness_score"]
                authenticity = result["authenticity"]

                st.metric("Match Score", match_score)
                st.metric("Liveness Score", liveness_score)
                st.metric("Authenticity", authenticity)


                 # 🧠 Match Score Interpretation
                if match_score > 0.8:
                    st.info("🧬 Faces likely belong to the same person.")
                elif match_score > 0.5:
                    st.warning("⚠️ Faces may belong to the same person, but confidence is low.")
                else:
                    st.error("❌ Faces likely belong to different people.")

                # 🔐 Liveness Score Interpretation
                if liveness_score > 0.5:
                    st.info("🟢 Face appears live and authentic.")
                else:
                    st.warning("🔴 Face may be spoofed or manipulated (e.g., photo, mask, deepfake).")

            else:
                st.error("❌ Error: " + response.json().get("error", "Unknown issue"))
        except Exception as e:
            st.error(f"❌ Failed to connect to API: {e}")