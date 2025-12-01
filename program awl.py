# ============================================================
#   SURVEY ANALYSIS: DESCRIPTIVE STATISTICS + CORRELATION
#   FINAL VERSION — Complete, Professional, Pink-Purple Theme
#   Enhanced with Auto-Detection, Calculation, and Correlation Options
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import io

# Try to import lottie, provide fallback if not available
try:
    from streamlit_lottie import st_lottie
    import requests

    def load_lottie(url):
        try:
            r = requests.get(url, timeout=6)
            if r.status_code == 200:
                return r.json()
        except Exception:
            return None
        return None

    LOTTIE_AVAILABLE = True
except Exception:
    LOTTIE_AVAILABLE = False

    def st_lottie(json_obj, height=None):
        return None

    def load_lottie(url):
        return None

# -------------------------
# Styling / Theme
# -------------------------
def apply_theme():
    st.set_page_config(page_title="Survey Data Analysis", layout="wide")
    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(160deg,#FF6FB5 0%,#8E44AD 100%); color: #fff; }
        .stSidebar { background: #8E44AD; color: #fff; }
        .card {
            background: rgba(255,255,255,0.18);
            padding: 14px; border-radius: 12px; margin-bottom:10px;
            color: white;
        }
        .big-num { font-size:26px; font-weight:700; color:white; margin:0; }
        .small-label { font-size:13px; color: #f8f0fb; margin:0; }
        .title-text { color: white; text-align:center; font-size:30px; font-weight:800; margin-bottom:10px; }
        .profile-name { color:white; text-align:center; font-weight:600; margin-top:6px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

# -------------------------
# Robust file loader (CSV/Excel) with auto-clean
# -------------------------
def load_file(uploaded):
    # Read uploaded file into pandas DataFrame robustly
    name = uploaded.name.lower()
    try:
        if name.endswith(".csv"):
            # Try common encodings / delimiters
            content = uploaded.read()
            # Try default
            try:
                df = pd.read_csv(io.BytesIO(content))
            except Exception:
                # Try semicolon
                try:
                    df = pd.read_csv(io.BytesIO(content), sep=';')
                except Exception:
                    # Try tab
                    df = pd.read_csv(io.BytesIO(content), sep='\t', engine='python')
        elif name.endswith(".xlsx") or name.endswith(".xls"):
            # Use openpyxl for xlsx
            df = pd.read_excel(uploaded, engine="openpyxl")
        else:
            st.error("❌ Format tidak didukung. Gunakan CSV atau Excel (.xlsx/.xls).")
            return None
    except Exception as e:
        st.error(f"⚠️ Error membaca file: {e}")
        return None

    # Cleanup: drop completely empty rows/columns, reset index
    try:
        df = df.dropna(axis=0, how='all')
        df = df.dropna(axis=1, how='all')
        df = df.reset_index(drop=True)
    except Exception:
        pass

    # Try to coerce numeric-like columns that are strings into numbers (safe)
    for c in df.columns:
        # if most values can be numeric, convert
        if df[c].dtype == 'object':
            try:
                coerced = pd.to_numeric(df[c].str.replace(',', '.'), errors='coerce')
                # if a good portion becomes numeric, replace column
                if coerced.notna().sum() >= (len(df) * 0.6):
                    df[c] = coerced
            except Exception:
                continue

    return df

# -------------------------
# Detect columns
# -------------------------
def detect_columns(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    return numeric_cols, categorical_cols

# -------------------------
# Statistic helpers
# -------------------------
def compute_descriptive_stats(df, cols):
    records = []
    for col in cols:
        if col in df.select_dtypes(include=[np.number]).columns:
            s = df[col].dropna()
            mode_val = s.mode().iloc[0] if not s.mode().empty else np.nan
            rec = {
                "Variable": col,
                "Mean": round(s.mean(), 2),
                "Median": round(s.median(), 2),
                "Mode": mode_val,
                "Min": s.min(),
                "Max": s.max(),
                "Std Dev": round(s.std(ddof=1), 2),
                "Skewness": round(s.skew(), 2),
                "Kurtosis": round(s.kurtosis(), 2),
                "N": int(s.count())
            }
        else:
            # categorical summary
            if df[col].dropna().empty:
                rec = {"Variable": col, "Mean": "N/A", "Median": "N/A", "Mode": "N/A", "Min": "N/A", "Max": "N/A", "Std Dev": "N/A", "Skewness": "N/A", "Kurtosis": "N/A", "N": 0}
            else:
                mode_val = df[col].mode().iloc[0] if not df[col].mode().empty else np.nan
                rec = {
                    "Variable": col,
                    "Mean": "N/A",
                    "Median": "N/A",
                    "Mode": mode_val,
                    "Min": "N/A",
                    "Max": "N/A",
                    "Std Dev": "N/A",
                    "Skewness": "N/A",
                    "Kurtosis": "N/A",
                    "N": int(df[col].dropna().count())
                }
        records.append(rec)
    return pd.DataFrame.from_records(records).set_index("Variable")

# -------------------------
# Pearson assumptions check (robust)
# -------------------------
def check_pearson_assumptions(x, y):
    assumptions = {}
    x = pd.Series(x).dropna()
    y = pd.Series(y).dropna()
    # Normality: use Shapiro only for n <= 5000, else use skew/kurtosis rule
    try:
        if len(x) <= 5000 and len(y) <= 5000:
            _, p_x = stats.shapiro(x)
            _, p_y = stats.shapiro(y)
            assumptions['normal'] = (p_x > 0.05) and (p_y > 0.05)
        else:
            # fallback: check skewness and kurtosis near 0
            assumptions['normal'] = (abs(x.skew()) < 1) and (abs(y.skew()) < 1)
    except Exception:
        assumptions['normal'] = False

    # Linearity: check Pearson r magnitude (not definitive, but indicative)
    try:
        r_pear = stats.pearsonr(x, y)[0]
        assumptions['linear'] = abs(r_pear) >= 0.3  # 0.3 as minimal indicator of linearity
    except Exception:
        assumptions['linear'] = False
        r_pear = np.nan

    # Homoscedasticity: use simple Levene test
    try:
        _, p_levene = stats.levene(x, y)
        assumptions['homoscedastic'] = p_levene > 0.05
    except Exception:
        assumptions['homoscedastic'] = False

    # Outliers: IQR method
    def no_extreme_outliers(series):
        s = series.dropna()
        if s.empty:
            return True
        Q1 = np.percentile(s, 25)
        Q3 = np.percentile(s, 75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        out = s[(s < lower) | (s > upper)]
        return out.empty

    assumptions['no_extreme_outliers'] = no_extreme_outliers(x) and no_extreme_outliers(y)

    # Interval/ratio: assume numeric columns satisfy this
    assumptions['interval_ratio'] = True

    overall = all(assumptions.values())
    return assumptions, overall, r_pear

# -------------------------
# Display helpers
# -------------------------
def stat_card(title, value):
    st.markdown(
        f"""
        <div class="card">
            <p class="small-label" style="text-align:center;">{title}</p>
            <p class="big-num" style="text-align:center;">{value}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Detailed show stats function (full-table view, histogram/boxplot buttons)
def show_stats(df, col):
    st.subheader(f"📌 Statistik untuk **{col}**")

    # 1. Full data table for this column
    st.markdown("### 📄 Data Mentah (Semua Nilai Kolom)")
    try:
        raw_df = pd.DataFrame({col: df[col]})
        st.dataframe(raw_df, use_container_width=True)
    except Exception:
        st.write("Tidak dapat menampilkan data mentah untuk kolom ini.")

    st.markdown("---")

    # 2. Summary statistics table
    st.markdown("### 🔢 Ringkasan Statistik")
    if col in df.select_dtypes(include=[np.number]).columns:
        s = df[col].dropna()
        stats_table = pd.DataFrame({
            "Statistic": ["Mean", "Median", "Mode", "Min", "Max", "Std Dev", "Skewness", "Kurtosis", "N"],
            "Value": [
                round(s.mean(), 2),
                round(s.median(), 2),
                s.mode().iloc[0] if not s.mode().empty else "N/A",
                s.min() if not s.empty else "N/A",
                s.max() if not s.empty else "N/A",
                round(s.std(ddof=1), 2) if not s.empty else "N/A",
                round(s.skew(), 2) if not s.empty else "N/A",
                round(s.kurtosis(), 2) if not s.empty else "N/A",
                int(s.count())
            ]
        })
    else:
        s = df[col].dropna()
        stats_table = pd.DataFrame({
            "Statistic": ["Mode", "Unique Values", "Most Frequent", "Most Frequent (%)", "N"],
            "Value": [
                s.mode().iloc[0] if not s.mode().empty else "N/A",
                s.nunique() if not s.empty else 0,
                s.value_counts().index[0] if not s.value_counts().empty else "N/A",
                round((s.value_counts().iloc[0] / len(df)) * 100, 2) if not s.value_counts().empty else "N/A",
                int(s.count())
            ]
        })
    st.dataframe(stats_table, use_container_width=True)

    st.markdown("---")

    # 3. Frequency table
    st.markdown("### 📊 Tabel Frekuensi & Persentase")
    freq = df[col].value_counts(dropna=False).reset_index()
    freq.columns = ["Value", "Frequency"]
    freq["Percent (%)"] = round((freq["Frequency"] / len(df)) * 100, 2)
    st.dataframe(freq, use_container_width=True)

    st.markdown("---")

    # 4. Plots (buttons)
    col1, col2 = st.columns(2)
    with col1:
        if st.button(f"📈 Tampilkan Histogram ({col})"):
            fig, ax = plt.subplots(figsize=(7, 3.5))
            if col in df.select_dtypes(include=[np.number]).columns:
                sns.histplot(df[col].dropna(), kde=True, ax=ax, color="#FF6FB5")
            else:
                sns.countplot(data=df, x=col, order=df[col].value_counts().index, ax=ax, color="#FF6FB5")
            ax.set_title(f"Histogram / Countplot — {col}")
            st.pyplot(fig)
    with col2:
        if st.button(f"📦 Tampilkan Boxplot ({col})"):
            if col in df.select_dtypes(include=[np.number]).columns:
                fig2, ax2 = plt.subplots(figsize=(7, 2.2))
                sns.boxplot(x=df[col].dropna(), ax=ax2, color="#8E44AD")
                ax2.set_title(f"Boxplot — {col}")
                st.pyplot(fig2)
            else:
                st.warning("Boxplot tidak berlaku untuk data kategorikal.")

# -------------------------
# Dataset overview
# -------------------------
def data_overview(df):
    st.subheader("📊 Overview Dataset")
    num_rows, num_cols = df.shape
    c1, c2, c3 = st.columns(3)
    with c1:
        stat_card("Jumlah Baris", num_rows)
    with c2:
        stat_card("Jumlah Kolom", num_cols)
    with c3:
        stat_card("Missing Values", int(df.isnull().sum().sum()))
    numeric_cols, categorical_cols = detect_columns(df)
    st.markdown(f"**Kolom Numerik ({len(numeric_cols)}):** {', '.join(numeric_cols) if numeric_cols else '—'}")
    st.markdown(f"**Kolom Kategorikal ({len(categorical_cols)}):** {', '.join(categorical_cols) if categorical_cols else '—'}")

# -------------------------
# Interpret correlation (text)
# -------------------------
def interpret_text(r, method, var_x, var_y, pval=None):
    # human-friendly interpretation
    if np.isnan(r):
        return "Nilai korelasi tidak dapat dihitung."
    strength = "lemah" if abs(r) < 0.3 else ("sedang" if abs(r) < 0.7 else "kuat")
    direction = "positif" if r > 0 else ("negatif" if r < 0 else "tidak ada arah")
    sig_text = ""
    if pval is not None:
        sig_text = "signifikan secara statistik" if pval < 0.05 else "tidak signifikan secara statistik"
    return f"Korelasi {method} antara {var_x} dan {var_y} bernilai {round(r,3)} ({direction}, {strength}). {sig_text}."

# -------------------------
# Main app
# -------------------------
def main():
    apply_theme()

    # Lottie assets (if available)
    dash_anim = load_lottie("https://assets4.lottiefiles.com/packages/lf20_ydo1amjm.json") if LOTTIE_AVAILABLE else None
    stats_anim = load_lottie("https://assets2.lottiefiles.com/packages/lf20_jcikwtux.json") if LOTTIE_AVAILABLE else None
    corr_anim = load_lottie("https://assets3.lottiefiles.com/packages/lf20_xlmz9xwm.json") if LOTTIE_AVAILABLE else None
    profile_anim = load_lottie("https://assets4.lottiefiles.com/packages/lf20_8gdcqn3k.json") if LOTTIE_AVAILABLE else None

    st.sidebar.title("Survey Data Analysis")
    st.sidebar.markdown("Upload dataset → pilih halaman → jalankan analisis.")
    page = st.sidebar.radio("", ["🏠 Dashboard", "👥 Group Profile", "📈 Descriptive Statistics", "🔗 Association Test"])

    # ---------------- Dashboard ----------------
    if page == "🏠 Dashboard":
        st.markdown("<div class='title-text'>Survey Data Analysis App</div>", unsafe_allow_html=True)
        if dash_anim:
            st_lottie(dash_anim, height=260)
        st.write("Gunakan menu di sidebar untuk upload dataset dan menjalankan analisis.")
        st.info("Format file yang didukung: CSV / XLSX / XLS. Pastikan file rapi: header di baris pertama, tidak ada merged cells.")

    # ---------------- Profile ----------------

   elif page == "👥 Group Profile":
    st.markdown("<div class='title-text'>Group Profile</div>", unsafe_allow_html=True)
    if profile_anim:
        st_lottie(profile_anim, height=200)

    st.subheader("✏️ Input Data Anggota")

    col_in1, col_in2, col_in3 = st.columns(3)

    # ---- INPUT ----
    with col_in1:
        name1 = st.text_input("Jeanny Sherenita")
        nim1 = st.text_input("004202400049")

    with col_in2:
        name2 = st.text_input("Lasmaida Harianja")
        nim2 = st.text_input("004202400123")

    with col_in3:
        name3 = st.text_input("Mutia Anggraini")
        nim3 = st.text_input("004202400084")

    # ---- CSS ----
    st.markdown("""
        <style>
            .profile-card {
                background: rgba(255, 255, 255, 0.12);
                padding: 25px;
                border-radius: 22px;
                text-align: center;
                backdrop-filter: blur(12px);
                box-shadow: 0 12px 25px rgba(0,0,0,0.25);
                border: 1px solid rgba(255,255,255,0.25);
            }
            .profile-pic {
                width: 170px;
                height: 170px;
                object-fit: cover;
                border-radius: 50%;
                border: 4px solid #ffb3ef;
            }
            .profile-name {
                font-size: 22px;
                font-weight: 800;
                color: #fff;
            }
            .profile-nim {
                font-size: 17px;
                color: #f7e6ff;
            }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("🌟 Profil Anggota – Aesthetic Glow Edition")

    col1, col2, col3 = st.columns(3)

    # ---- CARD 1 ----
    with col1:
        st.markdown('<div class="profile-card">', unsafe_allow_html=True)
        st.image("images/member1.jpg", width=170, caption="", use_column_width=False)
        st.markdown(f"<p class='profile-name'>{name1 or 'Nama Member 1'}</p>", unsafe_allow_html=True)
        st.markdown(f"<p class='profile-nim'>NIM: {nim1 or '-'}</p>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ---- CARD 2 ----
    with col2:
        st.markdown('<div class="profile-card">', unsafe_allow_html=True)
        st.image("images/member2.jpg", width=170, caption="", use_column_width=False)
        st.markdown(f"<p class='profile-name'>{name2 or 'Nama Member 2'}</p>", unsafe_allow_html=True)
        st.markdown(f"<p class='profile-nim'>NIM: {nim2 or '-'}</p>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ---- CARD 3 ----
    with col3:
        st.markdown('<div class="profile-card">', unsafe_allow_html=True)
        st.image("images/member3.jpg", width=170, caption="", use_column_width=False)
        st.markdown(f"<p class='profile-name'>{name3 or 'Nama Member 3'}</p>", unsafe_allow_html=True)
        st.markdown(f"<p class='profile-nim'>NIM: {nim3 or '-'}</p>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)


    # ---- PROFILE CARDS ----
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="profile-card">', unsafe_allow_html=True)
        st.markdown(f'<img src="images/member1.jpg" class="profile-pic" />', unsafe_allow_html=True)
        st.markdown(f"<p class='profile-name'>{name1 or 'Nama Member 1'}</p>", unsafe_allow_html=True)
        st.markdown(f"<p class='profile-nim'>NIM: {nim1 or '-'}</p>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="profile-card">', unsafe_allow_html=True)
        st.markdown(f'<img src="images/member2.jpg" class="profile-pic" />', unsafe_allow_html=True)
        st.markdown(f"<p class='profile-name'>{name2 or 'Nama Member 2'}</p>", unsafe_allow_html=True)
        st.markdown(f"<p class='profile-nim'>NIM: {nim2 or '-'}</p>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="profile-card">', unsafe_allow_html=True)
        st.markdown(f'<img src="images/member3.jpg" class="profile-pic" />', unsafe_allow_html=True)
        st.markdown(f"<p class='profile-name'>{name3 or 'Nama Member 3'}</p>", unsafe_allow_html=True)
        st.markdown(f"<p class='profile-nim'>NIM: {nim3 or '-'}</p>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)


    # ---------------- Descriptive Statistics ----------------
    elif page == "📈 Descriptive Statistics":
        st.markdown("<div class='title-text'>Descriptive Statistics</div>", unsafe_allow_html=True)
        if stats_anim:
            st_lottie(stats_anim, height=180)

        uploaded = st.file_uploader("📤 Upload CSV / Excel", type=["csv", "xlsx", "xls"])
        if uploaded is None:
            st.info("Silakan upload file dataset (CSV / XLSX). Pastikan header berada pada baris pertama.")
            return

        df = load_file(uploaded)
        if df is None:
            return

        st.success("✔ File berhasil dimuat.")
        data_overview(df)
        st.markdown("### 📄 Preview Dataset (semua kolom, beberapa baris)")
        st.dataframe(df.head(50), use_container_width=True)

        numeric_cols, categorical_cols = detect_columns(df)
        all_cols = numeric_cols + categorical_cols

        st.info("Opsional: isi nama Variabel X dan Variabel Y lalu pilih item pembentuknya.")

        var_x_name = st.text_input("Nama Variabel X (misal: Social Media Usage)", value="Variabel_X")
        var_y_name = st.text_input("Nama Variabel Y (misal: Study Productivity)", value="Variabel_Y")

        x_items = st.multiselect("Pilih item/kolom untuk Variabel X (bisa banyak):", numeric_cols)
        y_items = st.multiselect("Pilih item/kolom untuk Variabel Y (bisa banyak):", numeric_cols)

        # If user provided items and names, compute totals
        stats_df = None
        if x_items and y_items and var_x_name and var_y_name:
            total_x = f"Total_{var_x_name.replace(' ', '_')}"
            total_y = f"Total_{var_y_name.replace(' ', '_')}"
            # create totals safely (coerce to numeric then sum)
            df[total_x] = df[x_items].apply(pd.to_numeric, errors='coerce').sum(axis=1)
            df[total_y] = df[y_items].apply(pd.to_numeric, errors='coerce').sum(axis=1)
            all_cols += [total_x, total_y]
            stats_df = compute_descriptive_stats(df, x_items + y_items + [total_x, total_y])
        else:
            stats_df = compute_descriptive_stats(df, numeric_cols)

        st.markdown("### 📊 Ringkasan Statistik (semua item / skor komposit bila dibuat)")
        st.dataframe(stats_df, use_container_width=True)

        st.markdown("### 📌 Pilih Kolom untuk Lihat Detail (Data mentah + Statistik + Grafik)")
        selected_col = st.selectbox("Pilih kolom:", all_cols)
        if selected_col:
            show_stats(df, selected_col)

    # ---------------- Association Test ----------------
    elif page == "🔗 Association Test":
        st.markdown("<div class='title-text'>Association Test (Correlation)</div>", unsafe_allow_html=True)
        if corr_anim:
            st_lottie(corr_anim, height=160)

        uploaded = st.file_uploader("📤 Upload CSV / Excel (lagi)", type=["csv", "xlsx", "xls"])
        if uploaded is None:
            st.info("Silakan upload dataset. Setelah upload, isi nama variabel dan pilih item pembentuk.")
            return

        df = load_file(uploaded)
        if df is None:
            return

        st.success("✔ File berhasil dimuat.")
        data_overview(df)
        numeric_cols, _ = detect_columns(df)

        var_x_name = st.text_input("Nama Variabel X:", value="Variabel_X")
        var_y_name = st.text_input("Nama Variabel Y:", value="Variabel_Y")

        x_items = st.multiselect("Pilih item/kolom untuk Variabel X:", numeric_cols)
        y_items = st.multiselect("Pilih item/kolom untuk Variabel Y:", numeric_cols)

        if not (x_items and y_items and var_x_name and var_y_name):
            st.warning("Isi nama variabel dan pilih minimal 1 item untuk X dan 1 item untuk Y.")
            return

        total_x = f"Total_{var_x_name.replace(' ', '_')}"
        total_y = f"Total_{var_y_name.replace(' ', '_')}"
        df[total_x] = df[x_items].apply(pd.to_numeric, errors='coerce').sum(axis=1)
        df[total_y] = df[y_items].apply(pd.to_numeric, errors='coerce').sum(axis=1)

        # show small preview of totals
        st.markdown("### 🔢 Preview Skor Komposit")
        st.dataframe(df[[total_x, total_y]].head(50), use_container_width=True)

        # Method selection: Auto/Pearson/Spearman
        method_choice = st.radio("Pilih Metode Korelasi:", ("Auto (pilih terbaik)", "Pearson", "Spearman"))

        if method_choice == "Auto (pilih terbaik)":
            assumptions, overall, r_pear = check_pearson_assumptions(df[total_x], df[total_y])
            if overall:
                chosen = "Pearson"
                st.success("✅ Asumsi Pearson terpenuhi. Menggunakan Pearson.")
            else:
                chosen = "Spearman"
                st.warning("⚠️ Asumsi Pearson tidak terpenuhi. Menggunakan Spearman sebagai alternatif.")
        else:
            chosen = method_choice
            assumptions, overall, r_pear = check_pearson_assumptions(df[total_x], df[total_y]) if chosen == "Pearson" else ({}, False, np.nan)

        # Compute correlation
        try:
            if chosen == "Pearson":
                r_val, p_val = stats.pearsonr(df[total_x].dropna(), df[total_y].dropna())
            else:
                r_val, p_val = stats.spearmanr(df[total_x].dropna(), df[total_y].dropna())
        except Exception as e:
            st.error(f"Gagal menghitung korelasi: {e}")
            return

        st.markdown(f"### 📏 Hasil Korelasi ({chosen}) antara **{var_x_name}** dan **{var_y_name}**")
        c1, c2, c3 = st.columns(3)
        with c1:
            stat_card("r Value", round(r_val, 4))
        with c2:
            stat_card("p-value", round(p_val, 6))
        with c3:
            st.write("**Interpretasi singkat:**")
            st.write(interpret_text(r_val, chosen, var_x_name, var_y_name, pval=p_val))

        st.markdown("---")
        # Show assumptions details if Pearson
        if chosen == "Pearson":
            st.subheader("⚠️ Asumsi Pearson (checklist)")
            st.write(f"- Normality (Shapiro-Wilk atau rule of thumb): {'✅' if assumptions.get('normal') else '❌'}")
            st.write(f"- Linearity (indikator minimal): {'✅' if assumptions.get('linear') else '❌'}")
            st.write(f"- Homoscedasticity (Levene test): {'✅' if assumptions.get('homoscedastic') else '❌'}")
            st.write(f"- No extreme outliers (IQR rule): {'✅' if assumptions.get('no_extreme_outliers') else '❌'}")
            st.write(f"- Interval/ratio scale: {'✅' if assumptions.get('interval_ratio') else '❌'}")
            st.markdown("Jika beberapa syarat tidak terpenuhi → pertimbangkan **Spearman correlation** atau transformasi data.")

        # Scatterplot with regression line
        st.markdown("### 📈 Scatterplot (Total_X vs Total_Y)")
        fig, ax = plt.subplots(figsize=(7,4))
        sns.regplot(x=total_x, y=total_y, data=df, scatter_kws={'s':40, 'alpha':0.6}, line_kws={'color':'#FFD1EB'})
        ax.set_xlabel(var_x_name)
        ax.set_ylabel(var_y_name)
        st.pyplot(fig)

        st.info("Catatan: Aplikasi ini fokus pada analisis asosiasi (korelasi). Tidak melakukan analisis kausalitas atau regresi inferensial lanjutan.")

# Run
if __name__ == "__main__":
    main()
    
