import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Telco Customer Segmentation", page_icon="📊", layout="wide")
sns.set_theme(style="whitegrid")

DEFAULT_CSV = "telco_churn.csv"

CLUSTER_FEATURES = [
    "tenure", "MonthlyCharges", "NumAddons", "ContractScore",
    "HasInternet", "SeniorCitizen", "HasFamily",
]
ADDON_COLS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


def prepare_data(source):
    if hasattr(source, "seek"):
        source.seek(0)  # file upload Streamlit bisa sudah terbaca pada rerun
    df = pd.read_csv(source)

    required = ["customerID", "tenure", "MonthlyCharges", "TotalCharges",
                "Contract", "InternetService", "SeniorCitizen", "Partner",
                "Dependents", "Churn"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(missing))

    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    for c in ["tenure", "MonthlyCharges", "SeniorCitizen"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["tenure", "MonthlyCharges", "SeniorCitizen"])

    for c in ADDON_COLS:
        if c not in df.columns:
            df[c] = "No internet service"
    df["NumAddons"] = df[ADDON_COLS].apply(
        lambda col: col.astype(str).str.strip().eq("Yes").astype(int)
    ).sum(axis=1)

    df["ContractScore"] = df["Contract"].map({
        "Month-to-month": 0, "One year": 1, "Two year": 2
    }).fillna(0)
    df["HasInternet"] = (~df["InternetService"].astype(str).str.strip().isin(["No", "nan"])).astype(int)
    df["HasFamily"] = (
        df["Partner"].astype(str).str.strip().eq("Yes")
        | df["Dependents"].astype(str).str.strip().eq("Yes")
    ).astype(int)
    df["ChurnFlag"] = df["Churn"].astype(str).str.strip().eq("Yes").astype(int)
    df["TenureGroup"] = pd.cut(
        df["tenure"], bins=[-1, 12, 24, 48, np.inf],
        labels=["0–12 bulan", "13–24 bulan", "25–48 bulan", "49+ bulan"],
    )
    return df.reset_index(drop=True)


def cluster_data(df, k):
    scaler = StandardScaler()
    X = scaler.fit_transform(df[CLUSTER_FEATURES])
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X)
    result = df.copy()
    result["Cluster"] = labels
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    result["PC1"], result["PC2"] = coords[:, 0], coords[:, 1]
    return result, X, pca


@st.cache_data(show_spinner=False)
def evaluate_k(X, k_values):
    rows = []
    sample = min(5000, len(X))  # silhouette di-sample agar cepat pada data besar
    for candidate_k in k_values:
        model = KMeans(n_clusters=candidate_k, random_state=42, n_init=10)
        labels = model.fit_predict(X)
        rows.append({
            "k": candidate_k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(X, labels, sample_size=sample, random_state=42),
        })
    return pd.DataFrame(rows)


def make_profile(seg):
    rows = []
    for cluster, g in seg.groupby("Cluster"):
        n = len(g)
        rows.append({
            "Cluster": cluster,
            "Pelanggan": n,
            "Pct_Pelanggan": n / len(seg) * 100,
            "Tenure_Rata2": g["tenure"].mean(),
            "Tagihan_Bulanan": g["MonthlyCharges"].mean(),
            "Revenue_Bulanan": g["MonthlyCharges"].sum(),
            "Jumlah_Addon": g["NumAddons"].mean(),
            "Pct_Kontrak_Bulanan": g["Contract"].eq("Month-to-month").mean() * 100,
            "Pct_Senior": g["SeniorCitizen"].mean() * 100,
            "Pct_Fiber": g["InternetService"].eq("Fiber optic").mean() * 100,
            "Churn_Rate": g["ChurnFlag"].mean() * 100,
            "Pct_Internet": g["HasInternet"].mean() * 100,
            "Pct_Keluarga": g["HasFamily"].mean() * 100,
        })
    return pd.DataFrame(rows).set_index("Cluster")


def name_clusters(profile):
    # Penamaan berbasis karakteristik dominan relatif antarklaster.
    names = {}
    for idx, r in profile.iterrows():
        if r["Tenure_Rata2"] <= profile["Tenure_Rata2"].quantile(.25) and r["Pct_Kontrak_Bulanan"] >= 60:
            name = "Pelanggan Baru & Fleksibel"
        elif r["Pct_Senior"] >= max(25, profile["Pct_Senior"].median()) and r["Pct_Fiber"] >= profile["Pct_Fiber"].median():
            name = "Senior Fiber"
        elif r["Tenure_Rata2"] >= profile["Tenure_Rata2"].median() and r["Tagihan_Bulanan"] >= profile["Tagihan_Bulanan"].median():
            name = "Loyal Premium"
        elif r["Pct_Internet"] < 40:
            name = "Phone-only"
        else:
            name = "Pelanggan Berkembang"
        names[idx] = name

    # Pastikan nama unik ketika dua cluster memenuhi aturan yang sama.
    counts = {}
    for k, v in names.items():
        counts[v] = counts.get(v, 0) + 1
        if counts[v] > 1:
            names[k] = f"{v} ({counts[v]})"
    return names


def recommendation(name):
    n = name.lower()
    if "baru" in n:
        return "Perkuat onboarding 90 hari pertama, edukasi penggunaan layanan, dan tawarkan insentif perpindahan ke kontrak tahunan."
    if "senior" in n:
        return "Sediakan dukungan teknis proaktif, kanal bantuan yang mudah diakses, serta pemeriksaan kualitas koneksi fiber optic."
    if "loyal" in n:
        return "Pertahankan dengan program loyalitas, bundling layanan premium, dan penawaran personal; hindari diskon yang tidak perlu."
    if "phone-only" in n:
        return "Lakukan cross-sell internet secara bertahap dengan paket entry-level yang relevan."
    return "Uji penawaran bundling dan program engagement berdasarkan pola pemakaian serta riwayat layanan."


def silhouette_label(value):
    if value >= 0.5:
        return "pemisahan cluster baik"
    if value >= 0.25:
        return "pemisahan cluster sedang"
    return "pemisahan cluster lemah"


def main():
    st.title("📊 Telco Customer Segmentation")
    st.caption("Segmentasi pelanggan menggunakan K-Means untuk memahami perilaku, churn, dan nilai bisnis.")

    with st.sidebar:
        st.header("Pengaturan")
        uploaded = st.file_uploader("Upload dataset CSV", type=["csv"])
        k = st.slider("Jumlah cluster (k)", min_value=2, max_value=8, value=4)
        st.caption("Fitur churn tidak digunakan dalam pembentukan cluster; churn hanya untuk evaluasi profil.")

    data_source = uploaded if uploaded is not None else DEFAULT_CSV

    try:
        df = prepare_data(data_source)
        if len(df) <= k:
            st.error("Jumlah baris data harus lebih besar daripada jumlah cluster.")
            return
        seg, X, pca = cluster_data(df, k)
        prof = make_profile(seg)
        names = name_clusters(prof)
        seg["Segmen"] = seg["Cluster"].map(names)
        prof["Segmen"] = prof.index.map(names)
        prof = prof.set_index("Segmen")
    except FileNotFoundError:
        st.error(f"File '{DEFAULT_CSV}' tidak ditemukan. Upload dataset CSV melalui sidebar "
                 "atau letakkan file tersebut satu folder dengan app.py.")
        return
    except Exception as e:
        st.error(f"Gagal memproses dataset: {e}")
        return

    # ---------------- 1. Ringkasan Data ----------------
    st.subheader("1. Ringkasan Data")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah pelanggan", f"{len(df):,}")
    c2.metric("Jumlah kolom", f"{df.shape[1]}")
    c3.metric("Churn rate", f"{df['ChurnFlag'].mean():.1%}")
    c4.metric("Duplikat Customer ID", f"{df['customerID'].duplicated().sum():,}")
    with st.expander("Lihat sampel data setelah cleaning"):
        st.dataframe(df.head(20), use_container_width=True)

    # ---------------- 2. EDA ----------------
    st.subheader("2. Exploratory Data Analysis")
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(data=df, x="tenure", hue="Churn", multiple="stack", bins=36, ax=ax)
        ax.set_title("Tenure vs Churn")
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(data=df, x="Contract", y="MonthlyCharges", hue="Churn", ax=ax)
        ax.set_title("Tagihan Bulanan per Kontrak")
        ax.tick_params(axis="x", rotation=15)
        st.pyplot(fig)
        plt.close(fig)

    churn_cols = ["Contract", "PaymentMethod", "TenureGroup", "InternetService"]
    available = [c for c in churn_cols if c in df.columns]
    if available:
        fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 4))
        axes = np.atleast_1d(axes)
        for ax, col in zip(axes, available):
            rates = (df.groupby(col, observed=True)["ChurnFlag"].mean() * 100).sort_values()
            rates.plot.barh(ax=ax, color="#2e86ab")
            ax.set_title(f"Churn Rate per {col} (%)")
            ax.set_xlabel("Churn rate (%)")
            ax.set_ylabel("")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ---------------- 3. Evaluasi k ----------------
    st.subheader("3. Evaluasi Jumlah Cluster")
    k_values = tuple(range(2, min(9, len(df))))
    with st.spinner("Menghitung elbow dan silhouette score..."):
        scores = evaluate_k(X, k_values)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(scores["k"], scores["inertia"], "o-")
    axes[0].set_title("Elbow (Inertia)")
    axes[0].set_xlabel("Jumlah cluster (k)")
    axes[1].plot(scores["k"], scores["silhouette"], "o-", color="#e4572e")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("Jumlah cluster (k)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(scores.round(3), use_container_width=True)
    chosen = scores.loc[scores["k"].eq(k), "silhouette"]
    if not chosen.empty:
        val = chosen.iloc[0]
        st.caption(f"Silhouette untuk k={k}: {val:.3f} ({silhouette_label(val)}). "
                   "Nilai ini bukan batas yang mutlak.")

    # ---------------- 4. Peta segmen ----------------
    st.subheader("4. Peta dan Proporsi Segmen")
    col1, col2 = st.columns([1.5, 1])
    with col1:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=seg, x="PC1", y="PC2", hue="Segmen", alpha=.55, s=18, ax=ax)
        ax.set_title("Peta Segmen (PCA 2D)")
        st.pyplot(fig)
        plt.close(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(6, 5))
        seg["Segmen"].value_counts().plot.pie(autopct="%.1f%%", ax=ax, ylabel="")
        ax.set_title("Proporsi Segmen")
        st.pyplot(fig)
        plt.close(fig)
    st.caption(f"Varians yang dijelaskan PCA 2D: {pca.explained_variance_ratio_.sum():.1%}")

    # ---------------- 5. Profil segmen ----------------
    st.subheader("5. Profil Segmen")
    st.dataframe(prof.round(2), use_container_width=True)

    order = prof.sort_values("Churn_Rate", ascending=False).index
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    sns.barplot(x=prof.loc[order, "Churn_Rate"], y=order, ax=axes[0], color="#e4572e")
    axes[0].set_title("Churn Rate (%)")
    sns.barplot(x=prof.loc[order, "Tagihan_Bulanan"], y=order, ax=axes[1], color="#2e86ab")
    axes[1].set_title("Rata-rata Tagihan Bulanan ($)")
    sns.barplot(x=prof.loc[order, "Revenue_Bulanan"], y=order, ax=axes[2], color="#6a994e")
    axes[2].set_title("Total Revenue Bulanan ($)")
    for ax in axes:
        ax.set_ylabel("")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    heat_cols = ["Tenure_Rata2", "Tagihan_Bulanan", "Jumlah_Addon",
                 "Pct_Kontrak_Bulanan", "Pct_Senior", "Pct_Fiber", "Churn_Rate"]
    heat = prof[heat_cols]
    scaled_heat = (heat - heat.min()) / (heat.max() - heat.min()).replace(0, 1)
    fig, ax = plt.subplots(figsize=(11, 4))
    sns.heatmap(scaled_heat, annot=heat.round(1), fmt="", cmap="YlOrRd", cbar=False, ax=ax)
    ax.set_title("Profil Segmen (warna relatif, angka nilai asli)")
    ax.set_ylabel("")
    st.pyplot(fig)
    plt.close(fig)

    # ---------------- 6. Interpretasi ----------------
    st.subheader("6. Interpretasi dan Rekomendasi")
    for name, row in prof.sort_values("Churn_Rate", ascending=False).iterrows():
        with st.container(border=True):
            st.markdown(f"**{name}**")
            a, b, c, d = st.columns(4)
            a.metric("Pelanggan", f"{int(row['Pelanggan']):,}", f"{row['Pct_Pelanggan']:.1f}%")
            b.metric("Churn", f"{row['Churn_Rate']:.1f}%")
            c.metric("Tagihan rata-rata", f"${row['Tagihan_Bulanan']:.0f}/bln")
            d.metric("Tenure rata-rata", f"{row['Tenure_Rata2']:.0f} bulan")
            st.write(recommendation(name))

    # ---------------- 7. Kesimpulan ----------------
    st.subheader("7. Kesimpulan")
    st.markdown("""
- Prioritaskan retensi pada segmen dengan churn tertinggi.
- Segmen dengan tenure dan tagihan tinggi berpotensi memberi kontribusi revenue besar dan perlu dijaga.
- Segmen tanpa internet dapat menjadi sasaran cross-sell paket internet entry-level.
- Segmentasi bersifat deskriptif: hubungan segmen dan churn merupakan asosiasi, bukan bukti sebab-akibat.
- Hasil penamaan segmen berbasis aturan otomatis dan perlu ditinjau kembali ketika fitur atau nilai k diubah.
""")

    # ---------------- 8. Download ----------------
    st.subheader("8. Download Hasil Segmentasi")
    export = seg.drop(columns=["PC1", "PC2"])
    st.download_button(
        "⬇️ Download telco_segmented.csv",
        data=export.to_csv(index=False).encode("utf-8-sig"),
        file_name="telco_segmented.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
