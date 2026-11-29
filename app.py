"""
Dashboard Analisis Churn Pelanggan Telco (Streamlit)
Dikonversi dari notebook Analysis_Churn.ipynb

Jalankan:
    pip install -r requirements.txt
    streamlit run app.py

Dataset: WA_Fn-UseC_-Telco-Customer-Churn.csv
(taruh di folder yang sama dengan app.py, atau upload lewat sidebar)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# Konfigurasi
# ----------------------------------------------------------------------------
DEFAULT_CSV = Path(__file__).parent / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

C_CHURN, C_STAY = "#E4572E", "#4C78A8"
COLOR_MAP = {"Churn": C_CHURN, "Bertahan": C_STAY}
px.defaults.template = "plotly_white"

INTERNET_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                 "TechSupport", "StreamingTV", "StreamingMovies"]
SERVICE_COLS = ["PhoneService", "MultipleLines"] + INTERNET_COLS

CLUSTER_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges",
                    "NumServices", "SeniorCitizen_num"]

FEATURE_COLS = ["SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
                "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
                "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges",
                "TotalCharges", "NumServices", "AutoPay", "MtM_ECheck"]
NUM_FEATS = ["tenure", "MonthlyCharges", "TotalCharges", "NumServices"]
CAT_FEATS = [c for c in FEATURE_COLS if c not in NUM_FEATS]


# ----------------------------------------------------------------------------
# 1. Pembersihan data & rekayasa fitur
# ----------------------------------------------------------------------------
def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()

    # TotalCharges: string kosong -> NaN -> 0 (pelanggan baru, tenure = 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(),
                                       errors="coerce").fillna(0)

    # Samakan label "No internet service" / "No phone service" menjadi "No"
    for c in INTERNET_COLS:
        df[c] = df[c].replace("No internet service", "No")
    df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes", "No": "No", "Yes": "Yes"})
    df["PaymentMethod"] = df["PaymentMethod"].str.replace(r"\s*\(automatic\)", "", regex=True)

    # Fitur turunan
    df["NumServices"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)
    df["TenureGroup"] = pd.cut(df["tenure"], bins=[-1, 12, 24, 48, 72],
                               labels=["0-12 bln", "13-24 bln", "25-48 bln", "49-72 bln"])
    df["AutoPay"] = np.where(df["PaymentMethod"].str.contains("transfer|credit"), "Yes", "No")
    df["MtM_ECheck"] = np.where((df["Contract"] == "Month-to-month") &
                                (df["PaymentMethod"] == "Electronic check"), "Yes", "No")

    # Target
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1, 0: 0, 1: 1})
    df["ChurnLabel"] = df["Churn"].map({1: "Churn", 0: "Bertahan"})
    df["SeniorCitizen_num"] = df["SeniorCitizen"].map({"No": 0, "Yes": 1})
    return df


def load_raw(uploaded) -> pd.DataFrame | None:
    if uploaded is not None:
        return pd.read_csv(uploaded)
    if DEFAULT_CSV.exists():
        return pd.read_csv(DEFAULT_CSV)
    return None


# ----------------------------------------------------------------------------
# 2. Segmentasi (K-Means + PCA)
# ----------------------------------------------------------------------------
def silhouette_table(X_cluster: np.ndarray, ks=range(2, 9)) -> pd.DataFrame:
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_cluster)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X_cluster, km.labels_)})
    return pd.DataFrame(rows)


def name_cluster(k, r, overall_churn, med_monthly) -> str:
    risk = "Berisiko" if r["churn_rate"] * 100 > overall_churn else "Loyal"
    value = "Premium" if r["monthly"] > med_monthly else "Basic"
    ten = "Baru" if r["tenure"] < 20 else ("Lama" if r["tenure"] >= 45 else "Menengah")
    senior = " · Senior" if r["pct_senior"] > 0.5 else ""
    return f"C{k} · {risk} {value} ({ten}){senior}"


def build_segments(df: pd.DataFrame, k: int):
    """Mengembalikan (df + kolom Cluster/ClusterName/PC1/PC2, profil, X_cluster, PCA)."""
    df = df.copy()
    X_cluster = StandardScaler().fit_transform(df[CLUSTER_FEATURES])
    df["Cluster"] = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_cluster)

    overall_churn = df["Churn"].mean() * 100
    med_monthly = df["MonthlyCharges"].median()

    prof = (df.groupby("Cluster")
              .agg(jumlah=("Churn", "size"),
                   churn_rate=("Churn", "mean"),
                   tenure=("tenure", "mean"),
                   monthly=("MonthlyCharges", "mean"),
                   addons=("NumServices", "mean"),
                   pct_month_to_month=("Contract", lambda s: (s == "Month-to-month").mean()),
                   pct_fiber=("InternetService", lambda s: (s == "Fiber optic").mean()),
                   pct_senior=("SeniorCitizen", lambda s: (s == "Yes").mean()),
                   revenue_bulanan=("MonthlyCharges", "sum"))
              .round(3))
    prof["nama_segmen"] = [name_cluster(k_, r, overall_churn, med_monthly)
                           for k_, r in prof.iterrows()]
    df["ClusterName"] = df["Cluster"].map(prof["nama_segmen"])

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_cluster)
    df["PC1"], df["PC2"] = coords[:, 0], coords[:, 1]
    return df, prof, X_cluster, pca


# ----------------------------------------------------------------------------
# 3. Seleksi fitur (Mutual Information + Random Forest)
# ----------------------------------------------------------------------------
def feature_ranking(df: pd.DataFrame):
    X_enc = pd.get_dummies(df[FEATURE_COLS], columns=CAT_FEATS, drop_first=False)
    y = df["Churn"]

    mi = pd.Series(mutual_info_classif(X_enc, y, random_state=42),
                   index=X_enc.columns).sort_values(ascending=False)

    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(X_enc, y)
    rf_s = pd.Series(rf.feature_importances_, index=X_enc.columns).sort_values(ascending=False)

    rank = pd.DataFrame({"mi_rank": mi.rank(ascending=False),
                         "rf_rank": rf_s.rank(ascending=False)})
    rank["avg_rank"] = rank.mean(axis=1)
    selected = rank.sort_values("avg_rank").head(15).index.tolist()
    return mi, rf_s, selected


# ----------------------------------------------------------------------------
# 4. Model prediksi churn
# ----------------------------------------------------------------------------
def make_pipe(model) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATS),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CAT_FEATS),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def train_models(df: pd.DataFrame) -> dict:
    X, y = df[FEATURE_COLS].copy(), df["Churn"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    models = {
        "Logistic Regression": make_pipe(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Random Forest": make_pipe(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced",
            random_state=42, n_jobs=-1)),
    }

    probs, rows = {}, []
    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        probs[name] = p
        pred = (p >= 0.5).astype(int)
        rows.append({"Model": name,
                     "Accuracy": accuracy_score(y_te, pred),
                     "Precision (churn)": precision_score(y_te, pred),
                     "Recall (churn)": recall_score(y_te, pred),
                     "F1 (churn)": f1_score(y_te, pred),
                     "ROC-AUC": roc_auc_score(y_te, p),
                     "PR-AUC": average_precision_score(y_te, p)})
    metrics = pd.DataFrame(rows).set_index("Model").round(3)
    best = metrics["PR-AUC"].idxmax()

    # Skor risiko untuk SEMUA pelanggan memakai prediksi out-of-fold
    # (tiap pelanggan dinilai oleh model yang tidak pernah melihat dirinya).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    risk = cross_val_predict(make_pipe_like(models[best]), X, y, cv=cv,
                             method="predict_proba")[:, 1]

    return {"models": models, "probs": probs, "y_te": y_te.to_numpy(),
            "metrics": metrics, "best": best, "risk": risk}


def make_pipe_like(pipe: Pipeline) -> Pipeline:
    """Salinan pipeline belum-terlatih dengan hyperparameter yang sama."""
    from sklearn.base import clone
    return clone(pipe)


# ----------------------------------------------------------------------------
# 5. Rekomendasi add-on & strategi retensi
# ----------------------------------------------------------------------------
def add_recommendations(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    loyal = df[df["Churn"] == 0]
    loyal_probs = {c: (loyal[c] == "Yes").mean() for c in INTERNET_COLS}

    def recommend(row):
        recs = []
        if row["InternetService"] != "No":
            if row["OnlineSecurity"] == "No":
                recs.append("OnlineSecurity")
            if row["TechSupport"] == "No":
                recs.append("TechSupport")
        for addon, prob in loyal_probs.items():
            if row[addon] == "No" and addon not in recs and prob >= 0.45:
                recs.append(addon)
        top = ", ".join(recs[:2]) if recs else "Tidak ada add-on tambahan"

        if row["Contract"] == "Month-to-month" and row["tenure"] <= 12:
            strategy = "Promo migrasi kontrak 1 Tahun + bundle keamanan"
        elif row["PaymentMethod"] == "Electronic check" and row["Churn"] == 0:
            strategy = "Insentif aktivasi auto-pay (bank / kartu kredit)"
        elif row["ChurnRisk"] >= 0.65:
            strategy = "Prioritas outreach retensi + diskon loyalty / add-on"
        else:
            strategy = "Pertahankan layanan & tawarkan cross-sell add-on"
        return pd.Series([top, strategy], index=["recommended_addons", "retention_strategy"])

    df[["recommended_addons", "retention_strategy"]] = df.apply(recommend, axis=1)
    return df


# ----------------------------------------------------------------------------
# Fungsi cache untuk Streamlit
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Membersihkan data...")
def get_clean(raw: pd.DataFrame) -> pd.DataFrame:
    return clean_data(raw)


@st.cache_data(show_spinner="Menghitung silhouette & elbow...")
def get_k_scan(df: pd.DataFrame) -> pd.DataFrame:
    X = StandardScaler().fit_transform(df[CLUSTER_FEATURES])
    return silhouette_table(X)


@st.cache_data(show_spinner="Membuat segmentasi...")
def get_segments(df: pd.DataFrame, k: int):
    seg_df, prof, _, pca = build_segments(df, k)
    return seg_df, prof, float(pca.explained_variance_ratio_.sum())


@st.cache_data(show_spinner="Menghitung kepentingan fitur...")
def get_feature_ranking(df: pd.DataFrame):
    return feature_ranking(df)


@st.cache_resource(show_spinner="Melatih model (sekali saja)...")
def get_models(df: pd.DataFrame) -> dict:
    return train_models(df)


# ----------------------------------------------------------------------------
# Komponen grafik
# ----------------------------------------------------------------------------
def churn_rate_by(data: pd.DataFrame, col: str) -> pd.DataFrame:
    g = (data.groupby(col, observed=True)
             .agg(churn_rate=("Churn", "mean"), n=("Churn", "size"))
             .reset_index())
    g["churn_rate"] *= 100
    return g.sort_values("churn_rate", ascending=False)


def bar_grid(data, cols, overall_churn, ncols=3, height=330):
    nrows = -(-len(cols) // ncols)
    fig = make_subplots(rows=nrows, cols=ncols,
                        subplot_titles=[f"Churn rate by {c}" for c in cols])
    for i, c in enumerate(cols):
        g = churn_rate_by(data, c)
        fig.add_trace(
            go.Bar(x=g[c].astype(str), y=g["churn_rate"], marker_color=C_CHURN,
                   text=g["churn_rate"].round(1), textposition="outside",
                   customdata=g["n"],
                   hovertemplate="%{x}<br>Churn %{y:.1f}%<br>n=%{customdata}<extra></extra>",
                   showlegend=False),
            row=i // ncols + 1, col=i % ncols + 1)
    fig.add_hline(y=overall_churn, line_dash="dash", line_color="gray", row="all", col="all")
    fig.update_yaxes(range=[0, 65], title_text="%")
    fig.update_layout(height=height * nrows, margin=dict(t=60, b=30))
    return fig


def heat(data, index, columns, title):
    p = data.pivot_table(index=index, columns=columns, values="Churn",
                         aggfunc="mean", observed=True) * 100
    return px.imshow(p.round(1), text_auto=".1f", color_continuous_scale="Reds",
                     aspect="auto", labels=dict(color="Churn %"), title=title)


def show(fig):
    st.plotly_chart(fig, width="stretch")


# ----------------------------------------------------------------------------
# Tab-tab dashboard
# ----------------------------------------------------------------------------
def tab_ringkasan(df, overall_churn):
    total_rev = df["MonthlyCharges"].sum()
    lost_rev = df.loc[df["Churn"] == 1, "MonthlyCharges"].sum()

    c = st.columns(4)
    c[0].metric("Total pelanggan", f"{len(df):,}")
    c[1].metric("Pelanggan churn", f"{int(df['Churn'].sum()):,}")
    c[2].metric("Churn rate", f"{overall_churn:.1f}%")
    c[3].metric("Rata-rata tenure (bln)", f"{df['tenure'].mean():.1f}")
    c = st.columns(3)
    c[0].metric("Rata-rata tagihan bulanan", f"${df['MonthlyCharges'].mean():.2f}")
    c[1].metric("Pendapatan bulanan total", f"${total_rev:,.0f}")
    c[2].metric("Pendapatan bulanan hilang", f"${lost_rev:,.0f}",
                f"{lost_rev / total_rev:.1%} dari total", delta_color="inverse")

    fig = px.pie(df, names="ChurnLabel", hole=0.55, color="ChurnLabel",
                 color_discrete_map=COLOR_MAP, title="Proporsi Pelanggan Churn vs Bertahan")
    fig.update_traces(textinfo="percent+value")
    show(fig)


def tab_eksplorasi(df, overall_churn):
    st.subheader("Churn rate per kategori")
    show(bar_grid(df, ["Contract", "InternetService", "PaymentMethod",
                       "TenureGroup", "TechSupport", "OnlineSecurity"], overall_churn))
    show(bar_grid(df, ["gender", "SeniorCitizen", "Partner", "Dependents",
                       "PaperlessBilling", "AutoPay"], overall_churn))

    st.subheader("Tenure & tagihan")
    t = df.groupby("tenure")["Churn"].mean().mul(100).reset_index(name="churn_rate")
    fig = px.line(t, x="tenure", y="churn_rate", markers=True,
                  labels={"tenure": "Tenure (bulan)", "churn_rate": "Churn rate (%)"},
                  title="Churn rate per bulan masa berlangganan")
    fig.update_traces(line_color=C_CHURN)
    show(fig)

    fig = make_subplots(rows=1, cols=3, subplot_titles=("Tenure", "MonthlyCharges", "TotalCharges"))
    for i, c in enumerate(["tenure", "MonthlyCharges", "TotalCharges"], start=1):
        for lab, col in COLOR_MAP.items():
            fig.add_trace(go.Box(y=df.loc[df["ChurnLabel"] == lab, c], name=lab,
                                 marker_color=col, showlegend=(i == 1)), row=1, col=i)
    fig.update_layout(height=420, title="Sebaran variabel numerik berdasarkan status churn")
    show(fig)

    fig = px.histogram(df, x="MonthlyCharges", color="ChurnLabel", nbins=40, barmode="overlay",
                       opacity=0.65, color_discrete_map=COLOR_MAP, marginal="rug",
                       title="Distribusi tagihan bulanan: churn vs bertahan")
    show(fig)

    st.subheader("Heatmap kombinasi faktor")
    show(heat(df, "Contract", "InternetService", "Churn rate (%): Contract × InternetService"))
    show(heat(df, "PaymentMethod", "Contract", "Churn rate (%): PaymentMethod × Contract"))
    show(heat(df, "TenureGroup", "InternetService", "Churn rate (%): TenureGroup × InternetService"))

    n = min(2500, len(df))
    fig = px.scatter(df.sample(n, random_state=42), x="tenure", y="MonthlyCharges",
                     color="ChurnLabel", color_discrete_map=COLOR_MAP, opacity=0.6,
                     hover_data=["Contract", "InternetService", "PaymentMethod"],
                     title=f"Tenure vs MonthlyCharges (sampel {n:,} pelanggan)")
    show(fig)

    st.subheader("Pengaruh add-on terhadap churn")
    net = df[df["InternetService"] != "No"]
    rows = []
    for a in INTERNET_COLS:
        for val, lab in [("Yes", "Memakai"), ("No", "Tidak memakai")]:
            sub = net[net[a] == val]
            rows.append({"Add-on": a, "Status": lab,
                         "churn_rate": sub["Churn"].mean() * 100, "n": len(sub)})
    addon_df = pd.DataFrame(rows)
    fig = px.bar(addon_df, x="Add-on", y="churn_rate", color="Status", barmode="group",
                 text=addon_df["churn_rate"].round(1), hover_data=["n"],
                 color_discrete_map={"Memakai": C_STAY, "Tidak memakai": C_CHURN},
                 labels={"churn_rate": "Churn rate (%)"},
                 title="Churn rate pengguna internet: memakai vs tidak memakai add-on")
    show(fig)

    ns = df.groupby("NumServices")["Churn"].agg(["mean", "size"]).reset_index()
    ns["mean"] *= 100
    fig = px.bar(ns, x="NumServices", y="mean", text=ns["mean"].round(1), hover_data=["size"],
                 labels={"mean": "Churn rate (%)", "NumServices": "Jumlah layanan aktif"},
                 title="Churn rate berdasarkan jumlah layanan yang dipakai")
    fig.update_traces(marker_color=C_CHURN)
    show(fig)

    st.subheader("Korelasi dengan churn")
    enc = df[FEATURE_COLS + ["Churn"]].copy()
    bin_cols = ["SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
                "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                "StreamingTV", "StreamingMovies", "PaperlessBilling", "AutoPay", "MtM_ECheck"]
    for c in bin_cols:
        enc[c] = enc[c].map({"No": 0, "Yes": 1})
    enc = pd.get_dummies(enc, columns=["InternetService", "Contract", "PaymentMethod"],
                         drop_first=True, dtype=int)
    corr = enc.corr(numeric_only=True)["Churn"].drop("Churn").sort_values()
    sel = pd.concat([corr.head(10), corr.tail(10)])
    fig = px.bar(x=sel.values, y=sel.index, orientation="h", color=sel.values,
                 color_continuous_scale="RdBu_r", range_color=[-0.5, 0.5],
                 labels={"x": "Korelasi dengan Churn", "y": ""},
                 title="10 korelasi negatif & 10 korelasi positif terkuat dengan Churn")
    fig.update_layout(height=600, coloraxis_showscale=False)
    show(fig)


def tab_segmentasi(df, k_scan, seg_df, prof, var_explained, k):
    st.subheader("Memilih jumlah cluster")
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Elbow (inertia)", "Silhouette score"))
    fig.add_trace(go.Scatter(x=k_scan["k"], y=k_scan["inertia"], mode="lines+markers",
                             showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=k_scan["k"], y=k_scan["silhouette"], mode="lines+markers",
                             showlegend=False), row=1, col=2)
    fig.add_vline(x=k, line_dash="dash", line_color="gray", annotation_text=f"k dipakai = {k}")
    fig.update_layout(height=380)
    show(fig)

    st.subheader("Profil segmen")
    st.dataframe(prof, width="stretch")

    n = min(3000, len(seg_df))
    fig = px.scatter(seg_df.sample(n, random_state=1), x="PC1", y="PC2", color="ClusterName",
                     opacity=0.6, hover_data=["tenure", "MonthlyCharges", "Contract", "ChurnLabel"],
                     title=f"Segmentasi pelanggan (PCA, variansi dijelaskan {var_explained:.0%})")
    show(fig)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=prof["nama_segmen"], y=prof["jumlah"], name="Jumlah pelanggan",
                         marker_color=C_STAY, opacity=0.8), secondary_y=False)
    fig.add_trace(go.Scatter(x=prof["nama_segmen"], y=prof["churn_rate"] * 100,
                             name="Churn rate (%)", mode="lines+markers+text",
                             text=(prof["churn_rate"] * 100).round(1), textposition="top center",
                             line_color=C_CHURN), secondary_y=True)
    fig.update_yaxes(title_text="Jumlah pelanggan", secondary_y=False)
    fig.update_yaxes(title_text="Churn rate (%)", secondary_y=True, range=[0, 60])
    fig.update_layout(title="Ukuran segmen dan churn rate", height=450)
    show(fig)

    fig = px.treemap(prof.reset_index(), path=["nama_segmen"], values="revenue_bulanan",
                     color="churn_rate", color_continuous_scale="Reds",
                     title="Kontribusi pendapatan bulanan per segmen (warna = churn rate)")
    show(fig)


def tab_model(df, res):
    st.subheader("Perbandingan model")
    st.dataframe(res["metrics"], width="stretch")
    st.success(f"Model terbaik (berdasarkan PR-AUC): **{res['best']}**")

    y_te = res["y_te"]
    c1, c2 = st.columns(2)
    fig = go.Figure()
    for name, p in res["probs"].items():
        fpr, tpr, _ = roc_curve(y_te, p)
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=name))
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
    fig.update_layout(title="Kurva ROC", xaxis_title="False positive rate",
                      yaxis_title="True positive rate", height=400)
    with c1:
        show(fig)

    fig = go.Figure()
    for name, p in res["probs"].items():
        prec, rec, _ = precision_recall_curve(y_te, p)
        fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=name))
    fig.update_layout(title="Kurva Precision-Recall", xaxis_title="Recall",
                      yaxis_title="Precision", height=400)
    with c2:
        show(fig)

    st.subheader("Confusion matrix")
    c1, c2 = st.columns([1, 2])
    name = c1.selectbox("Model", list(res["probs"]), index=list(res["probs"]).index(res["best"]))
    thr = c1.slider("Threshold churn", 0.1, 0.9, 0.5, 0.05)
    cm = confusion_matrix(y_te, (res["probs"][name] >= thr).astype(int))
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                    x=["Pred: Bertahan", "Pred: Churn"], y=["Aktual: Bertahan", "Aktual: Churn"],
                    title=f"{name} @ threshold {thr:.2f}")
    with c2:
        show(fig)

    st.subheader("Faktor pendorong & penahan churn (Logistic Regression)")
    st.caption("Odds ratio > 1 → menaikkan peluang churn; < 1 → menurunkan.")
    lr = res["models"]["Logistic Regression"]
    names = [n.split("__", 1)[1] for n in lr.named_steps["pre"].get_feature_names_out()]
    odds = pd.Series(np.exp(lr.named_steps["model"].coef_[0]), index=names).sort_values()
    tbl = pd.concat([odds.head(10), odds.tail(10)])
    fig = go.Figure(go.Bar(
        x=tbl.values - 1, y=tbl.index, orientation="h", base=1,
        marker_color=[C_CHURN if v > 1 else C_STAY for v in tbl.values],
        customdata=tbl.values,
        hovertemplate="%{y}<br>Odds ratio: %{customdata:.2f}<extra></extra>"))
    fig.update_layout(title="Top 10 penahan churn (biru) dan top 10 pendorong churn (merah)",
                      xaxis_title="Odds ratio (garis tengah = 1)", height=600, showlegend=False)
    show(fig)

    st.subheader("Seleksi fitur: Mutual Information vs Random Forest")
    mi, rf_s, selected = get_feature_ranking(df)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.25,
                        subplot_titles=("Mutual Information (top 15)",
                                        "Random Forest Importance (top 15)"))
    m15, r15 = mi.head(15)[::-1], rf_s.head(15)[::-1]
    fig.add_trace(go.Bar(x=m15.values, y=m15.index, orientation="h", marker_color="#59A14F"),
                  row=1, col=1)
    fig.add_trace(go.Bar(x=r15.values, y=r15.index, orientation="h", marker_color="#F28E2B"),
                  row=1, col=2)
    fig.update_layout(height=550, showlegend=False)
    show(fig)
    st.write("**15 fitur terpilih (rata-rata rank):**", ", ".join(selected))


def tab_rekomendasi(df):
    st.caption("Skor risiko (ChurnRisk) berasal dari prediksi out-of-fold model terbaik; "
               "RiskLevel: Rendah < 0.35 ≤ Sedang < 0.65 ≤ Tinggi.")
    c = st.columns(3)
    segs = c[0].multiselect("Segmen", sorted(df["ClusterName"].unique()))
    risks = c[1].multiselect("Risk level", ["Tinggi", "Sedang", "Rendah"], default=["Tinggi"])
    strategies = c[2].multiselect("Strategi retensi", sorted(df["retention_strategy"].unique()))

    view = df
    if segs:
        view = view[view["ClusterName"].isin(segs)]
    if risks:
        view = view[view["RiskLevel"].astype(str).isin(risks)]
    if strategies:
        view = view[view["retention_strategy"].isin(strategies)]

    cols = ["customerID", "ClusterName", "RiskLevel", "ChurnRisk", "Contract", "tenure",
            "InternetService", "MonthlyCharges", "recommended_addons", "retention_strategy"]
    out = view[cols].sort_values("ChurnRisk", ascending=False)
    st.write(f"**{len(out):,}** pelanggan sesuai filter")
    st.dataframe(out, width="stretch", hide_index=True)
    st.download_button("Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8"),
                       file_name="rekomendasi_retensi.csv", mime="text/csv")

    st.subheader("Distribusi strategi retensi")
    cnt = view["retention_strategy"].value_counts().reset_index()
    cnt.columns = ["Strategi", "Jumlah"]
    show(px.bar(cnt, x="Jumlah", y="Strategi", orientation="h", color_discrete_sequence=[C_STAY]))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Telco Churn Dashboard", page_icon="📉", layout="wide")
    st.title("📉 Dashboard Analisis Churn Pelanggan Telco")

    with st.sidebar:
        st.header("Data & Pengaturan")
        uploaded = st.file_uploader("Upload CSV Telco Churn", type="csv")
        k = st.slider("Jumlah cluster (k)", 2, 8, 4)

    raw = load_raw(uploaded)
    if raw is None:
        st.info("Upload file **WA_Fn-UseC_-Telco-Customer-Churn.csv** lewat sidebar, "
                "atau taruh di folder yang sama dengan `app.py`.")
        st.stop()

    required = {"customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn", "Contract"}
    if not required.issubset(raw.columns):
        st.error(f"Kolom wajib tidak lengkap. Hilang: {sorted(required - set(raw.columns))}")
        st.stop()

    df = get_clean(raw)
    overall_churn = df["Churn"].mean() * 100

    k_scan = get_k_scan(df)
    seg_df, prof, var_explained = get_segments(df, k)
    res = get_models(df)

    full = seg_df.copy()
    full["ChurnRisk"] = res["risk"]
    full["RiskLevel"] = pd.cut(full["ChurnRisk"], bins=[-0.01, 0.35, 0.65, 1.01],
                               labels=["Rendah", "Sedang", "Tinggi"])
    full = add_recommendations(full)

    t1, t2, t3, t4, t5 = st.tabs(["Ringkasan", "Eksplorasi", "Segmentasi", "Model Prediksi",
                                  "Rekomendasi"])
    with t1:
        tab_ringkasan(full, overall_churn)
    with t2:
        tab_eksplorasi(full, overall_churn)
    with t3:
        tab_segmentasi(full, k_scan, seg_df, prof, var_explained, k)
    with t4:
        tab_model(full, res)
    with t5:
        tab_rekomendasi(full)


if __name__ == "__main__":
    main()
