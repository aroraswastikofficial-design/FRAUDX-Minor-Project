"""FRAUDX Lite - Streamlit demo.  Run with:  streamlit run app.py"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="FRAUDX Lite", page_icon="💳", layout="wide")
st.title("💳 FRAUDX: Credit Card Fraud Detection")
st.caption("Synthetic-fraud augmentation on the training set, tested on real transactions only.")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("1. Data")
    source = st.radio("Source", ["Built-in demo data", "Upload CSV"])
    df = None
    if source == "Built-in demo data":
        n = st.slider("Transactions", 5000, 60000, 20000, 5000)
        rate = st.slider("Fraud share (%)", 0.5, 5.0, 2.0, 0.5) / 100
        df = core.validate(core.make_demo_data(n, rate))
    else:
        up = st.file_uploader("CSV with the FRAUDX columns", type="csv")
        if up is not None:
            try:
                df = core.validate(pd.read_csv(up))
            except ValueError as e:
                st.error(str(e))
        st.caption("Required: " + ", ".join(core.REQUIRED))

    st.header("2. Augmentation")
    aug_label = st.selectbox("Method", ["None (baseline)", "Fast jitter oversampling",
                                         "CTGAN (needs sdv, slower)"])
    aug = {"None (baseline)": "none", "Fast jitter oversampling": "jitter",
           "CTGAN (needs sdv, slower)": "ctgan"}[aug_label]
    ratio = st.slider("Target fraud share in training", 0.1, 0.5, 0.4, 0.05,
                      disabled=(aug == "none"))
    epochs = st.slider("CTGAN epochs", 10, 200, 50, 10, disabled=(aug != "ctgan"))

    st.header("3. Models")
    chosen = st.multiselect("Train", core.MODEL_NAMES, default=core.MODEL_NAMES)
    run = st.button("▶ Run experiment", type="primary",
                    disabled=(df is None or not chosen))

if run:
    with st.spinner("Training... (XGBoost and the neural network take a few seconds)"):
        try:
            st.session_state["exp"] = core.run_experiment(
                df, aug, chosen, target_ratio=ratio, ctgan_epochs=epochs)
            st.session_state["exp_cfg"] = aug_label
            st.session_state["df"] = df
        except ImportError as e:
            st.error(str(e))

tab_data, tab_res, tab_score = st.tabs(["📊 Data", "🏁 Results", "🔍 Score a transaction"])

# --------------------------------------------------------------------- data
with tab_data:
    if df is None:
        st.info("Upload a CSV or switch to the built-in demo data.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Transactions", f"{len(df):,}")
        c2.metric("Frauds", f"{int(df[core.TARGET].sum()):,}")
        c3.metric("Fraud share", f"{df[core.TARGET].mean():.2%}")
        st.write("A model that never predicts fraud would already be "
                 f"**{1 - df[core.TARGET].mean():.2%} accurate**, so accuracy is not enough here.")
        st.dataframe(df.head(50))

# ------------------------------------------------------------------ results
with tab_res:
    exp = st.session_state.get("exp")
    if not exp:
        st.info("Choose the settings on the left and press **Run experiment**.")
    else:
        st.subheader(f"Augmentation: {st.session_state['exp_cfg']}")
        b, a = exp["train_counts_before"], exp["train_counts_after"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Training frauds (real)", f"{b.get(1, 0):,}")
        c2.metric("Training frauds (after augmentation)", f"{a.get(1, 0):,}")
        c3.metric("Test frauds (real only)", f"{exp['test_counts'].get(1, 0):,}")

        res = exp["results"].set_index("Model")
        st.dataframe(res.style.format("{:.4f}").highlight_max(axis=0, color="#cfe8cf"),
                     )
        st.caption("Test set always contains real transactions only, so these numbers are honest.")

        col1, col2 = st.columns(2)
        fig, ax = plt.subplots(figsize=(5, 4))
        for name, (fpr, tpr) in exp["roc"].items():
            ax.plot(fpr, tpr, label=f"{name} ({res.loc[name, 'ROC AUC']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves")
        ax.legend(fontsize=8)
        col1.pyplot(fig)

        fig2, ax2 = plt.subplots(figsize=(5, 4))
        res[["Fraud Precision", "Fraud Recall", "Fraud F1"]].plot.bar(ax=ax2, rot=15)
        ax2.set_title("Fraud-class precision / recall / F1")
        ax2.set_ylim(0, 1.05)
        col2.pyplot(fig2)

        st.subheader("Confusion matrices")
        cols = st.columns(len(exp["confusion"]))
        for col, (name, cm) in zip(cols, exp["confusion"].items()):
            f, ax = plt.subplots(figsize=(3, 2.6))
            ax.imshow(cm, cmap="Blues")
            for (i, j), v in pd.DataFrame(cm).stack().items():
                ax.text(j, i, f"{v:,}", ha="center", va="center",
                        color="white" if v > cm.max() / 2 else "black")
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Legit", "Fraud"],
                   yticklabels=["Legit", "Fraud"], xlabel="Predicted", ylabel="Actual", title=name)
            col.pyplot(f)

# -------------------------------------------------------------------- score
with tab_score:
    exp = st.session_state.get("exp")
    base = st.session_state.get("df")
    if not exp:
        st.info("Run an experiment first, then score a single transaction here.")
    else:
        best = exp["results"].sort_values("Fraud F1", ascending=False).iloc[0]["Model"]
        model_name = st.selectbox("Model", list(exp["models"]), index=list(exp["models"]).index(best))
        st.caption(f"Best fraud F1 in this run: **{best}**")

        with st.form("tx"):
            c1, c2, c3 = st.columns(3)
            amt = c1.number_input("Amount", 0.0, 100000.0, 950.0)
            category = c2.selectbox("Category", sorted(base["category"].unique()))
            merchant = c3.selectbox("Merchant", sorted(base["merchant"].unique()))
            state = c1.selectbox("State", sorted(base["state"].unique()))
            job = c2.selectbox("Job category", sorted(base["job_category"].unique()))
            age = c3.number_input("Cardholder age", 18, 100, 52)
            gender = c1.selectbox("Gender code", [0, 1])
            city_pop = c2.number_input("City population", 100, 10_000_000, 25000)
            date = c3.date_input("Date", pd.Timestamp("2019-06-15"))
            hour = c1.slider("Hour of day", 0, 23, 2)
            go = st.form_submit_button("Score transaction")
        if go:
            region = base.loc[base["state"] == state, "Region"].iloc[0]
            rec = {core.TIME_COL: pd.Timestamp(date) + pd.Timedelta(hours=hour),
                   core.CARD_COL: 0, "merchant": merchant, "category": category, "amt": amt,
                   "gender": gender, "state": state, "city_pop": city_pop, "Region": region,
                   "job_category": job, "age": age}
            p = core.score_transaction(exp["models"][model_name], rec)
            st.progress(min(max(p, 0.0), 1.0))
            if p >= 0.5:
                st.error(f"🚨 Suspected FRAUD: probability {p:.1%}")
            else:
                st.success(f"✅ Looks genuine: fraud probability {p:.1%}")
