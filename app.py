import streamlit as st
import numpy as np
import pandas as pd
from core.sequential_lsq import compensation_sequentielle_normales

st.set_page_config(page_title="Compensation séquentielle", layout="wide")
np.set_printoptions(precision=8, suppress=True)

st.title("📐 Compensation séquentielle — (i-1)--->(i)")

# =========================
# Dimensions
# =========================
st.header("1️⃣ Dimensions")

u = st.number_input("Nombre de paramètres (u)", min_value=1, value=3)
m = st.number_input("Nombre d'observations ajoutées (m)", min_value=1, value=1)

# =========================
# Fonction grille Excel
# =========================
def matrix_editor(label, rows, cols):
    st.markdown(f"**{label} ({rows} × {cols})**")

    df = st.data_editor(
        pd.DataFrame(np.zeros((rows, cols))),
        num_rows="fixed",
        use_container_width=True,
        key=label
    )

    return df.to_numpy(dtype=float)

# =========================
# Les valeurs approchées des paramétres
# =========================
st.header("✅ Les valeurs approchées des paramétres")

X_prev = matrix_editor("X_app", u, 1)

# =========================
# Données ordre i-1
# =========================
st.header("2️⃣ Données à l'ordre i−1")

N_prev = matrix_editor("N_(i-1)", u, u)
U_prev = matrix_editor("U_(i-1)", u, 1)

VTPV_prev = st.number_input(
    "(VᵀPV)_(i-1)",
    value=1.00000000,
    format="%.8f",
    step=1e-8
)

nu_prev = st.number_input("Degrés de liberté ν_(i-1)", min_value=1, value=10)

# =========================
# Observations ajoutées
# =========================
st.header("3️⃣ Observations ajoutées")

Ai = matrix_editor("A_i", m, u)
Wi = matrix_editor("W_i", m, 1)
Mi = matrix_editor("M_i", m, m)

# =========================
# Calcul
# =========================
if st.button("🚀 Mise à jour séquentielle"):

    try:
        resultats = compensation_sequentielle_normales(
            X_prev, N_prev, U_prev,
            VTPV_prev, nu_prev,
            Ai, Wi, Mi
        )

        st.success("Calcul séquentiel effectué avec succès")

        st.subheader("X_i")
        st.dataframe(np.round(resultats["X_i"], 8))

        st.subheader("X_com")
        st.dataframe(np.round(resultats["X_com"], 8))

        st.subheader("N_i")
        st.dataframe(np.round(resultats["N_i"], 8))

        st.subheader("U_i")
        st.dataframe(np.round(resultats["U_i"], 8))

        st.subheader("(VᵀPV)_i")
        st.write(f"{float(resultats['VTPV_i']):.8f}")

        st.subheader("ν_i")
        st.write(resultats["nu_i"])

        st.subheader("σ²_i")
        st.write(f"{float(resultats['sigma2_i']):.8f}")

    except Exception as e:
        st.error(f"Erreur : {e}")
