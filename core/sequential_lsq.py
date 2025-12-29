import numpy as np

def compensation_sequentielle_normales(
    X_app,    # X_app
    N_prev,    # N_{i-1}
    U_prev,    # U_{i-1}
    VTPV_prev, # (VᵀPV)_{i-1}
    nu_prev,   # ν_{i-1}
    Ai,        # A_i
    Wi,        # W_i
    Mi         # M_i
):
    """
    Compensation séquentielle
    """

    # =========================
    # Matrices de base
    # =========================
    Qx_prev = np.linalg.inv(N_prev)

    S = Mi + Ai @ Qx_prev @ Ai.T
    S_inv = np.linalg.inv(S)
    # =========================
    # Mise à jour N et U
    # =========================
    N_i = N_prev + Ai.T @ np.linalg.inv(Mi) @ Ai
    U_i = U_prev + Ai.T @ np.linalg.inv(Mi) @ Wi

    # =========================
    # Correction des paramètres
    # =========================

    X_i = -np.linalg.inv(N_i) @ U_i
    X_com = X_app + X_i

    # =========================
    # Mise à jour VᵀPV
    # =========================
    VTPV_i = (
        VTPV_prev
        + (Wi.T + X_i.T @ Ai.T)
        @ S_inv
        @(Wi + Ai @ X_i)
    )

    # =========================
    # Degrés de liberté
    # =========================
    nu_i = nu_prev + Ai.shape[0]

    sigma2_i = VTPV_i / nu_i

    return {
        "N_i": N_i,
        "U_i": U_i,
        "X_i": X_i,
        "X_com": X_com,
        "VTPV_i": VTPV_i,
        "nu_i": nu_i,
        "sigma2_i": sigma2_i
    }
