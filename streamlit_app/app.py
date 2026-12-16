"""Streamlit application: model comparison dashboard and interactive house price simulator."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

# Ensure project root is importable when launched via `streamlit run streamlit_app/app.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.input_builder import (  # noqa: E402
    build_input_dataframe,
    get_artifacts_dir,
    get_model_path,
    load_feature_metadata,
)

SECTIONS_ORDER: tuple[str, ...] = (
    "Qualité & état",
    "Surfaces",
    "Pièces & équipements",
    "Extérieur & garage",
    "Localisation & vente",
)

SLIDER_FIELDS: set[str] = {
    "OverallQual",
    "OverallCond",
    "FullBath",
    "HalfBath",
    "BsmtFullBath",
    "BsmtHalfBath",
    "GarageCars",
    "Fireplaces",
    "MoSold",
}


@st.cache_data
def load_model_comparison(artifacts_dir_str: str) -> dict[str, Any]:
    """Load `model_comparison.json` with Streamlit caching."""
    path = Path(artifacts_dir_str) / "model_comparison.json"
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}. Exécutez `python train.py`.")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_feature_importances(artifacts_dir_str: str) -> dict[str, Any] | None:
    """Load `feature_importances.json` if available."""
    path = Path(artifacts_dir_str) / "feature_importances.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_cached_feature_metadata(artifacts_dir_str: str) -> dict[str, Any]:
    """Load `feature_metadata.json` with Streamlit caching."""
    return load_feature_metadata(Path(artifacts_dir_str) / "feature_metadata.json")


@st.cache_resource
def load_local_pipeline(model_path_str: str):
    """Load the serialized Scikit-Learn pipeline for local fallback inference."""
    path = Path(model_path_str)
    if not path.exists():
        raise FileNotFoundError(f"Pipeline introuvable : {path}. Exécutez `python train.py`.")
    return joblib.load(path)


def format_validation_errors(detail: Any) -> str:
    """Convert FastAPI 422 validation errors into readable French messages."""
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):
        lines = []
        for item in detail:
            if isinstance(item, dict):
                loc = " -> ".join(str(p) for p in item.get("loc", []) if p != "body")
                msg = item.get("msg", "Valeur invalide")
                lines.append(f"- **{loc or 'champ'}** : {msg}")
            else:
                lines.append(f"- {item}")
        return "\n".join(lines)
    return str(detail)


def predict_with_fallback(
    payload: dict[str, Any],
    metadata: dict[str, Any],
    best_model_name: str,
) -> tuple[float, str, str | None]:
    """Call FastAPI `/predict` and fall back to local pipeline if unreachable.

    Returns `(predicted_price, source_label, warning_message)`.
    """
    api_url = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
    endpoint = f"{api_url}/predict"

    try:
        resp = requests.post(endpoint, json=payload, timeout=3.0)
        if resp.status_code == 200:
            data = resp.json()
            return float(data["predicted_price"]), "API FastAPI", None
        if resp.status_code == 422:
            err_detail = resp.json().get("detail", "Données invalides.")
            raise ValueError(
                "Validation rejetée par l'API (HTTP 422) :\n"
                + format_validation_errors(err_detail)
            )
        if resp.status_code == 503:
            warning = (
                "L'API FastAPI est démarrée mais le modèle n'est pas chargé (HTTP 503). "
                "Basculement sur le pipeline local."
            )
        else:
            warning = (
                f"L'API FastAPI a renvoyé HTTP {resp.status_code}. "
                "Basculement sur le pipeline local."
            )
    except ValueError:
        raise
    except requests.RequestException as exc:
        warning = (
            f"API FastAPI injoignable ({endpoint} : {exc.__class__.__name__}). "
            "Prédiction exécutée via le pipeline local."
        )

    pipeline = load_local_pipeline(str(get_model_path()))
    defaults = {
        col: info.get("default")
        for col, info in metadata.get("features", {}).items()
    }
    input_df = build_input_dataframe(
        payload,
        expected_columns=metadata.get("raw_columns"),
        defaults=defaults,
    )
    pred = float(pipeline.predict(input_df)[0])
    return round(pred, 2), f"Pipeline local ({best_model_name})", warning


def render_comparison_tab(artifacts_dir: Path) -> None:
    """Render Tab 1: Model comparison charts, table, unstable note, and key findings."""
    comparison = load_model_comparison(str(artifacts_dir))
    importances_data = load_feature_importances(str(artifacts_dir))

    meta = comparison.get("metadata", {})
    models = comparison.get("models", [])
    best_model = meta.get("best_model", "Gradient Boosting")

    st.subheader("Synthèse du meilleur modèle")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Meilleur modèle", best_model)
    c2.metric("R² (Test)", f"{meta.get('best_model_r2', 0):.4f}")
    c3.metric("RMSE", f"$ {meta.get('best_model_rmse', 0):,.0f}")
    c4.metric("MAE", f"$ {meta.get('best_model_mae', 0):,.0f}")
    c5.metric("MAPE", f"{meta.get('best_model_mape', 0) * 100:.2f} %")

    stable_rows = [m for m in models if m.get("status") == "ok"]
    unstable_rows = [m for m in models if m.get("status") != "ok"]

    if unstable_rows:
        for u in unstable_rows:
            r2_str = f"R² = {u['r2']:.4f}" if u.get("r2") is not None else "R² = n/a"
            rmse_str = f"RMSE = $ {u['rmse']:,.0f}" if u.get("rmse") is not None else "RMSE = n/a"
            st.warning(
                f"**Modèle instable exclu des graphiques principaux — {u['name']}** "
                f"({r2_str}, {rmse_str}) : {u.get('notes', '')}"
            )

    df_stable = pd.DataFrame(stable_rows)
    if df_stable.empty:
        st.error("Aucun modèle stable trouvé dans `model_comparison.json`.")
        return

    df_stable["is_best"] = df_stable["name"] == best_model
    df_stable["Couleur"] = df_stable["is_best"].map(
        {True: "Meilleur modèle", False: "Autre modèle"}
    )
    color_map = {"Meilleur modèle": "#0f766e", "Autre modèle": "#64748b"}

    st.subheader("Comparaison interactive des performances")
    ctrl_col1, ctrl_col2 = st.columns([2, 1])
    selected_metric = ctrl_col1.selectbox(
        "Métrique mise en avant",
        options=["r2", "rmse", "mae", "mape"],
        format_func=lambda k: {
            "r2": "R² (plus élevé = meilleur)",
            "rmse": "RMSE en USD (plus bas = meilleur)",
            "mae": "MAE en USD (plus bas = meilleur)",
            "mape": "MAPE (plus bas = meilleur)",
        }[k],
    )
    use_log_scale = ctrl_col2.checkbox(
        "Échelle logarithmique (RMSE / MAE)",
        value=True,
        help="Recommandé pour éviter que Lasso (~65 k$ de RMSE) n'écrase les autres modèles.",
    )

    ascending = selected_metric != "r2"
    df_single = df_stable.sort_values(selected_metric, ascending=not ascending)
    fig_single = px.bar(
        df_single,
        x=selected_metric,
        y="name",
        color="Couleur",
        color_discrete_map=color_map,
        orientation="h",
        text_auto=".4f" if selected_metric in {"r2", "mape"} else ",.0f",
        title=f"Comparaison sur {selected_metric.upper()} (hors Linear Regression instable)",
        labels={"name": "Modèle", selected_metric: selected_metric.upper()},
    )
    if use_log_scale and selected_metric in {"rmse", "mae"}:
        fig_single.update_xaxes(type="log")
    fig_single.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(fig_single, use_container_width=True)

    # 2x2 overview grid across all 4 metrics.
    fig_grid = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "R² (plus élevé = meilleur)",
            "RMSE en USD (échelle log)" if use_log_scale else "RMSE en USD",
            "MAE en USD (échelle log)" if use_log_scale else "MAE en USD",
            "MAPE (%)",
        ),
        horizontal_spacing=0.18,
        vertical_spacing=0.16,
    )
    grid_specs = [
        ("r2", 1, 1, False),
        ("rmse", 1, 2, True),
        ("mae", 2, 1, True),
        ("mape", 2, 2, True),
    ]
    for metric, row, col, lower_better in grid_specs:
        sub = df_stable.sort_values(metric, ascending=not lower_better)
        colors = ["#0f766e" if b else "#64748b" for b in sub["is_best"]]
        vals = sub[metric] * 100.0 if metric == "mape" else sub[metric]
        fig_grid.add_trace(
            go.Bar(
                x=vals,
                y=sub["name"],
                orientation="h",
                marker_color=colors,
                showlegend=False,
                hovertemplate="%{y}: %{x:,.4f}<extra></extra>",
            ),
            row=row,
            col=col,
        )
        if use_log_scale and metric in {"rmse", "mae"}:
            fig_grid.update_xaxes(type="log", row=row, col=col)

    fig_grid.update_layout(
        height=600,
        title_text="Vue d'ensemble 2×2 des 7 modèles stables (Lasso signalé pour son RMSE élevé)",
        margin=dict(l=10, r=10, t=60, b=10),
    )
    st.plotly_chart(fig_grid, use_container_width=True)

    st.caption(
        "Note : Lasso présente un RMSE élevé (~60–65 k$) dû à une faible régularisation L1 (alpha=0.1) "
        "en présence de variables colinéaires. Activez l'échelle logarithmique pour mieux lire les modèles performants."
    )

    st.subheader("Tableau récapitulatif complet (8 modèles)")
    df_all = pd.DataFrame(models).copy()
    df_all["mape_pct"] = df_all["mape"].apply(lambda v: v * 100.0 if pd.notna(v) else None)
    display_df = df_all[["name", "status", "r2", "rmse", "mae", "mape_pct", "notes"]].rename(
        columns={
            "name": "Modèle",
            "status": "Statut",
            "r2": "R²",
            "rmse": "RMSE ($)",
            "mae": "MAE ($)",
            "mape_pct": "MAPE (%)",
            "notes": "Notes",
        }
    )
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "R²": st.column_config.NumberColumn(format="%.4f"),
            "RMSE ($)": st.column_config.NumberColumn(format="$ %,.0f"),
            "MAE ($)": st.column_config.NumberColumn(format="$ %,.0f"),
            "MAPE (%)": st.column_config.NumberColumn(format="%.2f %%"),
        },
    )

    st.subheader("Key Findings & Interprétation Métier")
    kf1, kf2 = st.columns(2)
    with kf1:
        st.success(
            "**1. Variables dominantes (`OverallQual` & `TotalSF`)**\n\n"
            "La qualité globale de finition (`OverallQual`) et la surface totale agrégée "
            "(`TotalSF = TotalBsmtSF + 1stFlrSF + 2ndFlrSF`) dominent nettement les importances du modèle final."
        )
        st.info(
            "**2. Supériorité du Gradient Boosting**\n\n"
            "Les modèles d'ensemble par boosting (R² ≈ 0.90) surpassent nettement la régression linéaire, "
            "Lasso et KNN (k=5) en capturant les interactions non linéaires entre surface, qualité et quartier."
        )
    with kf2:
        st.warning(
            "**3. Instabilité de la Linear Regression**\n\n"
            "Avec 255+ variables après encodage one-hot et variables dérivées, la multicolinéarité rend "
            "la régression OLS instable sur le jeu de test. La régularisation Ridge (L2) corrige ce problème (R² > 0.83)."
        )
        mae_val = meta.get("best_model_mae", 16000)
        mape_pct = meta.get("best_model_mape", 0.096) * 100
        st.info(
            f"**4. Interprétation business**\n\n"
            f"Le meilleur modèle affiche une erreur moyenne absolue (MAE) de **$ {mae_val:,.0f}** "
            f"(soit environ **{mape_pct:.1f} %** d'erreur relative MAPE), utile pour une estimation indicative rapide."
        )

    if importances_data and importances_data.get("importances"):
        imp_df = pd.DataFrame(importances_data["importances"]).sort_values(
            "importance", ascending=True
        )
        fig_imp = px.bar(
            imp_df,
            x="importance",
            y="feature",
            orientation="h",
            title=f"Top {len(imp_df)} variables les plus influentes — {importances_data.get('model_name', best_model)}",
            labels={"feature": "Variable", "importance": "Importance relative"},
            color="importance",
            color_continuous_scale="Teal",
        )
        fig_imp.update_layout(height=440, coloraxis_showscale=False, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig_imp, use_container_width=True)


def _render_widget(col: str, info: dict[str, Any]) -> Any:
    """Render an appropriate Streamlit input widget from `feature_metadata.json`."""
    label = f"{col} *" if info.get("required") else col
    kind = info.get("kind")

    if kind == "categorical":
        categories = list(info.get("categories", []))
        default_val = info.get("default")
        if default_val not in categories and default_val is not None:
            categories = [str(default_val)] + categories
        idx = categories.index(default_val) if default_val in categories else 0
        return st.selectbox(label, options=categories, index=idx, key=f"input_{col}")

    is_int = info.get("dtype") == "int"
    min_val = info.get("min", 0)
    max_val = info.get("max", 10000)
    default_val = info.get("default", min_val)

    # Ensure sensible interactive bounds even if training max is tight.
    if col in {"YrSold", "YearBuilt", "YearRemodAdd"}:
        max_val = max(int(max_val), 2030)
        min_val = min(int(min_val), 1850)

    if col in SLIDER_FIELDS:
        return st.slider(
            label,
            min_value=int(min_val),
            max_value=int(max_val),
            value=int(default_val),
            step=1,
            key=f"input_{col}",
        )

    if is_int:
        return st.number_input(
            label,
            min_value=int(min_val),
            max_value=int(max_val) * 2 if col not in {"OverallQual", "OverallCond"} else int(max_val),
            value=int(default_val),
            step=1,
            key=f"input_{col}",
        )

    return st.number_input(
        label,
        min_value=float(min_val),
        max_value=float(max_val) * 2.0,
        value=float(default_val),
        step=1.0,
        key=f"input_{col}",
    )


def render_simulator_tab(artifacts_dir: Path) -> None:
    """Render Tab 2: Interactive price simulator backed by FastAPI + local fallback."""
    metadata = load_cached_feature_metadata(str(artifacts_dir))
    comparison = load_model_comparison(str(artifacts_dir))
    meta = comparison.get("metadata", {})
    best_model_name = str(meta.get("best_model", "Gradient Boosting"))
    best_mae = float(meta.get("best_model_mae", 16000.0))

    features_meta = metadata.get("features", {})
    st.subheader("Simulateur de prix immobilier (Ames, Iowa)")
    st.caption(
        "Les champs marqués d'un astérisque (`*`) sont critiques pour l'API. "
        "Tous les champs secondaires sont pré-remplis avec les médianes, modes ou `'None'` du jeu d'entraînement."
    )

    user_values: dict[str, Any] = {}
    with st.form("house_price_form"):
        for section_name in SECTIONS_ORDER:
            section_cols = [
                col
                for col, info in features_meta.items()
                if info.get("section") == section_name
            ]
            if not section_cols:
                continue

            critical_cols = [c for c in section_cols if features_meta[c].get("required")]
            secondary_cols = [c for c in section_cols if not features_meta[c].get("required")]

            st.markdown(f"#### {section_name}")
            if critical_cols:
                grid = st.columns(3)
                for idx, col in enumerate(critical_cols):
                    with grid[idx % 3]:
                        user_values[col] = _render_widget(col, features_meta[col])

            if secondary_cols:
                with st.expander(
                    f"Options secondaires — {section_name} ({len(secondary_cols)} variables)",
                    expanded=False,
                ):
                    grid_sec = st.columns(3)
                    for idx, col in enumerate(secondary_cols):
                        with grid_sec[idx % 3]:
                            user_values[col] = _render_widget(col, features_meta[col])

        submitted = st.form_submit_button("Estimer le prix de vente", type="primary")

    if submitted:
        try:
            predicted_price, source_label, warning_msg = predict_with_fallback(
                payload=user_values,
                metadata=metadata,
                best_model_name=best_model_name,
            )
        except ValueError as val_err:
            st.error(str(val_err))
            return
        except Exception as exc:
            st.error(f"Impossible de calculer la prédiction : {exc}")
            return

        if warning_msg:
            st.warning(warning_msg)

        low_est = max(0.0, predicted_price - best_mae)
        high_est = predicted_price + best_mae

        res_col1, res_col2, res_col3 = st.columns(3)
        res_col1.metric("Prix estimé", f"$ {predicted_price:,.0f}")
        res_col2.metric(
            "Fourchette indicative (± MAE)",
            f"$ {low_est:,.0f} — $ {high_est:,.0f}",
        )
        res_col3.metric("Source de prédiction", source_label)

        st.caption(
            f"La fourchette affichée (± $ {best_mae:,.0f}) correspond au MAE observé sur le jeu de test "
            "et est purement indicative (ce n'est pas un intervalle de confiance statistique)."
        )

        total_sf = (
            float(user_values.get("TotalBsmtSF", 0))
            + float(user_values.get("1stFlrSF", 0))
            + float(user_values.get("2ndFlrSF", 0))
        )
        house_age = int(user_values.get("YrSold", 2008)) - int(user_values.get("YearBuilt", 1972))
        total_baths = (
            float(user_values.get("FullBath", 0))
            + float(user_values.get("BsmtFullBath", 0))
            + 0.5 * (float(user_values.get("HalfBath", 0)) + float(user_values.get("BsmtHalfBath", 0)))
        )

        st.subheader("Résumé des caractéristiques saisies")
        summary_df = pd.DataFrame(
            [
                {
                    "Quartier": user_values.get("Neighborhood"),
                    "Qualité (OverallQual)": f"{user_values.get('OverallQual')} / 10",
                    "Surface habitable (GrLivArea)": f"{user_values.get('GrLivArea'):,.0f} sq ft",
                    "Surface totale calculée (TotalSF)": f"{total_sf:,.0f} sq ft",
                    "Salles de bain (TotalBathrooms)": f"{total_baths:.1f}",
                    "Garage (voitures)": user_values.get("GarageCars"),
                    "Âge estimé (HouseAge)": f"{house_age} ans",
                    "Terrain (LotArea)": f"{user_values.get('LotArea'):,.0f} sq ft",
                }
            ]
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)


def main() -> None:
    """Entry point for the Streamlit multipage-tab application."""
    st.set_page_config(
        page_title="Ames House Price Prediction",
        page_icon="🏡",
        layout="wide",
    )
    st.title("Ames House Price Prediction — MLOps Dashboard")
    st.markdown(
        "Comparaison de 8 modèles de régression et simulateur temps réel propulsé par FastAPI & Scikit-Learn."
    )

    artifacts_dir = get_artifacts_dir()
    tab_comp, tab_sim = st.tabs(["Comparaison des modèles", "Simulateur de prix"])

    with tab_comp:
        render_comparison_tab(artifacts_dir)

    with tab_sim:
        render_simulator_tab(artifacts_dir)


if __name__ == "__main__":
    main()
